"""Paired, seat-swapped model matches on the SC2Bench game clock."""
from __future__ import annotations

import argparse
from functools import partial
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
import tempfile
import time

from agents.llm_agent.config import parse_temperature, positive_float, positive_int
from agents.react_agent.benchmark import atomic_json, coordinator_lock, now
from agents.react_agent.benchmark_runtime import PROJECT, reasoning_options
from agents.react_agent.token_counting import ReferenceTokenCounter, reference_counter_info
from agents.react_agent.versus import DEFAULT_BUDGET, play_match
from agents.react_agent.versus_report import render_report
from agents.run_suite import agent_fingerprint, load_model
from sc2bench_env import EpisodeConfig
from sc2bench_env.benchmark import Evaluator
from sc2bench_env.benchmark.parallel import run_parallel
from sc2bench_env.recording.trajectory import source_fingerprints
from sc2bench_env.versus.match import valid_versus_outcome


RACES = ("terran", "protoss", "zerg")
MAPS = ("KairosJunctionLE", "AcropolisLE")


def schedule(keys, races=RACES, maps=MAPS, seeds=(1,)):
    if len(keys) < 2 or "tie" in keys:
        raise ValueError("Choose at least two model keys. The name 'tie' is reserved.")
    for values in (keys, races, maps, seeds):
        if not values or len(set(values)) != len(values) or any(not str(x).strip() for x in values):
            raise ValueError("Models, races, maps and seeds must each be nonempty and distinct")
    if any(s < 0 for s in seeds):
        raise ValueError("Seeds must be nonnegative")
    games = []
    for seed, map_name, race, pair in product(seeds, maps, races, combinations(keys, 2)):
        for left, right in (pair, pair[::-1]):
            games.append(dict(id=f"g{len(games)+1:04d}", player_0=left, player_1=right,
                              race=race, map_name=map_name, seed=seed))
    return games


def _config(game, protocol):
    return EpisodeConfig(race=game["race"], enemy_race=game["race"],
                         map_name=game["map_name"], seed=game["seed"],
                         game_time_limit_seconds=protocol["game_time_limit_seconds"],
                         terran_formation=protocol["terran_formation"],
                         blocking_decisions=True, realtime=False)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _result(directory, game, config, *, replay):
    """Read both closed records before crediting a game, including on resume."""
    meta = _read(directory / "match.json")
    if not meta["valid_result"]:
        raise ValueError("invalid outcome")
    players = []
    for seat, key in enumerate((game["player_0"], game["player_1"])):
        if meta["players"][seat]["model_key"] != key:
            raise ValueError("wrong player")
        folder = directory / f"player_{seat}"
        row = Evaluator.evaluate_episode(folder)
        expected = {**config.to_dict(), "opponent": "agent", "player_name": folder.name}
        if (row["config"] != expected or row["status"] != "completed"
                or not row["game_time_seconds"] or not row["decision_count"]):
            raise ValueError("invalid player record")
        players.append(row)
    if not valid_versus_outcome({"players": players}):
        raise ValueError("inconsistent results")
    if replay and not (directory / "replay.SC2Replay").stat().st_size:
        raise ValueError("empty replay")
    winner = next((game[f"player_{i}"] for i, row in enumerate(players)
                   if row["result"] == "Result.Victory"), "tie")
    return dict(status="completed", winner=winner, error=None,
                game_time_seconds=max(r["game_time_seconds"] for r in players))


def _worker(config, root, max_decisions, cancel, *, models, protocol, attempt):
    # The spawn pool gives each game its own interpreter and SC2 clients.
    temp = PROJECT / "temp"
    temp.mkdir(exist_ok=True)
    tempfile.tempdir = os.environ["TMPDIR"] = str(temp)
    info = play_match(config, models, record_dir=root / attempt,
                      options=protocol["options"], backend=protocol["backend"],
                      max_decisions=max_decisions, cancel_event=cancel)
    if not valid_versus_outcome(info):
        return {"status": "failed", "error_type": "/".join(
            str(p.get("end_reason") or "unknown") for p in info["players"])}
    return {"status": "completed"}


def _live_time(attempt):
    times = []
    for path in attempt.glob("*/player_*/metrics.json"):
        try:
            calls = _read(path).get("model_calls", [])
            if calls:
                times.append(float(calls[-1].get("game_time_seconds") or 0))
        except (OSError, ValueError, TypeError):
            continue  # The writer may be replacing this tick's metrics.
    return max(times, default=None)


def _attempt(game):
    return Path("matches") / game["id"] / f"attempt_{game['attempts']:03d}"


def _collect(root, game, config, backend):
    attempt = _attempt(game)
    markers = list((root / attempt).glob("*/match.json"))
    if len(markers) != 1:
        return False
    try:
        result = _result(markers[0].parent, game, config, replay=backend == "sharpy")
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return False
    game.update(result, record_dir=markers[0].parent.relative_to(root).as_posix())
    return True


def _resume(root, schedule, protocol):
    identity = root / "protocol.json"
    if identity.exists():
        if _read(identity) != protocol:
            raise ValueError("This directory has different models, settings or code")
    elif (root / "matches").exists() or (root / "progress.json").exists():
        raise ValueError("Existing results have no protocol. Use a new record directory.")
    else:
        atomic_json(identity, protocol)
    games = []
    for entry in schedule:
        game = dict(entry, attempts=0, status="pending", error=None, winner=None,
                    finished_at=None, game_time_seconds=None)
        games.append(game)
        parent = root / "matches" / entry["id"]
        attempts = (p for p in parent.glob("attempt_*") if p.is_dir() and p.name[8:].isdigit())
        for directory in sorted(attempts, key=lambda p: int(p.name[8:])):
            game["attempts"] = int(directory.name[8:])
            try:
                summary = _read(directory / "result.json")
            except (OSError, ValueError):
                summary = {}
            if not isinstance(summary, dict):
                summary = {}
            game.update(error=summary.get("error"), finished_at=summary.get("finished_at"))
            if _collect(root, game, _config(game, protocol), protocol["backend"]):
                # A crash between recording the match and publishing the index is recoverable.
                if not game["finished_at"]:
                    game["finished_at"] = now()
                    atomic_json(directory / "result.json", game)
                break
            if summary.get("status") == "completed":
                game["error"] = "invalid_records"
    return games


def run_league(root, models, protocol, *, parallel, max_attempts):
    root.mkdir(parents=True, exist_ok=True)
    with coordinator_lock(root / "run.lock"):
        games = _resume(root, protocol["schedule"], protocol)
        progress = dict(models=list(models), games=games, max_parallel=parallel)
        configs, jobs = [], []
        last_poll = float("-inf")

        def save(status="running"):
            progress.update(status=status, updated_at=now(),
                            valid_games=sum(g["status"] == "completed" for g in games),
                            expected_valid_games=len(games))
            atomic_json(root / "progress.json", progress)
            tmp = root / "report.html.tmp"
            tmp.write_text(render_report(progress), encoding="utf-8")
            tmp.replace(root / "report.html")

        def tick():
            nonlocal last_poll
            if time.monotonic() - last_poll >= 10:
                last_poll = time.monotonic()
                for game in games:
                    if game["status"] == "running":
                        game["game_time_seconds"] = _live_time(root / _attempt(game))
                save()

        def enqueue(game):
            if game["attempts"] >= max_attempts:
                game.update(status="failed", error=game["error"] or "attempt_limit")
                return
            game["status"] = "pending"
            jobs.append(game)
            configs.append(_config(game, protocol))

        def make_job(index):
            game = jobs[index-1]
            game.update(status="running", attempts=game["attempts"]+1, error=None, finished_at=None,
                        game_time_seconds=None)
            attempt = _attempt(game)
            (root / attempt).mkdir(parents=True)
            seats = [models[game["player_0"]], models[game["player_1"]]]
            return partial(_worker, models=seats, protocol=worker_settings, attempt=attempt)

        def done(index, result):
            game = jobs[index-1]
            game["finished_at"] = now()
            if not _collect(root, game, configs[index-1], protocol["backend"]):
                game.update(status="failed", error=result.get("error_type") or "invalid_records")
            atomic_json(root / _attempt(game) / "result.json", game)
            if game["status"] == "failed":
                enqueue(game)
            save()

        worker_settings = {"options": protocol["options"], "backend": protocol["backend"]}
        for game in games:
            if game["status"] != "completed":
                enqueue(game)
        save()
        try:
            run_parallel(configs, make_job, root, protocol["max_decisions"], parallel, done,
                         on_tick=tick)
        except BaseException:
            for game in games:
                if game["status"] == "running":
                    game.update(status="failed", error="interrupted")
            save("stopped")
            raise
        complete = all(g["status"] == "completed" for g in games)
        save("completed" if complete else "incomplete")
        return progress


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "agents/config.json")
    parser.add_argument("--models", nargs="+", required=True, help="Keys in llm_agents_pool")
    parser.add_argument("--races", nargs="+", choices=RACES, default=RACES)
    parser.add_argument("--maps", nargs="+", default=MAPS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--record-dir", type=Path, required=True)
    parser.add_argument("--max-parallel", type=positive_int, default=2)
    parser.add_argument("--max-attempts-per-task", type=positive_int, default=10)
    parser.add_argument("--max-decisions", type=positive_int, default=500)
    parser.add_argument("--game-time-limit", type=positive_float, default=1800)
    parser.add_argument("--temperature", type=parse_temperature, default=0.)
    parser.add_argument("--terran-formation", choices=["legacy", "roles"], default="legacy")
    parser.add_argument("--direct-http", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Plan only, without credentials or SC2")
    parser.add_argument("--backend", choices=("sharpy", "fake"), default="sharpy")
    for k in ("trigger_tokens", "keep_recent_decisions", "summary_max_tokens",
              "max_tool_rounds", "api_timeout", "api_attempts"):
        parser.add_argument("--"+k.replace("_", "-"), type=positive_int, default=DEFAULT_BUDGET[k])
    args = parser.parse_args(argv)
    try:
        games = schedule(args.models, args.races, args.maps, args.seeds)
        options = {k: getattr(args, k, v) for k, v in DEFAULT_BUDGET.items()}
        options["direct_http"] = args.direct_http
        protocol = dict(schedule=games, backend=args.backend, max_decisions=args.max_decisions,
                        game_time_limit_seconds=args.game_time_limit, options=options,
                        terran_formation=args.terran_formation, temperature=args.temperature)
        if args.dry_run:
            print(json.dumps({**protocol, "expected_valid_games": len(games),
                              "max_parallel": args.max_parallel}, ensure_ascii=False, indent=2))
            return 0
        ReferenceTokenCounter()
        models = {}
        for key in args.models:
            model = load_model(args.config, key)
            temperature = args.temperature if model.get("send_temperature", True) else None
            models[key] = {**model, "key": key, "temperature": temperature}
        implementation = "agents.react_agent.benchmark_runtime.RecordedCompactingAgent"
        protocol.update(models={k: dict(name=m["model_name"], temperature=m["temperature"], **reasoning_options(m),
            endpoint_sha256=sha256(m["api_url"].encode()).hexdigest()) for k, m in models.items()},
            runtime=implementation, agent_sha256=agent_fingerprint(implementation),
            token_counting=reference_counter_info(), source=source_fingerprints())
        progress = run_league(args.record_dir.resolve(), models, protocol,
                              parallel=args.max_parallel, max_attempts=args.max_attempts_per_task)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        return 130
    print(f"{progress['valid_games']}/{len(games)} valid matches. {args.record_dir / 'report.html'}")
    return 0 if progress["status"] == "completed" else 1
