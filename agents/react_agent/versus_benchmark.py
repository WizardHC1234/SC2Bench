"""Paired, seat-swapped model matches on the SC2Bench game clock."""
from __future__ import annotations

import argparse
from functools import partial
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import tempfile
import time
import zlib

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
from sc2bench_env.recording.trajectory import TrajectoryRecorder, source_fingerprints
from sc2bench_env.versus.match import valid_versus_outcome
from sc2bench_env.versus.results import FRAMES_PER_SECOND, deadline_loop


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


def _check_spawns(directory, seats):
    if len(seats) != 2 or {s["sc2_player_id"] for s in seats} != {1, 2}:
        raise ValueError("invalid SC2 player identities")
    starts = [s["start_location"] for s in seats]
    if any(len(p) != 2 or not all(map(math.isfinite, p)) for p in starts) or starts[0] >= starts[1]:
        raise ValueError("invalid spawn order")
    for i, seat in enumerate(seats):
        folder = directory / f"player_{i}"
        with gzip.open(folder / "evaluation.jsonl.gz", "rt", encoding="utf-8") as log:
            opening = json.loads(log.readline())
        if not isinstance(opening, dict) or opening.get("player_id") != seat["sc2_player_id"]:
            raise ValueError("engine record belongs to another SC2 player")
        if not seat.get("episode_id") or opening.get("episode_id") != seat["episode_id"]:
            raise ValueError("engine record belongs to another episode")


def _check_player_files(folder, row, *, model_seat):
    metrics = _read(folder / "metrics.json")
    session = _read(folder / "session.json")
    summary = metrics["summary"]
    if model_seat and (session["scope"] != "episode" or any(
            not isinstance(items, list) or not items
            for items in (session["messages"], metrics["model_calls"], metrics["tool_calls"]))):
        raise ValueError("missing agent interaction records")
    if (not row["episode_id"] or any(data["episode_id"] != row["episode_id"]
                                    for data in (metrics, session, summary))
            or summary["integrity"]["ok"] is not True
            or any(summary[k] != row[k] for k in (
                "status", "result", "end_reason", "game_time_seconds", "decision_count"))
            or session["decision_index"] != row["decision_count"]):
        raise ValueError("inconsistent player files")


def _check_replay(directory, seats, players):
    """SC2 metadata uses physical player IDs. At a platform cutoff the game is still undecided."""
    import mpyq

    with (directory / "replay.SC2Replay").open("rb") as stream:
        try:
            archive = mpyq.MPQArchive(stream, listfile=False)
            metadata = json.loads(archive.read_file("replay.gamemetadata.json"))
        except Exception as exc:
            raise ValueError("unreadable SC2 replay metadata") from exc
    results = {p["PlayerID"]: p["Result"] for p in metadata["Players"]}
    if len(metadata["Players"]) != 2 or set(results) != {1, 2}:
        raise ValueError("missing replay player")
    if players[0]["end_reason"] == "time_limit":
        if set(results.values()) not in ({"Undecided"}, {"Tie"}):
            raise ValueError("replay contradicts time limit")
        return
    labels = {"Result.Victory": "Win", "Result.Defeat": "Loss", "Result.Tie": "Tie"}
    for seat, row in zip(seats, players):
        if results[seat["sc2_player_id"]] != labels[row["result"]]:
            raise ValueError("replay contradicts player results")


def _check_model_seat(directory, seat, expected):
    """Tie each seat to its scheduled model and its own request log."""
    if (seat["model_name"] != expected["name"] or seat["temperature"] != expected["temperature"]
            or seat.get("reasoning_effort") != expected.get("reasoning_effort")):
        raise ValueError("seat settings differ from the match protocol")
    instance = seat["instance"]
    if not isinstance(instance, str) or not instance.isalnum():
        raise ValueError("invalid seat instance")
    audit = directory.parent / "audits" / f"{instance}.jsonl"
    found = False
    with audit.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("episode_instance") != instance:
                raise ValueError("request log belongs to another instance")
            if row.get("record_type") == "api_call":
                # Providers can return aliases. Check what this client requested.
                if row.get("model_requested") != expected["name"]:
                    raise ValueError("request log belongs to another model")
                found = True
    if not found:
        raise ValueError("missing model requests")


def _result(directory, game, config, *, replay, models=None):
    """Read both closed records before crediting a game, including on resume."""
    meta = _read(directory / "match.json")
    if not isinstance(meta, dict) or meta.get("valid_result") is not True:
        raise ValueError("invalid outcome")
    seats = meta.get("players")
    if not isinstance(seats, list) or len(seats) != 2 or not all(isinstance(s, dict) for s in seats):
        raise ValueError("invalid player records")
    if replay or models is not None:
        instances = [s.get("instance") for s in meta["players"]]
        if not all(isinstance(v, str) and v for v in instances) or len(set(instances)) != 2:
            raise ValueError("invalid agent instances")
    if replay:
        if not isinstance(meta.get("engine"), dict) or "clients" not in meta["engine"]:
            raise ValueError("missing SC2 client reports")
        _check_spawns(directory, meta["players"])
    players = []
    for seat, key in enumerate((game["player_0"], game["player_1"])):
        if meta["players"][seat]["model_key"] != key or meta["players"][seat]["player"] != seat:
            raise ValueError("wrong player")
        if models is not None:
            _check_model_seat(directory, seats[seat], models[key])
        folder = directory / f"player_{seat}"
        row = Evaluator.evaluate_episode(folder)
        expected = {**config.to_dict(), "opponent": "agent", "player_name": folder.name}
        if (row["config"] != expected or row["status"] != "completed"
                or not row["game_time_seconds"] or not row["decision_count"]):
            raise ValueError("invalid player record")
        _check_player_files(folder, row, model_seat="model_name" in seats[seat])
        if replay:
            if meta["players"][seat].get("episode_id") != row["episode_id"]:
                raise ValueError("episode belongs to another seat")
            row["sc2_player_id"] = meta["players"][seat]["sc2_player_id"]
        players.append(row)
    if players[0]["episode_id"] == players[1]["episode_id"]:
        raise ValueError("duplicate player episode")
    if not valid_versus_outcome({"players": players, "engine": meta.get("engine", {})}):
        raise ValueError("inconsistent results")
    times = [p["game_time_seconds"] for p in players]
    if not all(math.isfinite(t) and t > 0 for t in times) or max(times) - min(times) > 1:
        raise ValueError("inconsistent final clocks")
    if players[0]["end_reason"] == "time_limit" and (
            config.game_time_limit_seconds is None or not 0 <= max(times) - config.game_time_limit_seconds <= 1):
        raise ValueError("invalid time limit")
    if replay:
        clients = meta["engine"]["clients"]
        frame = clients[0]["game_loop"]
        limit = config.game_time_limit_seconds
        if any(abs(t * FRAMES_PER_SECOND - frame) >= 1 for t in times):
            raise ValueError("player clocks disagree with the SC2 final frame")
        if limit is not None:
            deadline = deadline_loop(limit)
            if frame > deadline or (players[0]["end_reason"] == "time_limit" and frame != deadline):
                raise ValueError("SC2 final frame disagrees with the time limit")
        _check_replay(directory, meta["players"], players)
    winner = next((game[f"player_{i}"] for i, row in enumerate(players)
                   if row["result"] == "Result.Victory"), "tie")
    return dict(status="completed", winner=winner, error=None,
                game_time_seconds=max(times))


def _worker(config, root, max_decisions, cancel, *, models, protocol, attempt):
    # The spawn pool gives each game its own interpreter and SC2 clients.
    temp = PROJECT / "temp"
    temp.mkdir(exist_ok=True)
    tempfile.tempdir = os.environ["TMPDIR"] = str(temp)
    info = play_match(config, models, record_dir=root / attempt,
                      options=protocol["options"], backend=protocol["backend"],
                      order_by_spawn=protocol["backend"] == "sharpy",
                      max_decisions=max_decisions, cancel_event=cancel)
    if not valid_versus_outcome(info):
        if "blocked_player" in info:
            key = models[info["blocked_player"]]["key"]
            return {"status": "failed", "blocked_model": key,
                    "error_type": f"{key} HTTP {info['http_status']}"}
        return {"status": "failed", "error_type": "/".join(
            str(p.get("end_reason") or "unknown") for p in info["players"])}
    return {"status": "completed"}


def _live_time(attempt):
    times = []
    for path in attempt.glob("*/player_*/metrics.json"):
        try:
            data = _read(path)
            if not isinstance(data, dict):
                continue
            calls = data.get("model_calls", [])
            if not isinstance(calls, list):
                continue
            if calls:
                if isinstance(calls[-1], dict):
                    seconds = float(calls[-1].get("game_time_seconds") or 0)
                    if math.isfinite(seconds) and seconds >= 0:
                        times.append(seconds)
            elif data.get("episode_id"):
                # The first turn is recorded when its next observation arrives.
                # API calls may already be in progress on the opening frame.
                times.append(0.0)
        except (OSError, ValueError, TypeError, OverflowError):
            continue  # The writer may be replacing this tick's metrics.
    return max(times, default=None)


def _attempt(game):
    return Path("matches") / game["id"] / f"attempt_{game['attempts']:03d}"


def _collect(root, game, config, protocol):
    attempt = _attempt(game)
    markers = list((root / attempt).glob("*/match.json"))
    if len(markers) != 1:
        return False
    try:
        result = _result(markers[0].parent, game, config, replay=protocol["backend"] == "sharpy",
                         models=protocol["models"])
    except (OSError, EOFError, ValueError, TypeError, KeyError, IndexError, zlib.error):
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
            finished = summary.get("finished_at")
            game.update(error=summary.get("error"), finished_at=finished if isinstance(finished, str) else None)
            if _collect(root, game, _config(game, protocol), protocol):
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
        blocked = {}
        started = 0
        last_poll = float("-inf")

        def save(status="running"):
            progress.update(status=status, updated_at=now(),
                            valid_games=sum(g["status"] == "completed" for g in games),
                            expected_valid_games=len(games))
            atomic_json(root / "progress.json", progress)
            # Reuse the recorder's Windows sharing-lock retries for the live page.
            TrajectoryRecorder._write_atomic_text(root / "report.html", render_report(progress))

        def tick():
            nonlocal last_poll
            if time.monotonic() - last_poll >= 10:
                last_poll = time.monotonic()
                for game in games:
                    if game["status"] == "running":
                        game["game_time_seconds"] = _live_time(root / _attempt(game))
                save()

        def blocked_game(game):
            for key in (game["player_0"], game["player_1"]):
                if key in blocked:
                    game.update(status="blocked", error=blocked[key])
                    return True
            return False

        def enqueue(game):
            if blocked_game(game):
                return
            if game["attempts"] >= max_attempts:
                game.update(status="failed", error=game["error"] or "attempt_limit")
                return
            game["status"] = "pending"
            jobs.append(game)
            configs.append(_config(game, protocol))

        def make_job(index):
            nonlocal started
            started = index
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
            if not _collect(root, game, configs[index-1], protocol):
                game.update(status="failed", error=result.get("error_type") or "invalid_records")
                if result.get("blocked_model") in models:
                    blocked[result["blocked_model"]] = game["error"]
                    # Only remove jobs that have not been dispatched. Active
                    # workers retain their original 1-based result indices.
                    for i in range(len(jobs) - 1, started - 1, -1):
                        if blocked_game(jobs[i]):
                            del jobs[i], configs[i]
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
                        seating="spawn_xy" if args.backend == "sharpy" else "client",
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
