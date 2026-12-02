"""Repeat saved public tool calls to test production quantities after casualties.

No model, debug units or new strategy is used. The saved calls reproduce a
worker scout loss while SCV requests are running. Continue to terminal or 30 min.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sc2bench_env import Environment
from sc2bench_env.benchmark import Evaluator
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.tools import ToolCall
from sc2bench_env.recording.reader import read_episode
from sc2bench_env.backends.sharpy.races.terran import TerranAdapter


def _load_tracker_events(path: Path):
    """Decode native tracker events using the optional replay dependencies."""
    from mpyq import MPQArchive
    from s2protocol.versions import build, latest

    with path.open("rb") as stream:
        archive = MPQArchive(stream)
        header = latest().decode_replay_header(archive.header["user_data_header"]["content"])
        protocol = build(header["m_version"]["m_baseBuild"])
        events = list(protocol.decode_replay_tracker_events(archive.read_file("replay.tracker.events")))
    own_player = next(
        event["m_playerId"] for event in events
        if event["_event"].endswith("SPlayerSetupEvent") and event.get("m_userId") == 0
    )
    return own_player, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Saved source run root")
    parser.add_argument("--record-dir", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads((args.source / "run.json").read_text(encoding="utf8"))
    messages = read_episode(Path(source["record_directory"]))["messages"]
    config = EpisodeConfig(**{**source["episode_config"], "game_time_limit_seconds": 1800.0})
    root = args.record_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    env = Environment("sharpy", record_dir=root)
    orders, error, rejections = [], None, []
    code = ROOT / "src/sc2bench_env/backends/sharpy/macro.py"
    code_hash = hashlib.sha256(code.read_bytes()).hexdigest()
    try:
        obs = env.reset(config)
        turn = env.begin_tool_turn()
        for message in messages:
            if obs.terminated:
                break
            if message["role"] != "assistant":
                continue
            for raw in message.get("tool_calls", []):
                function = raw["function"]
                name = function["name"]
                arguments = json.loads(function["arguments"])
                result = turn.call(ToolCall(name, arguments))
                if result.status == "rejected":
                    rejections.append({"seconds": obs.game.game_time_seconds, "name": name})
                if name == "train" and result.status == "staged":
                    orders.append({"seconds": obs.game.game_time_seconds, "target": arguments["target"],
                                   "count": arguments.get("count", 1)})
                if name == "advance":
                    obs = env.step(turn.finish())[0]
                    if not obs.terminated:
                        turn = env.begin_tool_turn()
        while not obs.terminated:
            turn.call(ToolCall("advance", {"seconds": 15}))
            obs = env.step(turn.finish())[0]
            if not obs.terminated:
                turn = env.begin_tool_turn()
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        env.close()
    result = Evaluator.evaluate_episode(env.record_path)
    own, events = _load_tracker_events(env.record_path / "replay.SC2Replay")
    normalize = TerranAdapter().normalize_unit_name
    issued, produced, units, excess, seen = Counter(), Counter(), {}, [], set()
    cursor, worker_deaths = 0, 0
    for event in events:
        seconds = event["_gameloop"] / 22.4
        while cursor < len(orders) and orders[cursor]["seconds"] <= seconds:
            item = orders[cursor]
            issued[item["target"]] += item["count"]
            cursor += 1
        kind = event["_event"].split(".")[-1]
        tag = (event.get("m_unitTagIndex"), event.get("m_unitTagRecycle"))
        if kind in {"SUnitBornEvent", "SUnitInitEvent"}:
            name = event["m_unitTypeName"]
            name = name.decode() if isinstance(name, bytes) else name
            units[tag] = (event.get("m_upkeepPlayerId"), normalize(name.upper()))
        if kind == "SUnitBornEvent" and units[tag][0] == own and seconds > 0 and tag not in seen:
            seen.add(tag)
            target = units[tag][1]
            if target in {order["target"] for order in orders}:
                produced[target] += 1
                if produced[target] > issued[target]:
                    excess.append({"seconds": seconds, "target": target,
                                   "produced": produced[target], "requested": issued[target]})
        if kind == "SUnitDiedEvent" and units.get(tag) == (own, "scv"):
            worker_deaths += 1
    checks = {"episode_completed": result["status"] == "completed" and result["end_reason"] in {"game_ended", "time_limit"},
              "time_limit_respected": result["game_time_seconds"] <= 1801,
              "worker_loss_exercised": worker_deaths > 0,
              "no_unrequested_production": not excess,
              "no_rejected_source_tools": not rejections,
              "no_script_error": error is None}
    output = {"passed": all(checks.values()), "checks": checks, "source": str(args.source),
              "macro_source_sha256": code_hash, "record_directory": str(env.record_path),
              "result": result, "training_orders": orders, "native_produced": dict(produced),
              "excess_production": excess, "worker_deaths": worker_deaths, "rejections": rejections,
              "error": error}
    (root / "validation.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"passed": output["passed"], "checks": checks, "excess": excess,
                      "game_seconds": result["game_time_seconds"]}), flush=True)
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
