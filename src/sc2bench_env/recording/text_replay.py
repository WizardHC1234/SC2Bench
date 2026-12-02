"""Postgame, omniscient text evidence. Does not change live-agent observations.

Run the replay once per player: SC2 omits enemy orders and several economy
fields even with disable_fog=True. Tracker events supplement sampled states;
they are not a substitute for a simulation of the replay.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile

from .reader import read_episode

LOOPS_PER_SECOND = 22.4
SCHEMA_VERSION = "sc2bench.text_replay.v1"


def tracker_tag_from_api(tag) -> str:
    """Tracker stores the low 32 bits; retain the full API tag separately.

    Export validates this correspondence against decoded tracker entities and
    rejects collisions instead of silently assuming a new build is compatible.
    """
    return str(int(tag) & 0xFFFFFFFF)


def dump_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_row(stream, value) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def _plain(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _proto(message):
    from google.protobuf.json_format import MessageToDict
    return MessageToDict(message, preserving_proto_field_name=True)


def image_rle(grid) -> dict:
    """SC2 ImageData in API row order, each row encoded as [value, run_length]."""
    import numpy as np
    width, height = grid.size.x, grid.size.y
    if not width or not height:
        return {"width": width, "height": height, "rows": []}
    values = np.frombuffer(grid.data, dtype=np.uint8)
    if grid.bits_per_pixel == 1:
        values = np.unpackbits(values, bitorder="big")
    elif grid.bits_per_pixel != 8:
        raise ValueError(f"Unsupported SC2 bitmap depth: {grid.bits_per_pixel}")
    if len(values) < width * height:
        raise ValueError("Incomplete SC2 bitmap")
    rows = []
    for row in values[:width * height].reshape(height, width):
        runs = []
        for item in row:
            value = int(item)
            if runs and runs[-1][0] == value:
                runs[-1][1] += 1
            else:
                runs.append([value, 1])
        rows.append(runs)
    return {"width": width, "height": height, "bits_per_pixel": grid.bits_per_pixel,
            "encoding": "row_rle_value_count", "rows": rows}


def _decode_replay(path: Path):
    import mpyq
    from s2protocol import versions
    archive = mpyq.MPQArchive(io.BytesIO(path.read_bytes()))
    header = versions.latest().decode_replay_header(archive.header["user_data_header"]["content"])
    protocol = versions.build(header["m_version"]["m_baseBuild"])
    details = protocol.decode_replay_details(archive.read_file("replay.details"))
    metadata = json.loads(archive.read_file("replay.gamemetadata.json"))
    return archive, header, protocol, details, metadata


def tracker_rows(protocol, data):
    owners = {}
    for event in protocol.decode_replay_tracker_events(data):
        tag = None
        if "m_unitTagIndex" in event:
            tag = str(protocol.unit_tag(event["m_unitTagIndex"], event["m_unitTagRecycle"]))
        player = event.get("m_playerId", event.get("m_controlPlayerId"))
        if tag is not None and player is not None:
            owners[tag] = player
        if player is None and tag is not None:
            player = owners.get(tag)
        loop = event["_gameloop"]
        yield {"source": "replay_tracker", "event_type": event["_event"].rsplit(".", 1)[-1],
               "game_loop": loop, "game_time_seconds": loop / LOOPS_PER_SECOND,
               "player_id": player, "unit_tag": tag, "data": _plain(event)}


def _export_events(archive, protocol, episode: Path, destination: Path):
    rows = list(tracker_rows(protocol, archive.read_file("replay.tracker.events")))
    # User IDs and player IDs differ; map only from authoritative setup events.
    users = {r["data"]["m_userId"]: r["data"]["m_playerId"] for r in rows
             if r["event_type"] == "SPlayerSetupEvent" and r["data"].get("m_userId") is not None}
    for source, member, decoder in (
        ("replay_game", "replay.game.events", protocol.decode_replay_game_events),
        ("replay_message", "replay.message.events", protocol.decode_replay_message_events),
    ):
        for event in decoder(archive.read_file(member)):
            loop = event["_gameloop"]
            user_id = (event.get("_userid") or {}).get("m_userId")
            rows.append({"source": source, "event_type": event["_event"].rsplit(".", 1)[-1],
                         "game_loop": loop, "game_time_seconds": loop / LOOPS_PER_SECOND,
                         "user_id": user_id, "player_id": users.get(user_id), "data": _plain(event)})
    evaluation = episode / "evaluation.jsonl.gz"
    if evaluation.exists():
        with gzip.open(evaluation, "rt", encoding="utf-8") as stream:
            for line in stream:
                data = json.loads(line)
                event = data.get("event", data)
                seconds = event.get("game_time_seconds")
                loop = data.get("game_loop")
                if loop is None and seconds is not None:
                    loop = round(seconds * LOOPS_PER_SECOND)
                rows.append({"source": "platform_record", "event_type": event.get("type", data["kind"]),
                             "game_loop": loop, "time_basis": "platform_game_clock",
                             "player_id": data.get("player_id", 1), "data": data})
    rows.sort(key=lambda row: (-1 if row.get("game_loop") is None else row["game_loop"]))
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            write_row(stream, row)
    return dict(Counter(row["source"] for row in rows))


def _export_interactions(record, destination: Path, call_trace: Path | None):
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        sessions = record["decision_sessions"] or [record["session"]]
        for index, session in enumerate(sessions):
            write_row(stream, {"kind": "session", "player_id": 1, "session_index": index,
                               "data": {k: v for k, v in session.items() if k != "messages"}})
            for message_index, message in enumerate(session["messages"]):
                write_row(stream, {"kind": "message", "player_id": 1, "session_index": index,
                                   "message_index": message_index, "data": message})
        for call in (record.get("metrics") or {}).get("model_calls", []):
            write_row(stream, {"kind": "model_call_metrics", "player_id": 1, "data": call})
        if call_trace is not None:
            with call_trace.open(encoding="utf-8") as calls:
                for line in calls:
                    write_row(stream, {"kind": "model_exchange", "player_id": 1, "data": json.loads(line)})


async def _capture_player(replay, player_id, end_loop, stride, destination, map_path):
    from sc2.main import get_replay_version
    from sc2.sc2process import SC2Process
    from s2clientprotocol import sc2api_pb2 as pb
    from sc2bench_env.backends.sharpy.compat import quiet_sc2_client
    quiet_sc2_client()
    build, data_hash = get_replay_version(str(replay))
    counts, loops = Counter(), []
    async with SC2Process(fullscreen=False, base_build=build, data_hash=data_hash) as controller:
        response = await controller._execute(start_replay=pb.RequestStartReplay(
            replay_path=str(replay), observed_player_id=player_id, disable_fog=True,
            options=pb.InterfaceOptions(raw=True, score=True), realtime=False))
        if response.start_replay.HasField("error"):
            raise RuntimeError(f"Replay player {player_id} failed: {response.start_replay}")
        data = (await controller._execute(data=pb.RequestData(
            unit_type_id=True, ability_id=True, upgrade_id=True))).data
        unit_names = {unit.unit_id: unit.name for unit in data.units}
        ability_names = {a.ability_id: a.friendly_name or a.button_name or a.link_name for a in data.abilities}
        upgrade_names = {u.upgrade_id: u.name for u in data.upgrades}
        if map_path is not None:
            info = (await controller._execute(game_info=pb.RequestGameInfo())).game_info
            raw = info.start_raw
            dump_json(map_path, {"schema_version": SCHEMA_VERSION, "map_name": info.map_name,
                                "map_size": _proto(raw.map_size), "playable_area": _proto(raw.playable_area),
                                "start_locations": [_proto(p) for p in raw.start_locations],
                                "players": [_proto(p) for p in info.player_info],
                                "coordinates": "SC2 world coordinates; grids indexed rows[y][x] in API order",
                                "pathing_grid": image_rle(raw.pathing_grid),
                                "placement_grid": image_rle(raw.placement_grid),
                                "terrain_height": image_rle(raw.terrain_height),
                                "resource_locations": "See initial_neutral_units from replay tracker; sampled raw neutral units also appear in states.jsonl"})
        with destination.open("w", encoding="utf-8", newline="\n") as stream:
            while True:
                response = await controller._execute(observation=pb.RequestObservation())
                observed = response.observation
                obs = observed.observation
                loop = obs.game_loop
                if loops and loop <= loops[-1]:
                    break
                if obs.player_common.player_id != player_id:
                    raise RuntimeError(f"Replay perspective mismatch for player {player_id} at {loop}")
                loops.append(loop)
                common = {"game_loop": loop, "game_time_seconds": loop / LOOPS_PER_SECOND,
                          "perspective_player_id": player_id}
                write_row(stream, {**common, "kind": "player", "player_id": player_id,
                                   "resources": _proto(obs.player_common), "score": _proto(obs.score),
                                   "upgrades": [{"id": u, "name": upgrade_names.get(u)} for u in obs.raw_data.player.upgrade_ids],
                                   "map_state": {"creep": image_rle(obs.raw_data.map_state.creep),
                                                 "visibility": image_rle(obs.raw_data.map_state.visibility)},
                                   "visibility_basis": "omniscient_replay_not_original_player_vision",
                                   "effects": [_proto(e) for e in obs.raw_data.effects],
                                   "actions_since_previous_sample": [_proto(a) for a in observed.actions],
                                   "action_errors": [_proto(e) for e in observed.action_errors]})
                for unit in obs.raw_data.units:
                    # SC2 API neutrals usually have owner 16; tracker uses 0.
                    neutral = unit.alliance == 3
                    owner = 0 if neutral else unit.owner
                    if owner != player_id and not (player_id == 1 and neutral):
                        continue
                    value = _proto(unit)
                    value["unit_name"] = unit_names.get(unit.unit_type)
                    if owner == player_id:
                        # Empty repeated fields are meaningful for own units:
                        # no active order differs from unavailable enemy data.
                        value["orders"] = [_proto(order) for order in unit.orders]
                        value["passengers"] = [_proto(passenger) for passenger in unit.passengers]
                    for order in value.get("orders", []):
                        order["ability_name"] = ability_names.get(order.get("ability_id"))
                        if order.get("target_unit_tag"):
                            order["target_tracker_tag"] = tracker_tag_from_api(order["target_unit_tag"])
                    write_row(stream, {**common, "kind": "unit", "player_id": owner,
                                       "unit_tag": tracker_tag_from_api(unit.tag),
                                       "api_unit_tag": str(unit.tag), "data": value})
                    counts[str(owner)] += 1
                if loop >= end_loop or observed.player_result or response.status == pb.ended:
                    break
                await controller._execute(step=pb.RequestStep(count=min(stride, end_loop - loop)))
    if not loops or loops[-1] < end_loop - 1:
        raise RuntimeError(f"Incomplete replay for player {player_id}: {loops[-1:]}, expected {end_loop}")
    return {"sample_loops": loops, "unit_rows_by_owner": dict(counts)}


def _merge_states(paths, destination):
    """Merge aligned own-player captures without fabricating missing snapshots."""
    import heapq
    def rows(path):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for row in heapq.merge(*(rows(path) for path in paths), key=lambda item: item["game_loop"]):
            write_row(stream, row)


def validate_unit_tags(states: Path, tracker_tags: set[str]) -> dict:
    """Validate cross-source identity for every sampled unit, not just a fixture."""
    mapping = {}
    with states.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] != "unit":
                continue
            tag, api_tag = row["unit_tag"], row["api_unit_tag"]
            if tag not in tracker_tags:
                raise ValueError(f"Sampled unit {api_tag} has no matching tracker tag {tag}")
            if tag in mapping and mapping[tag] != api_tag:
                raise ValueError(f"Multiple API unit IDs map to tracker tag {tag}")
            mapping[tag] = api_tag
    return {"sampled_unit_tags": len(mapping), "all_matched_tracker": True}


def export_match(episode: str | Path, output: str | Path, *, sample_step: int = 112,
                 call_trace: Path | None = None) -> Path:
    """Export one completed 1v1 Environment episode, failing closed on missing replay.

    Requires an installed matching SC2 build and s2protocol/mpyq. Output must not
    exist. A partial export is retained with a .partial- prefix, never published.
    """
    if type(sample_step) is not int or sample_step < 1:
        raise ValueError("sample_step must be a positive integer (SC2 game loops)")
    episode, output = Path(episode).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    replay = episode / "replay.SC2Replay"
    if not replay.is_file():
        raise FileNotFoundError(f"A saved replay is required: {replay}")
    record = read_episode(episode)
    summary = record["summary"] or {}
    if summary.get("status") != "completed" or summary.get("end_reason") not in {"game_ended", "time_limit"}:
        raise ValueError("Export requires a completed game or an explicit game-time limit")
    archive, header, protocol, details, metadata = _decode_replay(replay)
    players = sorted(p["PlayerID"] for p in metadata["Players"])
    if players != [1, 2]:
        raise ValueError("The minimum exporter supports 1v1 player IDs 1 and 2")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    end_loop = header["m_elapsedGameLoops"]
    captures = []
    for player in players:
        print(f"export: player={player} end_loop={end_loop} sample_step={sample_step}", flush=True)
        captures.append(asyncio.run(_capture_player(replay, player, end_loop, sample_step,
                                                    staging / f"player_{player}.jsonl",
                                                    staging / "map.json" if player == 1 else None)))
    if captures[0]["sample_loops"] != captures[1]["sample_loops"]:
        raise RuntimeError("Replay player samples are not aligned")
    temporary = [staging / f"player_{p}.jsonl" for p in players]
    _merge_states(temporary, staging / "states.jsonl")
    for path in temporary:
        path.unlink()
    tag_validation = validate_unit_tags(staging / "states.jsonl", {
        row["unit_tag"] for row in tracker_rows(protocol, archive.read_file("replay.tracker.events"))
        if row["unit_tag"] is not None
    })
    event_counts = _export_events(archive, protocol, episode, staging / "events.jsonl")
    map_data = json.loads((staging / "map.json").read_text(encoding="utf-8"))
    map_data["initial_neutral_units"] = [
        {"unit_tag": row["unit_tag"], "unit_type": row["data"].get("m_unitTypeName"),
         "x": row["data"].get("m_x"), "y": row["data"].get("m_y"),
         "source": "replay_tracker_integer_coordinates"}
        for row in tracker_rows(protocol, archive.read_file("replay.tracker.events"))
        if row["game_loop"] == 0 and row["player_id"] == 0 and row["event_type"] == "SUnitBornEvent"
    ]
    dump_json(staging / "map.json", map_data)
    _export_interactions(record, staging / "interactions.jsonl", call_trace)
    shutil.copy2(replay, staging / "replay.SC2Replay")
    dump_json(staging / "match.json", {
        "schema_version": SCHEMA_VERSION, "source_episode": str(episode),
        "episode_metadata": record["metadata"], "result": record["summary"],
        "outcome_source": "Use result.end_reason from the environment. A time-limit forced leave is not a natural win/loss; replay results are retained as raw metadata.",
        "replay_metadata": metadata, "replay_details": _plain(details),
        "replay_sha256": hashlib.sha256(replay.read_bytes()).hexdigest(),
        "time": {"unit": "game_loop", "loops_per_second": LOOPS_PER_SECOND,
                 "end_game_loop": end_loop, "sample_step": sample_step,
                 "sample_interval_seconds": sample_step / LOOPS_PER_SECOND},
        "captures": {str(p): c for p, c in zip(players, captures)}, "event_counts": event_counts,
        "unit_identity": {"unit_tag": "Canonical tracker tag, decimal string; low 32 bits of API tag.",
                          "api_unit_tag": "Original 64-bit API ID; also retained in raw data.tag and target fields.",
                          "order_targets": "target_tracker_tag links an order to a canonical unit_tag; raw target_unit_tag is preserved.",
                          "validation": tag_validation},
        "coverage": {
            "states": "Both players from their own replay perspectives; available raw neutral units from player 1. Sampled, not every frame. Initial neutral layout is also in map.json.",
            "events": "All decoded tracker, game and message events, plus saved platform records; source fields retained.",
            "orders": "Own-player active orders at samples; game events may omit built-in AI command history.",
            "visibility": "Replay fog disabled. These snapshots are postgame evidence, not live-agent knowledge.",
            "interactions": "Original saved sessions and call metrics; built-in AI has no LLM transcript.",
            "exact_model_requests": call_trace is not None,
            "missing_fields": "Absent protobuf fields are unavailable, not inferred zeros or opponent intentions.",
        },
        "files": {
            "map.json": "Static grids, starts and coordinates; grids use per-row [value,count] RLE.",
            "states.jsonl": "Time-ordered player/unit rows; all states of both sides at each sample.",
            "events.jsonl": "Time-ordered replay and platform events. Null time means not recorded.",
            "interactions.jsonl": "Sessions, individual messages, call metrics and optional exact model exchanges.",
            "replay.SC2Replay": "Original replay for verification and re-extraction.",
        },
    })
    staging.rename(output)
    return output
