"""Compare native SCV repair IDs without assuming that a remap is executable."""
import json
import os

import pytest

from tests.e2e.test_base_abilities_e2e import _install, _spot, _wait
from tests.helpers.drive import drive

pytestmark = pytest.mark.skipif(os.environ.get("SC2BENCH_E2E") != "1", reason="real SC2 opt-in")


def test_compare_generic_and_scv_repair_native_results(monkeypatch, tmp_path):
    from sc2bench_env import Environment, EpisodeConfig
    from sc2.ids.ability_id import AbilityId as A
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.data import ActionResult
    from sc2.position import Point2
    from sharpy.managers.core.roles import UnitTask
    from s2clientprotocol import query_pb2 as query, raw_pb2 as raw, sc2api_pb2 as api

    state = {"phase": "spawn", "pairs": [], "errors": []}

    def native_orders(unit):
        return [{"ability_id": int(order.ability_id),
                 "target_tag": int(order.target_unit_tag),
                 "target_point": ([order.target_world_space_pos.x, order.target_world_space_pos.y]
                                  if order.HasField("target_world_space_pos") else None)}
                for order in unit._proto.orders]

    async def collect(act):
        ai = act.ai
        if state["phase"] == "spawn":
            ping = (await ai.client.ping()).ping
            state["game_version"] = ping.game_version
            state["data_version"] = ping.data_version
            state["initial_worker_tags"] = [worker.tag for worker in ai.workers]
            first = _spot(act, ai.start_location, 8)
            second = _spot(act, first, 10)
            state["points"] = [list(first), list(second)]
            await ai.client.debug_all_resources()
            await ai.client.debug_create_unit([
                [kind, 1, point, ai.player_id]
                for point in (first, second) for kind in (U.SCV, U.BATTLECRUISER)
            ])
            state["phase"] = "units"
            return

        # Keep native probes out of automatic gathering, repair and home micro.
        # This changes only this isolated fixture's roles, not production code.
        act.roles.set_tasks(UnitTask.Reserved, ai.workers)
        if state["phase"] == "units":
            workers = [u for u in ai.workers if u.tag not in state["initial_worker_tags"]]
            targets = list(ai.units(U.BATTLECRUISER))
            if len(workers) != 2 or len(targets) != 2:
                return
            for point, ability in zip(state["points"], (A.EFFECT_REPAIR, A.EFFECT_REPAIR_SCV)):
                point = Point2(point)
                worker = min(workers, key=lambda unit: unit.distance_to(point))
                target = min(targets, key=lambda unit: unit.distance_to(point))
                workers.remove(worker)
                targets.remove(target)
                state["pairs"].append({"ability_id": ability.value, "ability_name": ability.name,
                                       "worker_tag": worker.tag, "target_tag": target.tag,
                                       "samples": []})
            await ai.client.debug_set_unit_value([row["target_tag"] for row in state["pairs"]], 2, 250)
            state["phase"] = "damage"

        probe_tags = {row[key] for row in state["pairs"] for key in ("worker_tag", "target_tag")}
        ai.bench_combat_tags = set(getattr(ai, "bench_combat_tags", ())) | probe_tags
        ai.unit_tags_received_action.update(probe_tags)
        for unit in ai.units:
            if unit.tag in probe_tags:
                act.roles.set_task(UnitTask.Reserved, unit)
        by_tag = {unit.tag: unit for unit in ai.units if unit.tag in probe_tags}
        if len(by_tag) != len(probe_tags):
            return

        for error in ai.state.action_errors:
            if error.unit_tag in probe_tags:
                state["errors"].append({"game_loop": int(ai.state.game_loop), "time": float(ai.time),
                                        "unit_tag": int(error.unit_tag), "ability_id": int(error.ability_id),
                                        "result": int(error.result), "name": ActionResult(error.result).name})

        if state["phase"] == "damage":
            if any(by_tag[row["target_tag"]].health > 251 for row in state["pairs"]):
                return
            response = await ai.client._execute(query=query.RequestQuery(
                abilities=[query.RequestQueryAvailableAbilities(unit_tag=row["worker_tag"])
                           for row in state["pairs"]], ignore_resource_requirements=False,
            ))
            offers = {row.unit_tag: [int(ability.ability_id) for ability in row.abilities]
                      for row in response.query.abilities}
            for row in state["pairs"]:
                worker, target = by_tag[row["worker_tag"]], by_tag[row["target_tag"]]
                row["available_ids"] = offers.get(worker.tag, [])
                row["remaps"] = {str(ability_id): ai._game_data.abilities[ability_id].id.value
                                 for ability_id in row["available_ids"]
                                 if ability_id in ai._game_data.abilities}
                row["health_before"] = float(target.health)
                row["distance_before"] = float(worker.distance_to(target))
                result = await ai.client._execute(action=api.RequestAction(actions=[api.Action(
                    action_raw=raw.ActionRaw(unit_command=raw.ActionRawUnitCommand(
                        ability_id=row["ability_id"], unit_tags=[worker.tag], target_unit_tag=target.tag,
                    )),
                )]))
                row["submission_results"] = [int(code) for code in result.action.result]
                row["submission_result_names"] = [ActionResult(code).name for code in result.action.result]
            state["submitted_at"] = float(ai.time)
            state["resources_before"] = {"minerals": int(ai.minerals), "vespene": int(ai.vespene)}
            state["phase"] = "observe"

        if state["phase"] == "observe":
            for row in state["pairs"]:
                worker, target = by_tag[row["worker_tag"]], by_tag[row["target_tag"]]
                row["samples"].append({"time": float(ai.time), "game_loop": int(ai.state.game_loop),
                                       "health": float(target.health), "orders": native_orders(worker),
                                       "distance": float(worker.distance_to(target))})
                row["health_after"] = float(target.health)
                row["health_gain"] = float(target.health) - row["health_before"]
            if float(ai.time) - state["submitted_at"] >= 8:
                state["phase"] = "complete"

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path / "episode")
    try:
        env.reset(EpisodeConfig(race="terran", enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", game_time_limit_seconds=60, seed=1))
        for _ in range(40):
            _, _, done, _ = drive(env, [_wait(1)])
            if done or state["phase"] == "complete":
                break
        assert state["game_version"].startswith("5.0.17."), state
        assert state["phase"] == "complete", state
        assert len(state["pairs"]) == 2 and all(row["samples"] for row in state["pairs"]), state
        # Diagnosis records native results and HP evidence; neither ID is
        # assumed to succeed merely because GameData describes a remap.
        assert all(row["submission_results"] and "available_ids" in row for row in state["pairs"]), state
    finally:
        (tmp_path / "repair_native_comparison.json").write_text(
            json.dumps(state, indent=2), encoding="utf-8",
        )
        env.close()
