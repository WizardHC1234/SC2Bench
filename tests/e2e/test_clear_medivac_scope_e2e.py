"""Short native regression of real clear parties and isolated-healer safety."""
import json
import os

import pytest

from tests.e2e.test_base_abilities_e2e import _install, _spot, _wait
from tests.helpers.drive import drive

pytestmark = pytest.mark.skipif(os.environ.get("SC2BENCH_E2E") != "1", reason="real SC2 opt-in")


def test_native_clear_air_party_moves_and_ground_loss_still_waits(monkeypatch, tmp_path):
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
    _ensure_runtime_paths()
    from sc2bench_env.backends.sharpy.acts import ActCombatMission
    from sc2bench_env.backends.sharpy.bot import BenchBot
    from sc2bench_env.backends.sharpy.clear_search import SearchTarget
    from sc2bench_env.recording.trajectory import source_fingerprints
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.position import Point2
    from sharpy.managers.core.roles import UnitTask

    state = {"phase": "spawn_clear", "probe_tags": set(), "samples": [], "commands": [], "errors": []}
    source = source_fingerprints()
    original_do = BenchBot.do

    def record_do(ai, command, *args, **kwargs):
        result = original_do(ai, command, *args, **kwargs)
        if command.unit.tag in state["probe_tags"]:
            target = command.target
            state["commands"].append({"time": float(ai.time), "tag": command.unit.tag,
                "ability": command.ability.name, "accepted": bool(result),
                "target": list(target) if isinstance(target, Point2) else getattr(target, "tag", target),
                "actual_act_controller": state.get("controller", False)})
        return result

    monkeypatch.setattr(BenchBot, "do", record_do)

    async def make_act(watch, style, zone_id, units):
        mission = ActCombatMission(style, zone_id, {"marine": 1, "medivac": 1})
        await mission.start(watch.knowledge)
        mission._tags, mission._bound = [unit.tag for unit in units], True
        return mission

    def native_orders(unit):
        return [{"ability_id": int(order.ability_id), "target_tag": int(order.target_unit_tag),
                 "target_xy": [order.target_world_space_pos.x, order.target_world_space_pos.y]
                 if order.HasField("target_world_space_pos") else None} for order in unit._proto.orders]

    async def collect(watch):
        ai = watch.ai
        if state.get("announced_phase") != state["phase"]:
            print("PROBE " + state["phase"] + " at " + str(round(float(ai.time), 3)), flush=True)
            state["announced_phase"] = state["phase"]
        for error in ai.state.action_errors:
            if error.unit_tag in state["probe_tags"]:
                state["errors"].append({"time": float(ai.time), "tag": int(error.unit_tag),
                                        "ability": int(error.ability_id), "result": int(error.result)})
        if state["phase"] == "spawn_clear":
            ping = (await ai.client.ping()).ping
            state["game_version"] = ping.game_version
            natural = watch.zone_manager.own_natural.center_location
            origin = _spot(watch, natural.towards(ai.game_info.map_center, 20), 2)
            # Public-map fixture objectives; no enemy locations or vision cheats.
            goal_a = _spot(watch, origin, 23)
            goal_b = origin.towards(goal_a, -23)
            area = ai.game_info.playable_area
            assert area.x <= goal_b.x < area.x + area.width and area.y <= goal_b.y < area.y + area.height
            state.update(origin=list(origin), goals=[list(goal_a), list(goal_b)])
            await ai.client.debug_create_unit([[U.MARINE, 1, origin, ai.player_id], [U.MEDIVAC, 1, origin, ai.player_id]])
            state["phase"] = "bind_clear"
            return
        candidates = ai.units.of_type({U.MARINE, U.MEDIVAC})
        if state["phase"] == "bind_clear":
            if len(candidates) != 2:
                return
            mission = await make_act(watch, "clear", "", candidates)
            mission.clear_search._initialized = True
            mission.clear_search.route = [SearchTarget(name, Point2(point), "search_point")
                for name, point in zip(("fixture_a", "fixture_b"), state["goals"])]
            state.update(act=mission, clear_start=float(ai.time), phase="clear",
                         original_med_tag=candidates(U.MEDIVAC).first.tag,
                         clear_origin=list(candidates(U.MEDIVAC).first.position))
            state["probe_tags"].update(candidates.tags)
        if state["phase"] == "bind_defend":
            fresh = candidates.filter(lambda unit: unit.tag not in state["probe_tags"])
            if len(fresh) != 2:
                return
            mission = state["defend_act"]
            mission._tags, mission._bound = list(fresh.tags), True
            state.update(act=mission, phase="defend_alive", phase_start=float(ai.time))
            state["probe_tags"].update(fresh.tags)
        units = ai.units.tags_in(state["probe_tags"])
        ai.bench_combat_tags = set(getattr(ai, "bench_combat_tags", ())) | state["probe_tags"]
        watch.roles.set_tasks(UnitTask.Reserved, units)
        mission = state["act"]
        med = next((unit for unit in units if unit.tag in mission._tags and unit.type_id == U.MEDIVAC), None)
        ground = [unit for unit in units if unit.tag in mission._tags and unit.type_id == U.MARINE]
        if med is None or state["phase"] == "complete":
            return
        before = bool(getattr(mission._micro_rules, "support_ground_expected", False))
        sample = {"time": float(ai.time), "loop": int(ai.state.game_loop), "phase": state["phase"],
                  "style": mission.style, "med_tag": med.tag, "xy": list(med.position),
                  "hp": float(med.health), "cargo": med.cargo_used, "native_orders": native_orders(med),
                  "ground_tags": [unit.tag for unit in ground], "parent_expected_before": before}
        state["controller"] = True
        try:
            await mission.execute()
        finally:
            state["controller"] = False
        sample["parent_expected_after"] = bool(getattr(mission._micro_rules, "support_ground_expected", False))
        sample["mission_phase"] = mission.phase
        sample["parties"] = [{"flying": party.flying, "tags": sorted(party.tags),
                              "current": list(party.current.position) if party.current else None,
                              "approach": list(party.approach) if party.approach is not None else None}
                             for party in mission.clear_search._parties]
        state["samples"].append(sample)
        if state["phase"] == "clear" and ai.time - state["clear_start"] >= 4:
            state["clear_displacement"] = med.distance_to(Point2(state["clear_origin"]))
            registry = ai.zone_registry
            zone_id = min(registry.zone_ids, key=lambda zone: Point2(registry.center_for(zone)).distance_to(ground[0]))
            state["attack_target_zone"] = zone_id
            assert Point2(registry.center_for(zone_id)).distance_to(ground[0]) < 23
            mission.update_order("attack", zone_id, False, 1)
            state.update(phase="attack_alive", phase_start=float(ai.time))
        elif state["phase"] in {"attack_alive", "defend_alive"} and ai.time - state["phase_start"] >= 1:
            assert mission.phase == "fight" and med.cargo_used == 0, sample
            if state["phase"] == "defend_alive":
                assert med.distance_to(Point2(state["defend_station"])) <= 6, sample
            await ai.client.debug_kill_unit([unit.tag for unit in ground])
            state.update(phase=state["phase"].replace("alive", "removed"))
        elif state["phase"] in {"attack_removed", "defend_removed"} and not ground:
            state.update(phase=state["phase"].replace("removed", "hold"), phase_start=float(ai.time),
                         hold_origin=list(med.position), hold_displacement=0.0)
        elif state["phase"] in {"attack_hold", "defend_hold"}:
            state["hold_displacement"] = max(state["hold_displacement"], med.distance_to(Point2(state["hold_origin"])))
            if ai.time - state["phase_start"] >= 2:
                state[state["phase"] + "_max_displacement"] = state["hold_displacement"]
                if state["phase"] == "defend_hold":
                    state["phase"] = "complete"
                else:
                    defend = await make_act(watch, "defend", state["attack_target_zone"], [])
                    _, zone = defend._resolve_zone()
                    point = defend._defend_station(zone, zone.center_location)
                    state.update(defend_act=defend, defend_station=list(point), phase="bind_defend")
                    await ai.client.debug_create_unit([[U.MARINE, 1, point, ai.player_id], [U.MEDIVAC, 1, point, ai.player_id]])

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path / "episode")
    try:
        env.reset(EpisodeConfig(race="terran", enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=60,
                                terran_formation="roles"))
        for _ in range(40):
            _, _, done, _ = drive(env, [_wait(1)])
            if done or state["phase"] == "complete":
                break
        assert state["phase"] == "complete", state["phase"]
        assert state["game_version"].startswith("5.0.17."), state["game_version"]
        clear = [sample for sample in state["samples"] if sample["phase"] == "clear"]
        assert any(len(sample["parties"]) >= 2 for sample in clear)
        assert all(sample["parent_expected_before"] == sample["parent_expected_after"] for sample in clear)
        assert state["clear_displacement"] >= 3, state["clear_displacement"]
        assert any(any(order["ability_id"] == 16 and order["target_xy"] is not None
                       and Point2(order["target_xy"]).distance_to(Point2(sample["xy"])) > 2
                       for order in sample["native_orders"]) for sample in clear)
        assert state["attack_hold_max_displacement"] <= 1.5, state["attack_hold_max_displacement"]
        assert state["defend_hold_max_displacement"] <= 1.5, state["defend_hold_max_displacement"]
        assert not state["errors"], state["errors"]
    finally:
        state["source_fingerprints"] = source
        state["source_unchanged"] = source == source_fingerprints()
        serializable = {key: value for key, value in state.items() if key not in {"act", "defend_act"}}
        serializable["probe_tags"] = sorted(serializable["probe_tags"])
        (tmp_path / "clear_medivac_scope_native.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        env.close()
