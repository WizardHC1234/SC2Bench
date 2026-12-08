"""Native movement regression for the observed mixed Terran first-wave size.

Debug spawning isolates platform movement from LLM production decisions. These
fixtures are not counted as model games or win-rate evidence.
"""
import json
import os
from pathlib import Path

import pytest

from sc2bench_env import Environment, ToolCall
from sc2bench_env.interface.config import EpisodeConfig
from tests.e2e.test_base_abilities_e2e import _install


pytestmark = pytest.mark.skipif(os.environ.get("SC2BENCH_E2E") != "1", reason="Requires SC2")


@pytest.mark.parametrize("formation", ["roles", "legacy"])
def test_large_ground_army_walks_with_medivacs(monkeypatch, formation):
    from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
    _ensure_runtime_paths()
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.position import Point2
    from sc2bench_env.backends.sharpy.micro import MissionMicroRules
    from sc2bench_env.recording.trajectory import source_fingerprints

    state = dict(formation=formation, setup=False, frames=[], errors=[], model_api_calls=0,
                 role_adjustments={}, role_adjustment_samples=[], local_context_calls=0,
                 source_fingerprints=source_fingerprints())
    composition = {"marine": 47, "marauder": 4, "siege_tank": 17, "medivac": 6}
    kinds = [U.MARINE, U.MARAUDER, U.SIEGETANK, U.SIEGETANKSIEGED, U.MEDIVAC]

    original_formation = MissionMicroRules.formation_action

    def trace_formation(rules, micro, unit, command, result):
        if rules.formation_context and unit.tag in rules.formation_context["tags"]:
            state["local_context_calls"] += 1
        adjusted = original_formation(rules, micro, unit, command, result)
        if adjusted is not result:
            name = unit.type_id.name
            state["role_adjustments"][name] = state["role_adjustments"].get(name, 0) + 1
            if len(state["role_adjustment_samples"]) < 4000:
                state["role_adjustment_samples"].append(dict(seconds=micro.ai.time,
                    tag=int(unit.tag), kind=name, position=list(unit.position),
                    route_point=list(result.position), adjusted_point=list(adjusted.position),
                    mission_goal=list(rules.formation_context["goal"]),
                    group_tags=[int(u.tag) for u in micro.group.units]))
        return adjusted

    monkeypatch.setattr(MissionMicroRules, "formation_action", trace_formation)

    async def collect(act):
        ai = act.ai
        if not state["setup"]:
            home = ai.bench_home_gather.home_point()
            await ai.client.debug_create_unit([
                [U.MARINE, 47, home, ai.player_id],
                [U.MARAUDER, 4, home, ai.player_id],
                [U.SIEGETANK, 17, home, ai.player_id],
                [U.MEDIVAC, 6, home, ai.player_id],
            ])
            state.update(setup=True, home=list(home), target=list(ai.enemy_start_locations[0]))
            return
        units = ai.units(set(kinds))
        if state.get("request_contact") and not state.get("contact_spawned"):
            ground = units.filter(lambda u: not u.is_flying)
            point = act.pather.find_path(ground.center, ai.enemy_start_locations[0], 10)
            await ai.client.debug_create_unit([
                [U.MARINE, 8, point, 3 - ai.player_id],
                [U.MARAUDER, 3, point, 3 - ai.player_id],
            ])
            state.update(contact_spawned=True, contact_point=list(point), contact_spawn_time=ai.time)
        for unit in units:
            state.setdefault("initial_positions", {}).setdefault(str(unit.tag), list(unit.position))
        state["errors"].extend(dict(seconds=ai.time, tag=int(e.unit_tag),
                                    ability=int(e.ability_id), result=int(e.result))
                               for e in ai.state.action_errors)
        state["frames"].append(dict(seconds=ai.time,
            phases=[getattr(t.get("_act"), "phase", None) for t in ai._macro_tasks
                    if t.get("action") == "combat" and not t.get("_disabled")],
            units=[dict(tag=int(u.tag), kind=u.type_id.name, xy=list(u.position),
                        assigned=u.tag in getattr(ai, "bench_combat_tags", set()),
                        passengers=[int(p.tag) for p in u.passengers],
                        orders=[o.ability.id.name for o in u.orders],
                        order_targets=[dict(point=[float(o.target.x), float(o.target.y)])
                                       if hasattr(o.target, "x") and hasattr(o.target, "y")
                                       else dict(tag=int(o.target)) for o in u.orders]) for u in units]))

    _install(monkeypatch, collect)
    output = Path("analysis/fog48k_163")
    output.mkdir(parents=True, exist_ok=True)
    env = Environment("sharpy", record_dir=f"records/formation_march_regression_20261208/{formation}")

    def step(calls=(), seconds=3):
        turn = env.begin_tool_turn()
        for name, arguments in [*calls, ("advance", {"seconds": seconds})]:
            result = turn.call(ToolCall(name, arguments))
            assert result.status != "rejected", result
        obs, feedback, done, info = env.step(turn.finish())
        assert not done, info
        return obs, feedback

    try:
        obs = env.reset(EpisodeConfig(race="terran", enemy_race="terran", opponent="veryeasy",
                        map_name="KairosJunctionLE", seed=1, terran_formation=formation,
                        game_time_limit_seconds=120))
        for _ in range(8):
            if all(obs.own_forces.free.get(k, 0) >= count for k, count in composition.items()):
                break
            obs, _ = step()
        assert all(obs.own_forces.free.get(k, 0) >= count for k, count in composition.items()), obs.own_forces
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        obs, feedback = step([("dispatch_group", dict(source="group_0", order="attack",
                                                      target=target, units=composition))])
        assert feedback.receipts[0].result == "accepted", feedback
        for _ in range(15):
            obs, _ = step()
        active = [f for f in state["frames"] if f["phases"]]
        assert active, "No active mission frames captured"
        assert all(p == "fight" for f in active for p in f["phases"]), "Ground army entered transport"
        assert not any(u["passengers"] for f in active for u in f["units"]), "Unexpected partial airlift"
        assert not any("LOAD_MEDIVAC" in order for f in active for u in f["units"] for order in u["orders"])
        last = active[-1]
        tanks = [u for u in last["units"] if u["kind"] in {"SIEGETANK", "SIEGETANKSIEGED"} and u["assigned"]]
        distances = [Point2(u["xy"]).distance_to(Point2(state["initial_positions"][str(u["tag"])])) for u in tanks]
        state["tank_displacements"] = distances
        assert len(tanks) == 17, f"Only {len(tanks)} of 17 tanks remained assigned"
        # Every Tank must get beyond the home exit, and the bulk of the
        # column must keep making progress during this fixed 48-second march.
        assert min(distances) > 35, distances
        assert sum(d > 55 for d in distances) >= 13, distances
        target_point = Point2(state["target"])
        tank_goal_distances = sorted(Point2(u["xy"]).distance_to(target_point) for u in tanks)
        medivacs = [u for u in last["units"] if u["kind"] == "MEDIVAC" and u["assigned"]]
        gaps = [tank_goal_distances[len(tanks)//2] - Point2(u["xy"]).distance_to(target_point) for u in medivacs]
        state["medivac_ahead_of_tank_median"] = gaps
        assert len(medivacs) == 6 and max(gaps) < 18, gaps
        assert not state["errors"], state["errors"]
        state["march_role_adjustments"] = dict(state["role_adjustments"])
        state["march_local_context_calls"] = state["local_context_calls"]
        assert not state["role_adjustments"], "Long travel must keep the original path, without role short stops"
        assert state["local_context_calls"] == 0, "Role deployment activated before local contact"

        # Test activation separately from travel performance: debug-spawn a
        # nearby enemy group, without changing either side's native commands.
        state["request_contact"] = True
        for _ in range(8):
            step(seconds=1)
        assert state.get("contact_spawned"), "Local contact fixture never spawned"
        if formation == "roles":
            assert state["local_context_calls"] > 0, "Roles never activated at local contact"
            assert sum(state["role_adjustments"].values()) > 0, "Role corrections were entirely bypassed"
        else:
            assert not state["role_adjustments"], "Legacy unexpectedly applied role corrections"
            assert state["local_context_calls"] == 0
        assert not state["errors"], state["errors"]
        assert state["source_fingerprints"] == source_fingerprints(), "Sources changed during native validation"
        state["passed"] = True
    finally:
        state["record_directory"] = str(env.record_path)
        env.close()
        (output / f"native_full_army_march_{formation}.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
