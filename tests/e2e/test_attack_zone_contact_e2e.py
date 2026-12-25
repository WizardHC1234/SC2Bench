"""A visible air contact beside the requested objective, beyond weapon range."""
import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("race,key,kind", [
    ("terran", "viking", "VIKINGFIGHTER"),
    ("protoss", "stalker", "STALKER"),
    ("zerg", "hydralisk", "HYDRALISK"),
])
def test_arrived_attack_intercepts_visible_flank(monkeypatch, tmp_path, race, key, kind):
    from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
    _ensure_runtime_paths()
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    state = {}
    shots = []

    async def collect(act):
        ai = act.ai
        if not state:
            await ai.client.debug_show_map()
            await ai.client.debug_control_enemy()
            zone = act.zone_manager.expansion_zones[3]
            center = zone.center_location
            state["center"] = center
            origin = ai.start_location.towards(ai.game_info.map_center, 6)
            await ai.client.debug_create_unit([[getattr(U, kind), 1, origin, ai.player_id]])
            return
        state["target"] = ai.zone_registry.id_for_center(state["center"])
        members = ai.units(getattr(U, kind)).tags_in(getattr(ai, "bench_combat_tags", set()))
        if not members:
            return
        unit = members.first
        if "spawn" not in state and unit.distance_to(state["center"]) < 14:
            state["spawn"] = ai.time
            # A stationary, harmless target isolates acquisition from kiting.
            point = state["center"].towards(ai.start_location, -13)
            await ai.client.debug_create_unit([[U.OVERSEERSIEGEMODE, 1, point, 3 - ai.player_id]])
            state["point"] = point
        for enemy in ai.enemy_units(U.OVERSEERSIEGEMODE).visible:
            state.setdefault("visible", ai.time)
            state["drift"] = max(state.get("drift", 0), enemy.distance_to(state["point"]))
            state["distance"] = round(unit.distance_to(enemy), 2)
            if unit.weapon_cooldown > 0 or enemy.health < enemy.health_max:
                shots.append(ai.time)

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=55))
        for _ in range(6):
            if obs.own_forces.free.get(key) and state.get("target"):
                break
            obs, _, _, _ = drive(env, [_wait(1)])
        order = dict(source="group_0", units={key: 1}, order="attack", target=state["target"])
        _, feedback, _, _ = drive(env, [{"name": "dispatch_group", "arguments": order}, _wait(25)])
        assert feedback.receipts[0].result == "accepted", (feedback.receipts, state)
        if not shots:
            drive(env, [_wait(15)])
        assert "visible" in state, state
        assert state["drift"] < 1, state
        assert shots and shots[0] - state["visible"] < 14, state
    finally:
        env.close()
