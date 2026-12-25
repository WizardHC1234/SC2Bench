"""Exercise near/far defense and persistent targeted withdrawal in the real game."""
import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("race,kind,key", [
    ("terran", "SIEGETANK", "siege_tank"),
    ("protoss", "STALKER", "stalker"),
    ("zerg", "HYDRALISK", "hydralisk"),
])
@pytest.mark.parametrize("near", [False, True])
def test_local_defense_and_zone_retreat(monkeypatch, tmp_path, race, kind, key, near):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.defense import PlanZoneDefenseSafe

    state = {}
    borrowed, after = set(), []
    settle = PlanZoneDefenseSafe._settle_emergency_defenders

    def inspect_defenders(plan, *args):
        settle(plan, *args)
        ai = plan.ai
        expedition = set(getattr(ai, "bench_combat_tags", ()))
        defending = expedition & ai.bench_emergency_defense_tags
        if "retreat" not in state:
            borrowed.update(defending)
        elif expedition and ai.enemy_units(U.MARAUDER).visible:
            after.append((ai.time, len(expedition), len(defending)))

    monkeypatch.setattr(PlanZoneDefenseSafe, "_settle_emergency_defenders", inspect_defenders)

    async def collect(act):
        ai = act.ai
        if not state:
            state["start"] = ai.time
            await ai.client.debug_create_unit([
                [getattr(U, kind), 5, ai.start_location.towards(ai.game_info.map_center, 6), 1],
            ])
            return
        units = ai.units.tags_in(getattr(ai, "bench_combat_tags", set()))
        if units and "raid" not in state and (near or units.closest_distance_to(ai.start_location) > 40):
            state["raid"] = ai.time
            await ai.client.debug_control_enemy()
            await ai.client.debug_create_unit([
                [U.MARAUDER, 3, ai.start_location.towards(ai.game_info.map_center, -5), 2],
            ])
        for enemy in ai.enemy_units(U.MARAUDER).visible:
            enemy.attack(ai.start_location)

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=95))
        for _ in range(8):
            if obs.own_forces.free.get(key, 0) >= 5:
                break
            obs, _, _, _ = drive(env, [_wait()])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        order = {"source": "group_0", "units": {key: 5}, "order": "attack", "target": target}
        _, feedback, _, _ = drive(env, [{"name": "dispatch_group", "arguments": order}, _wait()])
        assert feedback.receipts[0].result == "accepted"
        for _ in range(34):
            if borrowed or ("raid" in state and not near):
                break
            _, _, done, _ = drive(env, [_wait()])
            assert not done
        assert "raid" in state
        if near:
            assert borrowed, state
        else:
            obs, _, done, _ = drive(env, [_wait(4)])
            assert not done and not borrowed
            assert obs.combat["group_1"]["target"] == target
        state["retreat"] = True
        natural = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "own_natural")
        retreat = {"name": "retreat_group", "arguments": {"group": "group_1", "target": natural}}
        _, feedback, _, _ = drive(env, [retreat, _wait(4)])
        assert feedback.receipts[0].result == "accepted"
        assert after and all(count == 0 for _, _, count in after), after
        for _ in range(20):
            obs, _, done, _ = drive(env, [_wait()])
            assert not done
            group = obs.combat["group_1"]
            if group.get("phase") != "withdrawing":
                break
        assert group["style"] == "defend" and group["target"] == natural
        assert group.get("phase") != "withdrawing" and group["alive"].get(key, 0) > 0
        assert group["nearest_zone"] == natural, group
        assert not group.get("auto_defense_units"), group
        assert all(count == 0 for _, _, count in after), after
    finally:
        env.close()
