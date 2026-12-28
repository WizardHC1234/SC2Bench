"""Observe healing across a quiet guard post in a real SC2 match."""

import pytest

from tests.e2e.test_base_abilities_e2e import _spot, _wait, pytestmark as requires_sc2
from tests.helpers.drive import drive

pytestmark = requires_sc2


@pytest.mark.parametrize("station", ["group_0", "defend"])
def test_stationed_medivac_closes_gap_and_heals(monkeypatch, tmp_path, station):
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

    _ensure_runtime_paths()
    from sc2.ids.ability_id import AbilityId as A
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sharpy.managers.core.roles import UnitTask
    from sc2bench_env.backends.sharpy.acts import ActCombatMission
    from sc2bench_env.backends.sharpy.gather import PlanHomeGather

    samples = []
    mission = None
    spawn = None
    hit_position = None
    original = PlanHomeGather.execute

    async def observe(watch):
        nonlocal mission, spawn, hit_position
        ai = watch.ai
        if ai.time < 2:
            return await original(watch)
        if spawn is None:
            center = watch.home_point()
            if station == "defend":
                mission = ActCombatMission("defend", "zone_1", {"marine": 1, "medivac": 1})
                await mission.start(watch.knowledge)
                _, zone = mission._resolve_zone()
                center = mission._defend_station(zone, zone.center_location)
            ground = _spot(watch, center, 4)
            formation = []
            if station == "group_0":
                # Occupy the center so the home rally does not pull the
                # marine into healing range before the test starts.
                formation = [[U.MARAUDER, 1, center.towards(ground, d), ai.player_id]
                             for d in (0, 1.22, 2.45)]
                spawn = center.offset((4.6, 0))
            else:
                spawn = center.towards(ground, -4)
            await ai.client.debug_create_unit([
                *formation,
                [U.MARINE, 1, ground, ai.player_id],
                [U.MEDIVAC, 1, spawn, ai.player_id],
            ])
            return await original(watch)
        units = ai.units.of_type({U.MARINE, U.MEDIVAC})
        if len(units) != 2:
            return await original(watch)
        med, marine = units(U.MEDIVAC).first, units(U.MARINE).first
        holding = all(u.is_using_ability({A.HOLDPOSITION, A.HOLDPOSITION_HOLD}) for u in units)
        if hit_position is None and holding:
            hit_position = med.position
            await ai.client.debug_set_unit_value([med.tag], 1, 100)
            await ai.client.debug_set_unit_value([marine.tag], 2, 10)
        elif hit_position is not None:
            samples.append((round(med.distance_to(marine), 2), marine.health,
                            round(med.distance_to(hit_position), 2), holding))
        if mission is not None:
            ai.bench_combat_tags = set(getattr(ai, "bench_combat_tags", ())) | units.tags
            watch.roles.set_tasks(UnitTask.Reserved, units)
            if not mission._bound:
                mission._tags, mission._bound = list(units.tags), True
            await mission.execute()
        return await original(watch)

    monkeypatch.setattr(PlanHomeGather, "execute", observe)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race="terran", enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=30))
        for _ in range(15):
            drive(env, [_wait(1)])
            if samples and samples[-1][1] == 45 and samples[-1][3]:
                break
        assert any(distance > 5.2 and hp == 10 for distance, hp, _, _ in samples), samples
        assert samples[-1][1] == 45, samples
        assert samples[-1][2] > 0.5 and samples[-1][3], samples
    finally:
        env.close()
