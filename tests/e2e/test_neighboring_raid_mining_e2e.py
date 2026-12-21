"""Resource lines at neighboring bases can share the same warning radius."""
import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_new_local_workers_mine_during_a_raid_at_the_natural(monkeypatch, tmp_path, race):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    setup, bank = {}, []

    async def collect(act):
        ai = act.ai
        main = act.zone_manager.own_main_zone
        if not setup:
            setup["worker"] = ai.workers.first.type_id
            target = act.zone_manager.own_natural.center_location
            await ai.client.debug_kill_unit([w.tag for w in ai.workers])
            # Keep the raid visible without putting any enemy in the main.
            await ai.client.debug_create_unit([
                [U.SIEGETANKSIEGED, 3, target, 2],
                [U.OBSERVER, 1, target, 1],
            ])
        if "stock" not in setup and ai.time > 3:
            setup["stock"] = ai.minerals
            origin = ai.start_location.towards(main.mineral_line_center, 4)
            await ai.client.debug_create_unit([[setup["worker"], 3, origin, ai.player_id]])
        if (ai.time > 3 and main.is_under_attack and main.assaulting_enemies
                and not main.known_enemy_units and not main.needs_evacuation):
            bank.append(ai.minerals)

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=60))
        drive(env, [_wait(18)])
        assert bank and max(bank) > setup["stock"], bank
    finally:
        env.close()


@pytest.mark.parametrize("race,hall", [
    ("terran", "COMMANDCENTER"), ("protoss", "NEXUS"), ("zerg", "HATCHERY"),
])
def test_transfer_to_third_near_an_unarmed_enemy_base(monkeypatch, tmp_path, race, hall):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    state = {}

    async def collect(act):
        ai = act.ai
        if not state:
            zones = act.zone_manager.expansion_zones
            goal = zones[2].center_location
            adjacent = zones[4].center_location
            assert zones[2].radius < goal.distance_to(adjacent) < zones[2].danger_radius
            state.update(worker=ai.workers.first.type_id, origin=zones[1].center_location,
                         goal=goal, main=ai.townhalls.first.tag)
            await ai.client.debug_create_unit([
                [getattr(U, hall), 1, goal, ai.player_id],
                [getattr(U, hall), 1, adjacent, 2],
                [U.OBSERVER, 1, adjacent, ai.player_id],
            ])
        if ai.time > 4 and "removed" not in state:
            state["removed"] = True
            await ai.client.debug_kill_unit([w.tag for w in ai.workers] + [state["main"]])
        if ai.time > 6 and "spawned" not in state:
            state["spawned"] = True
            await ai.client.debug_create_unit([[state["worker"], 6, state["origin"], ai.player_id]])
        state["arrived"] = ai.workers.closer_than(10, state["goal"]).amount

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race=race, opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=90))
        drive(env, [_wait(30)])
        assert state["arrived"] >= 4, state
    finally:
        env.close()
