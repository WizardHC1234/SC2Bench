"""A defender gets one zone target, including on the first frame after warp-in."""
import asyncio

import pytest

from tests.unit.test_home_emergency_defense import run, scene
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.units import Units
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.managers.core.roles import UnitTask as R


def two_zones(kind, second_enemy, count=1):
    act, _, units, _, main, calls = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=count)
    ai = act.ai
    ai.race = {U.MARINE: Race.Terran, U.HYDRALISK: Race.Zerg}.get(kind, Race.Protoss)
    act.knowledge.my_race = act.roles.knowledge.my_race = ai.race
    act.worker_type = act.unit_values.get_worker_type(ai.race)
    ai.bench_group0_tags.clear()
    act.roles.set_tasks(R.Idle, ai.units)
    natural = act.zone_manager.own_natural
    foe = scene(enemy_kind=second_enemy)[3]
    foe._proto.tag, foe._proto.pos.x = 101, natural.center_location.x
    foe.cache.clear()
    ai.all_enemy_units.append(foe)
    natural.known_enemy_units = natural.assaulting_enemies = Units([foe], ai)
    # Keep the real readiness filter and record dispatches without starting SC2.
    combat = GroupCombatManager()
    combat._tags = act.combat.tags
    act.combat.add_unit = combat.add_unit
    return act, units, main, natural, calls


@pytest.mark.parametrize("kind", [U.STALKER, U.ZEALOT])
def test_warp_in_during_overlapping_raids_only_joins_one_zone_when_ready(kind):
    act, (unit,), main, _, calls = two_zones(kind, U.MARAUDER)
    raid = main.known_enemy_units
    main.known_enemy_units = main.assaulting_enemies = Units([], act.ai)
    unit._proto.build_progress = .5
    unit.cache.clear()
    for tick in range(9):
        if tick == 2:
            main.known_enemy_units = main.assaulting_enemies = raid
        if tick == 5:
            unit._proto.build_progress = 1
            unit.cache.clear()
        calls.clear()
        run(act)
        if not unit.is_ready:
            assert act.defender_tags == {0: [], 1: []}
        else:
            assert [target for tags, target, _ in calls if unit.tag in tags] == [raid[0].position]
            assert act.defender_tags == {0: [unit.tag], 1: []}
        asyncio.run(act.roles.update())


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_worker_scout_cannot_take_another_zones_defender(kind):
    act, (unit,), main, natural, calls = two_zones(kind, U.PROBE)
    for _ in range(2):
        calls.clear()
        run(act)
        assert [target for tags, target, _ in calls if unit.tag in tags] == [main.known_enemy_units[0].position]
        assert act.defender_tags == {0: [unit.tag], 1: []}
        asyncio.run(act.roles.update())
    # Once the raid clears, the local scout hunter can be recruited and retained.
    main.known_enemy_units = main.assaulting_enemies = Units([], act.ai)
    for _ in range(2):
        calls.clear()
        run(act)
        assert act.defender_tags == {0: [], 1: [unit.tag]}
        assert [target for tags, target, _ in calls if unit.tag in tags] == [natural.known_enemy_units[0].position]
        asyncio.run(act.roles.update())


def test_stale_tags_do_not_reclaim_a_reassigned_unit_or_drop_active_defenders():
    act, (guard, scout), main, _, calls = two_zones(U.STALKER, U.MARAUDER, count=2)
    act.roles.set_task(R.Defending, guard)
    act.roles.set_task(R.Scouting, scout)
    act.defender_tags = {0: [guard.tag, guard.tag, scout.tag, 999], 1: [guard.tag]}
    run(act)
    assert act.defender_tags == {0: [guard.tag], 1: []}
    assert act.roles.unit_role(guard) == R.Defending
    assert act.roles.unit_role(scout) == R.Scouting
    assert [(tags, target) for tags, target, _ in calls if tags] == [((guard.tag,), main.known_enemy_units[0].position)]


@pytest.mark.parametrize("enemy", [U.PROBE, U.MARAUDER])
def test_unfinished_unit_does_not_take_a_ready_defender_slot(enemy):
    act, (warping, ready), main, _, _ = two_zones(U.STALKER, enemy, count=2)
    main.known_enemy_units = main.assaulting_enemies = Units([], act.ai)
    warping._proto.build_progress = .5
    warping._proto.pos.x = 140
    warping.cache.clear()
    run(act)
    assert act.roles.unit_role(warping) == R.Idle
    assert act.defender_tags == {0: [], 1: [ready.tag]}
