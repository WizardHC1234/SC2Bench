"""A defender gets one zone target, including on the first frame after warp-in."""
import asyncio

import pytest

from tests.unit.test_home_emergency_defense import run, scene
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.units import Units
from sc2.position import Point2
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.managers.core.roles import UnitTask as R


@pytest.mark.parametrize("kind,race", [
    (U.MARINE, Race.Terran), (U.STALKER, Race.Protoss), (U.MUTALISK, Race.Zerg),
])
def test_remembered_burrowed_raider_releases_the_borrowed_force(kind, race):
    act, _, own, enemy, main, calls = scene(own_kind=kind, enemy_kind=U.ROACH)
    ai = act.ai
    ai.race = act.knowledge.my_race = act.roles.knowledge.my_race = race
    act.worker_type = act.unit_values.get_worker_type(race)
    ai.bench_combat_tags.update(ai.bench_group0_tags)
    ai.bench_group0_tags.clear()
    run(act)
    deployed = set(act.defender_tags[0])
    assert deployed and deployed == ai.bench_emergency_defense_tags

    # Sharpy keeps a burrowed unit's last observation even in a visible zone.
    # Its display type still says visible, but the snapshot is from an older frame.
    asyncio.run(act.roles.update())
    enemy._proto.is_burrowed = True
    enemy.game_loop -= 224
    enemy.cache.clear()
    assert enemy.is_visible and enemy.is_memory
    calls.clear()
    run(act)
    assert main.known_enemy_units.tags == main.assaulting_enemies.tags == {enemy.tag}
    assert not act.defender_tags[0] and not ai.bench_emergency_defense_tags
    assert not any(tags for tags, *_ in calls)
    assert all(act.roles.unit_role(u) == R.Idle for u in own if u.tag in deployed)
    assert deployed <= ai.bench_combat_tags


def test_current_high_ground_snapshot_keeps_an_active_response():
    act, _, _, raider, _, calls = scene(enemy_kind=U.MARAUDER)
    run(act)
    deployed = set(act.defender_tags[0])
    assert deployed
    asyncio.run(act.roles.update())
    # This frame can still report an attacker firing from unseen high ground.
    raider._proto.display_type = 2
    raider.cache.clear()
    assert raider.is_snapshot and not raider.is_memory
    calls.clear()
    run(act)
    assert set(act.defender_tags[0]) == deployed
    assert calls and calls[-1][1] == raider.position


def test_only_current_raiders_contribute_targets_and_defense_power():
    act, _, _, live, main, calls = scene(own_kind=U.MARINE, enemy_kind=U.MARAUDER)
    stale_unit = scene(enemy_kind=U.MARAUDER)[3]
    stale_unit._proto.tag = 101
    stale_unit._proto.pos.x = main.center_location.x
    stale_unit.game_loop -= 10
    stale_unit.cache.clear()
    for group in (main.known_enemy_units, main.assaulting_enemies, act.ai.all_enemy_units):
        group.append(stale_unit)
    reference = scene(own_kind=U.MARINE, enemy_kind=U.MARAUDER)[0]
    run(reference)
    run(act)
    assert act.defender_tags[0] and act.defender_tags[0] == reference.defender_tags[0]
    assert calls and all(target == live.position for tags, target, _ in calls if tags)


def two_zones(kind, second_enemy, count=1):
    act, _, units, _, main, calls = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=count)
    ai = act.ai
    ai.race = {U.MARINE: Race.Terran, U.HYDRALISK: Race.Zerg}.get(kind, Race.Protoss)
    act.knowledge.my_race = act.roles.knowledge.my_race = ai.race
    act.worker_type = act.unit_values.get_worker_type(ai.race)
    ai.bench_group0_tags.clear()
    act.roles.set_tasks(R.Idle, ai.units)
    natural = act.zone_manager.own_natural
    # Place both defense perimeters over the ready unit for this overlap test.
    natural.center_location = Point2((130, 100))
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
