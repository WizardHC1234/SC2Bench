"""Station guards yield only to stalled allied marches, never to combat."""
from types import SimpleNamespace as NS

import pytest
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.combat import Action, NoAction

from sc2bench_env.backends.sharpy.combat_actions import NativeChannelNoAction, SafetyRetreatAction
from sc2bench_env.backends.sharpy.passage import ArmyPassage
from tests.unit.test_combat_execution import UnitStub
from tests.unit.test_station_combat_priority import rules


def scene(kind=U.ROACH, style="attack"):
    r = rules()
    def member(tag, pos, ability, target=None):
        return UnitStub(tag, kind, position=pos, movement_speed=3, is_burrowed=False,
                        weapon_cooldown=0, radius=.625, orders=[NS(ability=NS(id=ability), target=target)])

    mover = member(1, (8, 10), A.ATTACK, Point2((24, 10)))
    guard = member(2, (10, 10), A.HOLDPOSITION_HOLD)
    r.ai.units = [mover, guard, member(3, (6, 10), A.HOLDPOSITION),
                  member(4, (10, 14), A.HOLDPOSITION), member(5, (16, 10), A.HOLDPOSITION)]
    r.ai._macro_tasks = [dict(action="combat", style=style, _act=NS(style=style, phase="fight", _tags=[1]))]
    r.ai.bench_passage = ArmyPassage()
    tick(r, 0)
    return r, mover, guard


def tick(r, now):
    r.ai.time = now
    r.ai.bench_passage.update(r.ai)
    return r.ai.bench_passage.yielding


def builder_scene(worker=U.SCV, ability=A.TERRANBUILD_COMMANDCENTER):
    r, mover, guard = scene()
    r.ai._macro_tasks = []
    mover.type_id = worker
    mover.is_constructing_scv = worker == U.SCV
    mover.orders = [NS(ability=NS(id=ability), target=NS(x=21, y=10))]
    r.ai.workers = [mover]
    return r, mover, guard


@pytest.mark.parametrize("worker,ability", [
    (U.SCV, A.TERRANBUILD_COMMANDCENTER), (U.SCV, A.TERRANBUILD_SUPPLYDEPOT),
    (U.PROBE, A.PROTOSSBUILD_NEXUS), (U.DRONE, A.ZERGBUILD_HATCHERY),
])
def test_travelling_builder_can_cross_held_rows_then_guards_resume(worker, ability):
    r, mover, guard = builder_scene(worker, ability)
    assert not tick(r, 0)
    assert not tick(r, .5)
    # The guards behind, beside and beyond the short passage stay on hold.
    assert tick(r, 1) == {guard.tag}
    assert r.guard_action(guard, NoAction()).ability == A.STOP_STOP
    guard.orders.clear()
    mover.position = Point2((10, 10))
    assert guard.tag in tick(r, 1.5)
    assert isinstance(r.guard_action(guard, NoAction()), NoAction)
    mover.orders.clear()
    assert guard.tag not in tick(r, 2)
    assert r.guard_action(guard, NoAction()).ability == A.HOLDPOSITION_HOLD


@pytest.mark.parametrize("worker,ability", [
    (U.SCV, A.TERRANBUILD_COMMANDCENTER), (U.PROBE, A.PROTOSSBUILD_NEXUS),
    (U.DRONE, A.ZERGBUILD_HATCHERY),
])
def test_unobstructed_builder_does_not_release_guards(worker, ability):
    r, mover, guard = builder_scene(worker, ability)
    for i in range(9):
        mover.position = Point2((8 + i, 10))
        assert not tick(r, i * .5)
        assert guard.tag not in r.ai.bench_passage.released


def test_builder_retarget_and_normal_progress_end_passage():
    r, mover, guard = builder_scene()
    tick(r, 0)
    assert guard.tag in tick(r, 1)
    mover.orders[0].target.x = 26
    assert not tick(r, 1.5)
    assert guard.tag in tick(r, 2.5)
    next_row = r.ai.units[-1]
    for i in range(1, 4):
        mover.position = Point2((8 + 2 * i, 10))
        yielding = tick(r, 2.5 + i)
        assert (next_row.tag in yielding) == (i < 3)
        if i > 1:
            assert guard.tag not in yielding


@pytest.mark.parametrize("case", ["gather", "near_site", "started", "unit_target", "deployed", "emergency", "moving"])
def test_builder_release_is_limited_to_resting_guards_and_active_point_orders(case):
    r, mover, guard = builder_scene()
    tick(r, 0)
    if case == "gather":
        mover.orders[0].ability.id = A.HARVEST_GATHER
    elif case == "near_site":
        mover.orders[0].target.x = 10
    elif case == "started":
        mover.orders[0].target.x = 11.5
        r.ai.structures = [UnitStub(55, U.COMMANDCENTER, position=(11.5, 10), is_ready=False)]
    elif case == "unit_target":
        mover.orders[0].target = 1234
    elif case == "deployed":
        guard.type_id = U.SIEGETANKSIEGED
    elif case == "emergency":
        r.ai.bench_emergency_defense_tags = {guard.tag}
    elif case == "moving":
        guard.orders[0].ability.id = A.MOVE
    assert guard.tag not in tick(r, 1)


def test_builder_cannot_override_a_defenders_shot():
    r, _, guard = builder_scene()
    enemy = UnitStub(50, U.ZERGLING, position=(11, 10))
    r.ai.all_enemy_units = [enemy]
    tick(r, 0)
    assert guard.tag in tick(r, 1)
    shot = Action(enemy, True)
    assert r.guard_action(guard, shot) is shot


@pytest.mark.parametrize("worker,ability", [
    (U.SCV, A.TERRANBUILD_REFINERY), (U.PROBE, A.PROTOSSBUILD_ASSIMILATOR),
    (U.DRONE, A.ZERGBUILD_EXTRACTOR),
])
def test_gas_construction_tracks_geyser_tag_until_construction_starts(worker, ability):
    r, mover, guard = builder_scene(worker, ability)
    mover.orders[0].target = 777
    r.ai.vespene_geyser = [UnitStub(777, position=(20, 10))]
    assert not tick(r, 0)
    assert guard.tag in tick(r, 1)
    assert r.guard_action(guard, NoAction()).ability == A.STOP_STOP
    r.ai.structures = [UnitStub(55, position=(20, 10), is_ready=False)]
    assert guard.tag not in tick(r, 1.5)
    r.ai.structures.clear()
    r.ai.vespene_geyser.clear()
    assert guard.tag not in tick(r, 2)


@pytest.mark.parametrize("kind", [U.ROACH, U.MARAUDER, U.STALKER])
@pytest.mark.parametrize("style", ["attack", "clear"])
def test_only_blocking_hold_releases_then_recovers_even_if_micro_is_idle(kind, style):
    r, mover, guard = scene(kind, style)
    assert not tick(r, 2)
    assert tick(r, 2.7) == {guard.tag}
    assert r.guard_action(guard, Action(r.return_point, False)).ability == A.STOP_STOP
    guard.orders.clear()
    tick(r, 3)
    assert isinstance(r.guard_action(guard, Action(r.return_point, False)), NoAction)
    mover.position = Point2((16, 10))
    assert not tick(r, 6)
    assert r.guard_action(guard, NoAction()).ability == A.HOLDPOSITION_HOLD
    assert isinstance(r.guard_action(r.ai.units[2], NoAction()), NoAction)


@pytest.mark.parametrize("condition", ["moving", "air", "targeted", "waiting", "withdrawing", "emergency",
                                       "enemy", "transport", "lost", "near_goal", "disabled"])
def test_skip_non_marches_and_unblocked_motion(condition):
    r, mover, guard = scene()
    task = r.ai._macro_tasks[0]
    if condition == "moving":
        mover.position = Point2((11, 10))
        guard.position = Point2((12, 10))
    elif condition == "air":
        mover.is_flying = True
    elif condition == "targeted":
        mover.orders[0].target = 12345
    elif condition == "waiting":
        mover.orders[0].ability.id = A.MOVE_MOVE
    elif condition == "withdrawing":
        task["withdrawing"] = True
    elif condition == "emergency":
        r.ai.bench_emergency_defense_tags = {guard.tag}
    elif condition == "enemy":
        r.ai.all_enemy_units = [UnitStub(99, position=(12, 10))]
    elif condition == "transport":
        task["_act"].phase = "load"
    elif condition == "lost":
        r.ai.units.remove(mover)
    elif condition == "near_goal":
        mover.orders[0].target = Point2((11, 10))
    elif condition == "disabled":
        task["_disabled"] = True
    assert not tick(r, 3)


@pytest.mark.parametrize("kind", [U.SIEGETANKSIEGED, U.LURKERMPBURROWED, U.WIDOWMINEBURROWED])
def test_do_not_unpack_deployed_guards(kind):
    r, _, guard = scene()
    guard.type_id = kind
    assert not tick(r, 3)


def test_defense_takes_priority_during_passage_and_on_new_contact():
    r, _, guard = scene()
    assert tick(r, 3) == {guard.tag}
    for command in (NativeChannelNoAction(), SafetyRetreatAction(Point2((8, 10))),
                    Action(None, False, A.BURROWDOWN)):
        assert r.guard_action(guard, command) is command
    r.ai.unit_tags_received_action = {guard.tag}
    assert isinstance(r.guard_action(guard, Action(r.return_point, False)), NoAction)
    r.ai.unit_tags_received_action.clear()
    enemy = UnitStub(99, position=(12, 10))
    r.ai.all_enemy_units = [enemy]
    shot = Action(enemy, True)
    assert r.guard_action(guard, shot) is shot
    assert not tick(r, 3.2)


def test_cancelling_march_closes_passage_immediately():
    r, _, guard = scene()
    assert tick(r, 3) == {guard.tag}
    r.ai._macro_tasks.clear()
    assert not tick(r, 3.1)


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_stalled_regroup_move_can_cross_held_rows_until_contact(kind):
    r, mover, guard = scene(kind)
    mover.orders[0].ability.id = A.MOVE_MOVE
    r.ai._macro_tasks[0]["_act"]._joining_tags = {mover.tag}
    assert not tick(r, 0)
    assert tick(r, 3) == {guard.tag, r.ai.units[2].tag}
    enemy = UnitStub(99, position=(12, 10))
    r.ai.all_enemy_units = [enemy]
    shot = Action(enemy, True)
    assert r.guard_action(guard, shot) is shot
    assert not tick(r, 3.2)
