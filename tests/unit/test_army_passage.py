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


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.STALKER, U.ROACH])
def test_stalled_defenders_with_dropped_orders_can_pass_a_held_row(kind):
    r, mover, guard = scene(kind, style="defend")
    mover.orders.clear()
    goal = Point2((24, 10))
    r.return_point = goal
    r.boundary = lambda p: p.x > 20
    for now in [0, 1, 2, 3]:
        assert r.guard_action(mover, Action(goal, False)).target == goal
        released = tick(r, now)
    assert released == {guard.tag}
    r.ai.all_enemy_units = [UnitStub(99, position=(10, 9))]
    assert not tick(r, 3.5)


def test_stale_lane_cannot_pack_a_tank_when_the_mover_has_gone():
    r, mover, tank = scene(U.SIEGETANK, style="defend")
    tank.type_id, tank.orders = U.SIEGETANKSIEGED, []
    passage = r.ai.bench_passage
    passage._lanes[tank.tag] = tank.position, 6
    passage._open_now.add(tank.tag)
    r.ai.units.remove(mover)
    tick(r, .5)
    assert isinstance(r.guard_action(tank, NoAction()), NoAction)


@pytest.mark.parametrize("sealed", [True, False])
def test_only_a_single_quiet_tank_that_reopens_the_lane_can_pack(sealed):
    import numpy as np

    r, mover, guard = scene(U.SIEGETANK, style="defend")
    mover.orders.clear()
    guard.type_id, guard.radius, guard.orders = U.SIEGETANKSIEGED, .875, []
    grid = np.zeros((30, 30), dtype=np.uint8)
    grid[9:11, 1:29] = 1
    if sealed:
        grid[9:11, 9:11] = 0
    before = grid.copy()
    r.ai.game_info = NS(pathing_grid=NS(data_numpy=grid))
    for now in (0, 3):
        r.ai.bench_passage.approach(mover, Point2((24, 10)))
        tick(r, now)
    assert np.array_equal(grid, before)
    command = r.guard_action(guard, NoAction())
    assert command.ability == (A.UNSIEGE_UNSIEGE if sealed else None)
    r.ai.all_enemy_units = [UnitStub(99, position=(12, 10))]
    shot = Action(r.ai.all_enemy_units[0], True)
    assert r.guard_action(guard, shot) is shot
    r.ai.all_enemy_units = []
    tick(r, 10)
    assert isinstance(r.guard_action(guard, NoAction()), NoAction)


def outbound_lane(count):
    import numpy as np

    r, mover, _ = scene(U.SIEGETANK)
    guards = r.ai.units[1:3]
    r.ai.units = [mover, *guards]
    grid = np.zeros((30, 30), dtype=np.uint8)
    grid[9:11, 1:29] = 1
    grid[9:11, 9:9 + 2 * count] = 0
    r.ai.game_info = NS(pathing_grid=NS(data_numpy=grid))
    for index, guard in enumerate(guards):
        guard.type_id, guard.radius, guard.orders = U.SIEGETANKSIEGED, .875, []
        guard.position = Point2((10 + 2 * index, 10))
    return r, mover, guards


@pytest.mark.parametrize("count", [0, 1, 2])
def test_outbound_tank_only_packs_the_minimum_blocking_row(count):
    r, mover, guards = outbound_lane(count)
    tick(r, 1)
    assert not r.ai.bench_passage._lanes
    tick(r, 3)
    assert [g for g in guards if r.guard_action(g, NoAction()).ability == A.UNSIEGE_UNSIEGE] == guards[:count]
    r.ai._macro_tasks.clear()
    tick(r, 10)
    assert not r.ai.bench_passage._lanes


@pytest.mark.parametrize("case", ["enemy", "withdraw", "emergency", "firing", "moving", "clear", "unit_target"])
def test_outbound_tank_never_breaks_active_defense_or_retasks_other_orders(case):
    r, mover, guards = outbound_lane(2)
    task = r.ai._macro_tasks[0]
    if case == "enemy":
        r.ai.all_enemy_units = [UnitStub(99, position=(12, 10))]
    elif case == "withdraw":
        task["withdrawing"] = True
    elif case == "emergency":
        r.ai.bench_emergency_defense_tags = {guards[0].tag}
    elif case == "firing":
        guards[0].weapon_cooldown = 3
    elif case == "moving":
        mover.position = Point2((5, 10))
    elif case == "clear":
        task["style"] = task["_act"].style = "clear"
    elif case == "unit_target":
        mover.orders[0].target = 99
    tick(r, 3)
    assert not r.ai.bench_passage._lanes


@pytest.mark.parametrize("same_goal", [True, False])
def test_outbound_stall_needs_the_same_live_order_after_a_drop(same_goal):
    r, mover, _ = outbound_lane(1)
    order = mover.orders.pop()
    tick(r, 2.6)
    assert not r.ai.bench_passage._lanes
    order.target = Point2((19, 10))
    if not same_goal:
        r.ai._macro_tasks[0]["_act"].zone_id = "zone_5"
    mover.orders.append(order)
    tick(r, 3)
    assert bool(r.ai.bench_passage._lanes) == same_goal


@pytest.mark.parametrize("kind", [U.MARINE, U.MARAUDER, U.SIEGETANK])
@pytest.mark.parametrize("ability", [A.MOVE_MOVE, A.ATTACK_ATTACK])
def test_home_rally_opens_only_a_stalled_idle_row(kind, ability):
    r, mover, guard = scene(kind)
    r.ai._macro_tasks = []
    r.ai.bench_group0_home_point = Point2((16, 10))
    mover.orders = [NS(ability=NS(id=ability), target=r.ai.bench_group0_home_point)]
    r.ai.bench_combat_tags = {5}
    r.ai.units[-1].position = Point2((11, 10))
    deployed = r.ai.units[3]
    deployed.type_id = U.SIEGETANKSIEGED
    deployed.position = Point2((12, 10))
    assert not tick(r, 1)
    assert tick(r, 4) == {guard.tag}
    assert r.guard_action(guard, NoAction()).ability == A.STOP_STOP
    mover.orders.clear()
    assert not tick(r, 5)


@pytest.mark.parametrize("kind", [U.ROACH, U.STALKER, U.SCV])
def test_terran_rally_does_not_change_other_movement(kind):
    r, mover, _ = scene(kind)
    r.ai._macro_tasks = []
    r.ai.bench_group0_home_point = Point2((16, 10))
    mover.orders[0].target = r.ai.bench_group0_home_point
    assert not tick(r, 1)
    assert not tick(r, 5)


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


def test_stalled_rescue_tank_can_cross_idle_screen_until_contact():
    r, tank, guard = scene(U.MARINE)
    tank.type_id = U.SIEGETANK
    r.ai._macro_tasks.clear()
    r.ai.bench_emergency_defense_tags = {tank.tag}
    assert not tick(r, 2)
    assert tick(r, 2.7) == {guard.tag}
    assert r.guard_action(guard, NoAction()).ability == A.STOP_STOP
    enemy = UnitStub(99, position=(12, 10))
    r.ai.all_enemy_units = [enemy]
    assert not tick(r, 3)
    shot = Action(enemy, True)
    assert r.guard_action(guard, shot) is shot


@pytest.mark.parametrize("kind", [U.SIEGETANKSIEGED, U.MARINE, U.STALKER, U.ROACH])
def test_other_rescue_units_do_not_release_home_screen(kind):
    r, mover, _ = scene(kind)
    r.ai.bench_emergency_defense_tags = {mover.tag}
    assert not tick(r, 3)


def test_borrowed_tank_formation_move_is_not_a_reinforcement_march():
    r, tank, _ = scene(U.SIEGETANK)
    r.ai._macro_tasks[0]["_act"]._joining_tags = {tank.tag}
    r.ai.bench_emergency_defense_tags = {tank.tag}
    tank.orders[0].ability.id = A.MOVE_MOVE
    assert not tick(r, 3)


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
