"""A fresh reinforcement travels to the attack without recalling the front."""
import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units

from sc2bench_env.backends.sharpy.races import get_adapter
from tests.unit.test_backend_transport import controller, frame
from tests.unit.test_clear_search import _native_combat
from tests.unit.test_combat_execution import UnitStub


def reinforced_attack(race="terran", kind=U.MARINE):
    # A third of the force is newly assigned, enough to set the march pace
    # if treated as the existing army's slower rear cohort.
    front = [UnitStub(i, kind, position=(75, 0)) for i in range(1, 7)]
    joining = [UnitStub(i, kind, position=(5, 0)) for i in range(7, 10)]
    act = controller(own=front)
    act.ai.adapter = get_adapter(race)
    name = act._platform_name(kind)
    act.units = {name: len(front)}
    act.ai.units.extend(joining)
    act.ai.bench_combat_tags = {u.tag for u in front}
    act.ai.bench_group0_tags = {u.tag for u in joining}
    act.sync_membership({name: len(front + joining)}, revision=1)
    assert act._joining_tags == {7, 8, 9}
    return act, front, joining


@pytest.mark.parametrize("race, kind", [
    ("protoss", U.STALKER), ("terran", U.MARINE), ("zerg", U.ROACH),
])
def test_first_march_after_contact_keeps_both_groups_attacking(monkeypatch, race, kind):
    act, front, joining = reinforced_attack(race, kind)
    target = act._resolve_target()
    act.ai.enemy_units = Units([UnitStub(100, position=(79, 0))], act.ai)
    assert act._units_to_keep_with_army(act.ai.units, target) == ([], None)
    act.ai.enemy_units.clear()
    _native_combat(act, monkeypatch)
    assert not frame(act)
    assert act.regrouping_counts == {act._platform_name(kind): 3}
    assert all(u.commands == [("attack", target)] for u in front + joining)


def test_joining_units_set_the_pace_only_after_first_meeting():
    act, front, joining = reinforced_attack()
    for x, joined in [(64, False), (65, True), (40, True)]:
        for unit in joining:
            unit.position = Point2((x, 0))
        act._refresh_alive_counts(act.ai.units, set())
        assert bool(act._joining_tags) is not joined
        ahead, hold = act._units_to_keep_with_army(act.ai.units, act._resolve_target())
        assert ahead == (front if joined else [])
        assert hold == (Point2((x + 4, 0)) if joined else None)


@pytest.mark.parametrize("race, kind", [
    ("protoss", U.STALKER), ("terran", U.MARINE), ("zerg", U.ROACH),
])
def test_detached_reinforcement_fights_without_releasing_the_main_column(race, kind):
    act, front, joining = reinforced_attack(race, kind)
    for unit in front[-2:]:
        unit.position = Point2((55, 0))
    target = act._resolve_target()
    ahead, hold = act._units_to_keep_with_army(act.ai.units, target)
    assert ahead == front[:-2] and hold == Point2((59, 0))
    act.ai.enemy_units = Units([UnitStub(100, position=joining[0].position)], act.ai)
    assert act._army_in_contact(joining)
    assert act._units_to_keep_with_army(act.ai.units, target) == (ahead, hold)
    act.ai.enemy_units.append(UnitStub(101, position=front[0].position))
    assert act._units_to_keep_with_army(act.ai.units, target) == ([], None)


def test_borrowed_members_stay_under_defense_control_during_reinforcement():
    act, _, _ = reinforced_attack()
    act.ai.bench_emergency_defense_tags = {1, 7}
    assert not frame(act)
    assert set(act.driven) == {2, 3, 4, 5, 6, 8, 9}
    assert not any(unit.commands for unit in act.ai.units)


@pytest.mark.parametrize("race, kind", [
    ("terran", U.MARINE), ("protoss", U.STALKER), ("zerg", U.ROACH),
])
def test_released_defenders_do_not_pull_the_attack_back_to_base(race, kind):
    act, front, loan = reinforced_attack(race, kind)
    for unit in loan:
        unit.position = front[0].position
    act._refresh_alive_counts(act.ai.units, set())
    assert not act._joining_tags
    act.ai.bench_emergency_defense_tags = {u.tag for u in loan}
    act._refresh_alive_counts(act.ai.units, set())
    assert not act.regrouping_counts
    for unit in loan:
        unit.position = Point2((5, 0))
    act.ai.bench_emergency_defense_tags.clear()
    act._refresh_alive_counts(act.ai.units, set())
    assert act.regrouping_counts == {act._platform_name(kind): 3}
    assert act._units_to_keep_with_army(act.ai.units, act._resolve_target()) == ([], None)
    for unit in loan:
        unit.position = front[0].position
    act._refresh_alive_counts(act.ai.units, set())
    assert not act.regrouping_counts and not act._joining_tags


def test_entire_returning_group_does_not_wait_for_itself():
    act, _, _ = reinforced_attack()
    act.ai.bench_emergency_defense_tags = set(act._tags)
    act._target_clear_since = 1
    assert not frame(act)
    assert act._target_clear_since is None
    act.ai.bench_emergency_defense_tags.clear()
    act._refresh_alive_counts(act.ai.units, set())
    assert not act.regrouping_counts and not act._joining_tags


@pytest.mark.parametrize("race, kind", [
    ("terran", U.MARINE), ("protoss", U.STALKER), ("zerg", U.ROACH),
])
def test_active_reinforcements_take_over_when_only_defenders_remain(race, kind):
    act, front, joining = reinforced_attack(race, kind)
    borrowed = joining[0]
    act.ai.bench_emergency_defense_tags = {u.tag for u in [*front, borrowed]}
    assert not frame(act)
    assert set(act.driven) == {8, 9}
    assert act.alive_counts == {act._platform_name(kind): 9}
    assert act.regrouping_counts == {}
    assert act._joining_tags == {borrowed.tag}

    # Returning from defense, this reinforcement must meet the new front.
    borrowed.position = front[0].position
    act.ai.bench_emergency_defense_tags.remove(borrowed.tag)
    act._refresh_alive_counts(act.ai.units, set())
    assert act.regrouping_counts == {act._platform_name(kind): 1}
    borrowed.position = joining[-1].position
    act._refresh_alive_counts(act.ai.units, set())
    assert not act._joining_tags


def test_passing_borrowed_defenders_is_not_arrival():
    act, front, joining = reinforced_attack()
    act.ai.bench_emergency_defense_tags = {u.tag for u in front[:4]}
    for unit in front[:4]:
        unit.position = joining[0].position
    act._refresh_alive_counts(act.ai.units, set())
    assert act.regrouping_counts == {"marine": 3}
    assert act._joining_tags == {7, 8, 9}


def test_borrowed_carrier_and_passenger_keep_membership_until_released():
    act, front, joining = reinforced_attack()
    carrier = UnitStub(10, U.MEDIVAC, position=front[0].position, flying=True,
                       passengers=joining, cargo_used=len(joining))
    act.ai.units = Units([*front, carrier], act.ai)
    act.ai.bench_group0_tags = {carrier.tag}
    act.sync_membership({"marine": 9, "medivac": 1}, revision=2)
    act.ai.bench_emergency_defense_tags = {carrier.tag}
    act._refresh_alive_counts(*act._collect_mission_units())
    assert act.loaded_counts == {"marine": 3}
    assert act.alive_counts == {"marine": 9, "medivac": 1}
    assert act.regrouping_counts == {}
    assert act._joining_tags == {7, 8, 9, 10}
    act.ai.bench_emergency_defense_tags.clear()
    act._refresh_alive_counts(*act._collect_mission_units())
    assert not act._joining_tags


def test_withdrawal_sends_both_cohorts_home(monkeypatch):
    act, front, joining = reinforced_attack()
    _native_combat(act, monkeypatch)
    act.combat.pather.find_influence_ground_path = lambda start, goal, distance: goal
    act._refresh_alive_counts(act.ai.units, set())
    assert act.regrouping_counts == {"marine": 3}
    act.update_order("attack", "zone_0", True, 1)
    assert act.regrouping_counts == {}
    assert not frame(act)
    assert act.regrouping_counts == {}
    assert all(u.commands == [("move", act.ai.start_location)] for u in front + joining)


def test_embarked_reinforcement_keeps_cargo_ownership_and_transport_command():
    act, front, joining = reinforced_attack()
    carrier = UnitStub(10, U.MEDIVAC, position=(5, 0), flying=True,
                       passengers=joining, cargo_used=len(joining))
    act.ai.units = Units([*front, carrier], act.ai)
    act.ai.bench_group0_tags = {carrier.tag}
    act.sync_membership({"marine": 9, "medivac": 1}, revision=2)
    assert not frame(act)
    assert act.phase == "transit" and act.loaded_counts == {"marine": 3}
    assert act._joining_tags == {7, 8, 9, 10}
    assert len(carrier.commands) == 1 and carrier.commands[0][0] == "move"
    assert set(act.driven) == {unit.tag for unit in front}
