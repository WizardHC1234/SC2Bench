"""Every split army must receive retreat orders, including after local contact.

Uses the real group manager and mission wrapper with UnitStub engine facts and
pass-through unit micro. This is a Python dispatch test, not an SC2-engine run.
"""
from collections import Counter

import pytest

from sharpy.combat import MoveType
from tests.unit.test_clear_search import _native_combat
from tests.unit.test_combat_execution import UnitStub, mission


CASES = [
    pytest.param([1, 2], 1, id="two-contact-first"),
    pytest.param([2, 1], 1, id="two-contact-last"),
    pytest.param([1, 2, 3], 1, id="three-contact-first"),
    pytest.param([3, 1, 2], 1, id="three-contact-middle-reordered"),
    pytest.param([1, 2, 3], 2, id="three-contact-middle"),
    pytest.param([1, 2, 3], 3, id="three-contact-last"),
    pytest.param([1, 2, 3], None, id="three-no-contact"),
]


def retreat_fixture(monkeypatch, order, contacted_tag):
    units = [UnitStub(tag, position=(40 * tag, 0), sight_range=10) for tag in order]
    enemies = [] if contacted_tag is None else [
        UnitStub(100, position=(40 * contacted_tag + 4, 0))]
    act = mission(own=units, enemies=enemies)
    act.phase = "withdrawing"
    rules = _native_combat(act, monkeypatch)
    manager = act.combat
    manager.pather.find_influence_ground_path = lambda start, goal, distance: goal
    calls = []
    for name in ("move_to", "attack_to"):
        dispatch = getattr(manager, name)

        def traced(group, target, move_type, dispatch=dispatch):
            calls.append(([unit.tag for unit in group.units], move_type))
            return dispatch(group, target, move_type)

        monkeypatch.setattr(manager, name, traced)
    return act, rules, calls


def assert_complete_retreat(act, calls, move_type):
    expected = {unit.tag for unit in act.ai.units}
    assert Counter(tag for tags, _ in calls for tag in tags) == Counter(expected)
    assert all(actual_type == move_type for _, actual_type in calls)
    assert all(len(unit.commands) == 1 for unit in act.ai.units)
    assert all(unit.commands[0][1] == act.ai.start_location for unit in act.ai.units)
    if move_type == MoveType.PanicRetreat:
        assert all(unit.commands[0][0] == "move" for unit in act.ai.units)


@pytest.mark.parametrize("order, contacted_tag", CASES)
@pytest.mark.parametrize("move_type", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_retreat_dispatches_every_group_without_losing_move_type(
        monkeypatch, order, contacted_tag, move_type):
    act, rules, calls = retreat_fixture(monkeypatch, order, contacted_tag)
    assert rules.regroup is True
    for unit in act.ai.units:
        act.combat.add_unit(unit)
    act.combat.execute(act.ai.start_location, move_type, rules)
    assert len(act.combat.own_groups) == len(order)
    assert_complete_retreat(act, calls, move_type)


@pytest.mark.parametrize("order, contacted_tag", CASES)
def test_actual_mission_withdrawal_dispatches_every_combat_group(
        monkeypatch, order, contacted_tag):
    act, rules, calls = retreat_fixture(monkeypatch, order, contacted_tag)
    assert rules.regroup is True
    assert act._run_withdraw(act.ai.units) is False
    assert len(act.combat.own_groups) == len(order)
    assert_complete_retreat(act, calls, MoveType.DefensiveRetreat)
