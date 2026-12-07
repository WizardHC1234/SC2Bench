"""A clear search party must not inherit another party's ground expectation."""
import asyncio
from types import SimpleNamespace as NS

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import MoveType
from sharpy.general.extended_power import ExtendedPower
from sc2bench_env.backends.sharpy.micro import MissionMicroRules, MicroMedivacsSupport
from tests.unit.test_clear_search import searching, _native_combat
from tests.unit.test_combat_execution import UnitStub


def scene(monkeypatch, *, ground=True, expected=False, reverse=False):
    marine = UnitStub(1, position=(20, 0), health=45, orders=[], weapon_cooldown=0)
    med = UnitStub(2, U.MEDIVAC, position=(0, 0), flying=True, ground_weapon=False,
                   can_attack=False, health=150, energy=100, orders=[], weapon_cooldown=0)
    members = ([marine] if ground else []) + [med]
    act, registry = searching(members)
    previous = _native_combat(act, monkeypatch)
    rules = MissionMicroRules()
    rules.load_default_methods()
    rules.generic_micro = previous.generic_micro
    rules.ai, rules.unit_values = act.ai, act.unit_values
    rules.mission_units = ()
    rules.support_ground_expected = expected
    act._micro_rules = act.combat.default_rules = rules
    micro = MicroMedivacsSupport()
    micro.ai, micro.unit_values = act.ai, act.unit_values
    micro.client = NS(game_step=10)
    micro.knowledge = NS(unit_cache=NS(enemy_in_range=lambda *args: Units([], act.ai)))
    micro.engaged_power = ExtendedPower(act.unit_values)
    solve = micro.unit_solve_combat
    micro.unit_solve_combat = lambda unit, command: rules.solve_unit_action(micro, unit, command, solve)
    rules.unit_micros = {U.MEDIVAC: micro}
    act.ai.realtime = False
    act._bound, act._tags = True, [unit.tag for unit in members]
    act._resolve_zone = lambda: (registry, None)
    act._collect_mission_units = lambda: (act.ai.units, set())
    act._refresh_alive_counts = lambda *args: None
    if reverse:
        parties = act.clear_search.search_parties
        act.clear_search.search_parties = lambda units: list(reversed(parties(units)))
    return act, rules, med


@pytest.mark.parametrize("expected", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_clear_executes_distant_air_search_after_either_party_order(monkeypatch, expected, reverse):
    act, rules, med = scene(monkeypatch, expected=expected, reverse=reverse)
    calls = []
    drive = act._drive_combat

    async def traced(units, goal, move_type):
        calls.append((tuple(unit.tag for unit in units), goal, rules.support_ground_expected))
        await drive(units, goal, move_type)

    act._drive_combat = traced
    assert asyncio.run(act.execute()) is False
    air = next(party for party in act.clear_search._parties if party.flying)
    assert air.approach is not None and med.distance_to(air.approach) > 10
    assert med.commands[-1][0] == "move" and med.distance_to(med.commands[-1][1]) > 10
    assert {tags: flag for tags, _, flag in calls} == {(1,): True, (2,): False}
    assert rules.support_ground_expected is expected
    assert act._tags == [1, 2] and act.style == "clear"


@pytest.mark.parametrize("expected", [False, True])
def test_pure_air_clear_can_scout_without_discarding_parent_scope(monkeypatch, expected):
    act, rules, med = scene(monkeypatch, ground=False, expected=expected)
    assert asyncio.run(act.execute()) is False
    assert med.commands[-1][0] == "move" and med.distance_to(med.commands[-1][1]) > 10
    assert rules.support_ground_expected is expected


@pytest.mark.parametrize("style", ["attack", "defend"])
def test_ordinary_orphaned_support_still_waits(monkeypatch, style):
    act, rules, med = scene(monkeypatch, ground=False, expected=True)
    act.style = style
    asyncio.run(act._drive_combat(act.ai.units, Point2((40, 0)), MoveType.Assault))
    assert med.commands == [("move", med.position)]
    assert rules.support_ground_expected is True


@pytest.mark.parametrize("expected", [False, True])
@pytest.mark.parametrize("failed_tag", [1, 2])
def test_clear_party_restores_parent_scope_when_native_dispatch_raises(monkeypatch, expected, failed_tag):
    act, rules, _ = scene(monkeypatch, expected=expected)
    execute = act.combat.execute

    def fail(goal, move_type, local_rules):
        tags = set(act.combat._tags)
        execute(goal, move_type, local_rules)
        if failed_tag in tags:
            raise RuntimeError("native dispatch failed")

    act.combat.execute = fail
    with pytest.raises(RuntimeError, match="native dispatch failed"):
        asyncio.run(act.execute())
    assert rules.support_ground_expected is expected
