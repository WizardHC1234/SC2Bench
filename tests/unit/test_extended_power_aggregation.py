"""Army classification must not depend on batching or unit iteration order."""
from collections import Counter
from itertools import permutations
from types import SimpleNamespace

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import raw_pb2
from sharpy.combat import Action, MoveType
from sharpy.combat.generic_micro import CombatModel, GenericMicro
from sharpy.general.extended_power import ExtendedPower, siege
from sharpy.managers.core.unit_value import UnitValue


def native_unit(kind, tag, *, health_fraction=1):
    maximum = {U.SIEGETANKSIEGED: 175, U.MARINE: 45, U.BATTLECRUISER: 550}[kind]
    proto = raw_pb2.Unit(tag=tag, unit_type=kind.value, health=maximum * health_fraction,
                        health_max=maximum, shield=0, shield_max=0,
                        is_flying=kind == U.BATTLECRUISER)
    bot = SimpleNamespace(state=SimpleNamespace(game_loop=0),
                          _game_data=SimpleNamespace(unit_types={}))
    return Unit(proto, bot)


def snapshot(power):
    return {name: getattr(power, name) for name in (
        "power", "air_presence", "ground_presence", "air_power", "ground_power",
        "melee_power", "surround_power", "siege_power", "stealth_power", "detectors")}


def aggregate(values, kinds, mode):
    result = ExtendedPower(values)
    if mode == "units":
        result.add_units([native_unit(kind, index + 1) for index, kind in enumerate(kinds)])
    elif mode == "counts":
        for kind, count in Counter(kinds).items():
            result.add_unit(kind, count)
    else:
        for kind in kinds:
            individual = ExtendedPower(values)
            individual.add_unit(kind)
            result.add_power(individual)
    return result


@pytest.mark.parametrize("count", [1, 2, 4, 8])
def test_deployed_tank_army_remains_entirely_siege_when_units_are_added_individually(count):
    values = UnitValue()
    power = aggregate(values, [U.SIEGETANKSIEGED] * count, "units")
    assert power.siege_power == pytest.approx(count * values.power_by_type(U.SIEGETANKSIEGED))
    assert power.siege_percentage == pytest.approx(1)


@pytest.mark.parametrize("kinds", [
    [U.SIEGETANKSIEGED] * 4 + [U.MARINE] * 2,
    [U.SIEGETANKSIEGED] * 2 + [U.BATTLECRUISER] + [U.MARINE] * 2,
])
def test_direct_units_counted_types_and_independent_groups_describe_the_same_army(kinds):
    values = UnitValue()
    direct, counted, merged = [aggregate(values, kinds, mode) for mode in ("units", "counts", "merged")]
    expected_siege = sum(values.power_by_type(kind) for kind in kinds if kind in siege)
    assert direct.siege_power == pytest.approx(expected_siege)
    assert snapshot(direct) == snapshot(counted) == snapshot(merged)


def test_mixed_terran_power_does_not_depend_on_which_siege_unit_is_visited_last():
    values = UnitValue()
    kinds = [U.SIEGETANKSIEGED, U.BATTLECRUISER, U.MARINE]
    expected_siege = sum(values.power_by_type(kind) for kind in kinds if kind in siege)
    results = [aggregate(values, order, "units") for order in permutations(kinds)]
    assert all(power.siege_power == pytest.approx(expected_siege) for power in results)
    assert all(snapshot(power) == snapshot(results[0]) for power in results)


def test_adding_zero_tanks_does_not_erase_existing_siege_power():
    values = UnitValue()
    power = aggregate(values, [U.SIEGETANKSIEGED] * 4, "units")
    before = snapshot(power)
    power.add_unit(U.SIEGETANKSIEGED, 0)
    assert snapshot(power) == before


def test_damaged_native_units_keep_their_own_health_weight_when_merged():
    values = UnitValue()
    units = [native_unit(U.SIEGETANKSIEGED, 1),
             native_unit(U.SIEGETANKSIEGED, 2, health_fraction=.5),
             native_unit(U.MARINE, 3)]
    direct, merged = ExtendedPower(values), ExtendedPower(values)
    direct.add_units(units)
    for unit in units:
        one = ExtendedPower(values)
        one.add_unit(unit)
        merged.add_power(one)
    expected_siege = sum(values.power(unit) for unit in units if unit.type_id in siege)
    assert direct.siege_power == pytest.approx(expected_siege)
    assert snapshot(direct) == snapshot(merged)


@pytest.mark.parametrize("tank_count, marine_count, expected_model", [
    (4, 2, CombatModel.StalkerToSiege),
    (2, 6, CombatModel.StalkerToStalker),  # Exactly half is not a siege majority.
    (4, 24, CombatModel.StalkerToStalker),
])
def test_generic_micro_classifies_the_complete_marine_tank_composition(
        tank_count, marine_count, expected_model):
    values = UnitValue()
    enemy = aggregate(values, [U.SIEGETANKSIEGED] * tank_count + [U.MARINE] * marine_count, "units")
    micro = GenericMicro()
    micro.engaged_power = enemy
    micro.knowledge = SimpleNamespace(enemy_race=Race.Terran)
    micro.move_type = MoveType.Assault
    own = Units([native_unit(U.MARINE, 100)], SimpleNamespace())
    command = Action(Point2((20, 20)), True)

    assert micro.group_solve_combat(own, command) is command
    assert micro.model == expected_model
