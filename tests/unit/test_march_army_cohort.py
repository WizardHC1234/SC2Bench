"""Shared march pacing keeps a substantial rear army, not isolated stragglers."""
from types import SimpleNamespace as NS

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2

from sc2bench_env.backends.sharpy.combat_styles import march_formation


class MarchUnit:
    def __init__(self, tag, kind, x, supply, speed=3.15):
        self.tag = tag
        self.type_id = kind
        self.position = Point2((x, 0))
        self.movement_speed = speed
        self.is_structure = False
        self._type_data = NS(_proto=NS(food_required=supply))

    def distance_to(self, target):
        return self.position.distance_to(getattr(target, "position", target))


TARGET = Point2((100, 0))


def tank_army(*, tank_speed=3.15):
    tanks = [MarchUnit(i, U.SIEGETANK, 0, 3, tank_speed) for i in range(17)]
    front = [MarchUnit(100 + i, U.MARINE, 30, 1) for i in range(47)]
    front += [MarchUnit(200 + i, U.MARAUDER, 30, 2) for i in range(4)]
    front += [MarchUnit(300 + i, U.MEDIVAC, 40, 2, 3.5) for i in range(6)]
    return tanks, front


@pytest.mark.parametrize("tank_speed", [3.15, 2.0])
def test_front_waits_for_seventeen_tanks_thirty_tiles_behind(tank_speed):
    # Equal speeds exercises the count-median cutoff; slower Tanks also
    # exercise slow-cohort selection. Tanks are 23% of bodies, 43% of supply.
    tanks, front = tank_army(tank_speed=tank_speed)
    ahead, hold, rear = march_formation(tanks + front, TARGET)

    assert {unit.tag for unit in ahead} == {unit.tag for unit in front}
    assert {unit.tag for unit in rear} == {unit.tag for unit in tanks}
    assert hold == Point2((4, 0))


def test_a_straggler_behind_the_substantial_tank_body_does_not_pin_it():
    tanks, front = tank_army()
    stray = MarchUnit(400, U.SIEGETANK, -50, 3)
    ahead, hold, rear = march_formation(tanks + front + [stray], TARGET)

    assert {unit.tag for unit in ahead} == {unit.tag for unit in front}
    assert {unit.tag for unit in rear} == {unit.tag for unit in tanks}
    assert hold == Point2((4, 0))


@pytest.mark.parametrize("thor_speed", [2.62, 1.8])
def test_one_heavy_straggler_does_not_stop_twenty_marines(thor_speed):
    marines = [MarchUnit(i, U.MARINE, 50, 1) for i in range(20)]
    thor = MarchUnit(100, U.THOR, 5, 6, thor_speed)
    ahead, hold, rear = march_formation(marines + [thor], TARGET)

    assert ahead == []
    assert hold is None
    assert thor not in rear


def test_minor_slow_cohort_does_not_restore_its_isolated_tail():
    marines = [MarchUnit(i, U.MARINE, 50, 1) for i in range(40)]
    nearby = MarchUnit(100, U.SIEGETANK, 45, 3, 2.0)
    stray = MarchUnit(101, U.SIEGETANK, 0, 3, 2.0)
    ahead, hold, rear = march_formation(marines + [nearby, stray], TARGET)

    assert ahead == []
    assert hold is None
    assert rear == [nearby]


def test_cohort_mass_uses_runtime_supply_not_a_tank_type_exception():
    marines = [MarchUnit(i, U.MARINE, 50, 1) for i in range(20)]
    heavy = [MarchUnit(100 + i, U.BATTLECRUISER, 10, 6, 2.0) for i in range(2)]
    ahead, hold, rear = march_formation(marines + heavy, TARGET)

    assert ahead == marines
    assert rear == heavy
    assert hold == Point2((14, 0))


@pytest.mark.parametrize("supply", [None, 0, -1, float("nan"), float("inf"), "unknown"])
def test_missing_or_invalid_supply_keeps_body_count_fallback(supply):
    front = [MarchUnit(i, U.MARINE, 50, supply) for i in range(20)]
    stray = MarchUnit(100, U.SIEGETANK, 0, supply)
    if supply is None:
        for unit in front + [stray]:
            del unit._type_data
    ahead, hold, rear = march_formation(front + [stray], TARGET)

    assert ahead == []
    assert hold is None
    assert stray not in rear


def test_compact_mixed_army_continues_without_a_wait_command():
    units = [MarchUnit(1, U.MARINE, 30, 1),
             MarchUnit(2, U.SIEGETANK, 28, 3),
             MarchUnit(3, U.MEDIVAC, 32, 2, 3.5)]
    ahead, hold, _ = march_formation(units, TARGET)

    assert ahead == []
    assert hold is None
