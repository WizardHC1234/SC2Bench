"""Automatic warp-ins can use a different powered field under fire."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2

from sc2bench_env.backends.sharpy.races.protoss_warp import clear_warp_placement


ABILITY = AbilityId.WARPGATETRAIN_ZEALOT
HOME = Point2((44.5, 129.5))
BACK = Point2((23, 130))


def scene(**changes):
    # Acropolis Power: both fields were powered during the enemy push.
    attacker = NS(type_id=U.STALKER, position=HOME.offset((3, 0)), radius=.625,
                  can_attack=True, ground_range=6, is_visible=True, is_flying=False,
                  is_memory=False, is_snapshot=False, is_hallucination=False)
    vars(attacker).update(changes)
    pylons = [NS(position=Point2(pos)) for pos in [(46, 128), (26, 130)]]
    return NS(units=[], enemy_units=[attacker], start_location=HOME,
              structures=lambda _: NS(ready=pylons),
              _game_data=NS(abilities={ABILITY.value: object()}),
              find_placement=AsyncMock(return_value=HOME),
              can_place=AsyncMock(side_effect=lambda _, ps: [p in (HOME, BACK) for p in ps]))


def test_exposed_warp_prefers_native_valid_alternative():
    ai = scene()
    assert asyncio.run(clear_warp_placement(ai, ABILITY, HOME)) == BACK
    ai.can_place.assert_awaited_once()


@pytest.mark.parametrize("gap,expected", [(.326, BACK), (1.0, HOME)])
def test_warp_checks_the_unit_footprint_at_a_stalkers_range_edge(gap, expected):
    # Acropolis Power: the center was outside range, but the Zealot was not.
    ai = scene(position=HOME.offset((6 + .625 + gap, 0)))
    assert asyncio.run(clear_warp_placement(ai, ABILITY, HOME)) == expected


@pytest.mark.parametrize("blocked", ["unsafe", "reserved", "illegal"])
def test_warp_keeps_original_legal_point_without_safe_alternative(blocked):
    ai = scene()
    if blocked == "unsafe":
        ai.enemy_units[0].ground_range = 30
    elif blocked == "reserved":
        ai._bench_warp_positions = (0, [BACK])
    else:
        ai.can_place.side_effect = lambda _, ps: [False] * len(ps)
    assert asyncio.run(clear_warp_placement(ai, ABILITY, HOME)) == HOME


@pytest.mark.parametrize("changes", [
    dict(is_visible=False, is_memory=True), dict(is_hallucination=True),
    dict(type_id=U.PHOENIX, is_flying=True, ground_range=0),
    dict(type_id=U.PHOTONCANNON, is_powered=False), dict(position=BACK),
])
def test_safe_warp_needs_no_additional_placement_query(changes):
    ai = scene(**changes)
    assert asyncio.run(clear_warp_placement(ai, ABILITY, HOME)) == HOME
    ai.can_place.assert_not_awaited()
