"""Force-field deduplication compares existing fields with the requested point."""
from types import SimpleNamespace as NS

import pytest

from sc2.ids.ability_id import AbilityId as A
from sc2.position import Point2
from sharpy.combat.protoss.micro_sentries import MicroSentries


@pytest.mark.parametrize("distance", [3, 20])
def test_distant_existing_field_does_not_disable_every_other_force_field(distance):
    micro = MicroSentries()
    micro.cache = NS(force_fields=[NS(positions={Point2((distance, 0))})])
    point = Point2((0, 0))
    action = micro.should_force_field(point)
    assert action is not None
    assert action.ability == A.FORCEFIELD_FORCEFIELD and action.position == point
    assert micro.upcoming_fields == [point]


@pytest.mark.parametrize("distance", [0, 1])
def test_near_existing_field_still_prevents_duplicate_field(distance):
    micro = MicroSentries()
    micro.cache = NS(force_fields=[NS(positions={Point2((distance, 0))})])
    assert micro.should_force_field(Point2((0, 0))) is None
    assert micro.upcoming_fields == []


def test_same_frame_requested_field_still_prevents_duplicate_field():
    micro = MicroSentries()
    micro.cache = NS(force_fields=[])
    point = Point2((0, 0))
    assert micro.should_force_field(point).position == point
    assert micro.should_force_field(point.offset((1, 0))) is None
