"""Explicit Queen injects use the same target and avoid exposed approaches."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import numpy as np
import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2, Rect
from sc2.units import Units
from sc2pathlib import Sc2Map
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.backends.sharpy.acts import ActInject


def scene():
    # Positions at loop 10690 of z_Ka_veryhard_timing_2_ds. This fixture
    # supplies an open grid, not a reconstruction of the historical terrain.
    def queen(tag, position):
        q = MagicMock(tag=tag, type_id=U.QUEEN, position=Point2(position),
                      is_ready=True, is_hallucination=False, is_flying=False,
                      sight_range=9, ground_range=5, radius=.875, energy=56, orders=[])
        q.distance_to.side_effect = lambda other: q.position.distance_to(other.position)
        q.has_buff.return_value = False
        return q

    near = queen(4359979009, (103.4895, 59.6921))
    other = queen(4372037635, (118.6484, 23.3904))
    hall = NS(tag=4366008323, position=Point2((122.5, 50.5)), radius=2.75, is_ready=True, buffs=[])
    # Banelings have no standard weapon row. Sharpy models their contact range.
    enemy = NS(type_id=U.BANELING, position=Point2((111.6677, 57.5178)), radius=.375,
               is_ready=True, is_visible=True, is_memory=False, is_snapshot=False,
               is_hallucination=False, is_flying=False, can_attack=False, health=30, has_buff=lambda _: False)
    act = ActInject()
    ai = act.ai = NS(time=477.23, all_enemy_units=[enemy], all_own_units=[near, other, hall],
                     _game_data=NS(abilities={A.EFFECT_INJECTLARVA.value: NS(_proto=NS(cast_range=1))}),
                     bench_combat_tags=set(), unit_tags_received_action=set())
    ai.units, ai.townhalls = Units([near, other], ai), Units([hall], ai)
    act.unit_values = UnitValue()
    grid = np.ones((160, 160), dtype=np.uint8)
    act.pather = NS(map=Sc2Map(grid, grid, grid * 191, Rect((4, 4, 152, 152))))
    return act, near, other, hall, enemy


def test_inject_uses_unengaged_queen_for_same_hall_and_waits_for_confirmation():
    act, near, other, hall, _ = scene()
    assert not asyncio.run(act.execute())
    near.assert_not_called()
    other.assert_called_once_with(A.EFFECT_INJECTLARVA, hall)
    assert act._pending_cast["caster"] == other.tag
    act.ai.time += 1
    hall.buffs.append(BuffId.QUEENSPAWNLARVATIMER)
    assert asyncio.run(act.execute()) and act._done
    other.assert_called_once()


@pytest.mark.parametrize("case", [
    "no_contact", "memory", "air_only", "in_range", "no_path", "both_exposed",
    "assigned", "acting", "low_energy", "busy", "worker_scout", "unreachable_alternative",
])
def test_inject_keeps_nearest_without_a_clear_alternative(case):
    act, near, other, hall, enemy = scene()
    if case == "no_contact":
        act.ai.all_enemy_units.clear()
    elif case == "memory":
        enemy.is_memory = True
    elif case == "air_only":
        enemy.type_id, enemy.can_attack, enemy.ground_range = U.CORRUPTOR, True, 0
    elif case == "worker_scout":
        enemy.type_id, enemy.can_attack, enemy.ground_range = U.DRONE, True, .1
        enemy.is_attacking = False
    elif case == "in_range":
        hall.position = near.position.offset((4, 0))
    elif case == "no_path":
        act.pather.map = NS(find_path=lambda *args, **kwargs: ([], 0))
    elif case == "unreachable_alternative":
        grid = np.ones((160, 160), dtype=np.uint8)
        grid[35:40, :] = 0
        act.pather.map = Sc2Map(grid, grid, grid * 191, Rect((4, 4, 152, 152)))
    elif case == "both_exposed":
        act.ai.all_enemy_units.append(NS(**dict(vars(enemy), position=Point2((122, 35)))))
    elif case == "assigned":
        act.ai.bench_combat_tags.add(other.tag)
    elif case == "acting":
        act.ai.unit_tags_received_action.add(other.tag)
    elif case == "low_energy":
        other.energy = 24
    elif case == "busy":
        other.orders.append(object())
    assert not asyncio.run(act.execute())
    near.assert_called_once_with(A.EFFECT_INJECTLARVA, hall)
    other.assert_not_called()
