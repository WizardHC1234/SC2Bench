"""Repair must wait while its target is actually channeling Tactical Jump."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.game_data import AbilityData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from s2clientprotocol import data_pb2
from sharpy.managers.core.roles import UnitTask
from sharpy.plans.tactics.terran.repair import Repair
from tests.unit.test_combat_execution import UnitStub


def scene(branch, ability):
    worker = NS(tag=1, orders=[], is_repairing=False, is_constructing_scv=False, repair=MagicMock())
    target = UnitStub(4397203482, U.BATTLECRUISER, flying=True, health=146 if branch == "normal" else 500,
                      health_max=550, health_percentage=146 / 550 if branch == "normal" else 500 / 550,
                      is_mechanical=True, orders=[NS(ability=ability)])
    ai = NS(minerals=5000, vespene=5000, unit_tags_received_action=set(),
            calculate_unit_value=lambda _: NS(minerals=400, vespene=300))
    ai._distance_units_to_pos = lambda units, point: [unit.distance_to(point) for unit in units]
    zone = NS(our_power=NS(power=0), assaulting_enemy_power=NS(power=0 if branch == "normal" else 11),
              our_workers=[worker], our_units=Units([target], ai), known_enemy_units=NS(center=Point2((0, 0))))
    act = Repair()
    act.ai, act.zone_manager = ai, NS(our_zones=[zone])
    act.roles = NS(unit_role=lambda _: UnitTask.Gathering, set_task=MagicMock())
    act.solve_scv_count = lambda *_: 1
    return act, worker, target


@pytest.mark.parametrize("branch", ["normal", "pre_repair"])
@pytest.mark.parametrize("representation", ["native_data", "native_int", "exact_only"])
def test_actual_jump_order_blocks_repair_and_order_end_restores_it(branch, representation):
    if representation == "native_data":
        ability = AbilityData(None, data_pb2.AbilityData(ability_id=2358, target=2))
        assert ability.id == A.EFFECT_TACTICALJUMP
    elif representation == "native_int":
        ability = NS(id=2358)
    else:
        ability = NS(exact_id=A.EFFECT_TACTICALJUMP)
    act, worker, target = scene(branch, ability)
    asyncio.run(act.execute())
    worker.repair.assert_not_called()
    act.roles.set_task.assert_not_called()
    target.orders = []
    asyncio.run(act.execute())
    worker.repair.assert_called_once_with(target)


@pytest.mark.parametrize("branch", ["normal", "pre_repair"])
@pytest.mark.parametrize("kind", [U.BATTLECRUISER, U.MEDIVAC, U.SIEGETANK, U.THOR])
def test_ordinary_damaged_mechanical_targets_keep_repair_behavior(branch, kind):
    act, worker, target = scene(branch, NS(id=A.MOVE_MOVE))
    target.type_id = kind
    asyncio.run(act.execute())
    worker.repair.assert_called_once_with(target)


def test_other_battlecruiser_cast_does_not_block_repairs():
    act, worker, target = scene("normal", NS(id=A.YAMATO_YAMATOGUN))
    asyncio.run(act.execute())
    worker.repair.assert_called_once_with(target)


def test_platform_uses_this_repair_controller():
    from sc2bench_env.backends.sharpy.races import terran
    assert terran.Repair is Repair
