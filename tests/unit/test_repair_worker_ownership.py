"""Automatic repair must preserve dedicated worker tasks and real repair costs."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
import pytest
from sharpy.managers.core.roles import UnitTask
from sharpy.plans.tactics.terran.repair import Repair
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.unit import UnitOrder
from s2clientprotocol import raw_pb2


def scene(roles,gas=100):
    workers=[NS(tag=i+1,orders=[],is_repairing=False,is_constructing_scv=False,repair=MagicMock()) for i in range(len(roles))]
    target=NS(tag=100,type_id=U.MEDIVAC,is_ready=True,health_percentage=.5,is_structure=False,is_mechanical=True)
    zone=NS(our_power=NS(power=0),assaulting_enemy_power=NS(power=0),our_workers=workers,our_units=[target])
    act=Repair();act.zone_manager=NS(our_zones=[zone]);act.solve_scv_count=lambda *_:1
    act.roles=NS(unit_role=lambda w:roles[w.tag-1],set_task=MagicMock())
    act.ai=NS(minerals=500,vespene=gas,unit_tags_received_action=set(),calculate_unit_value=lambda _:NS(minerals=100,vespene=100))
    return act,workers


@pytest.mark.parametrize('dedicated',[UnitTask.Scouting,UnitTask.Building,UnitTask.Reserved])
def test_repair_selects_a_free_worker_instead_of_a_dedicated_worker(dedicated):
    act,workers=scene([dedicated,UnitTask.Gathering])
    asyncio.run(act.execute())
    workers[0].repair.assert_not_called();workers[1].repair.assert_called_once()


def test_repair_does_not_overwrite_an_action_sent_this_frame():
    act,workers=scene([UnitTask.Gathering,UnitTask.Gathering])
    act.ai.unit_tags_received_action={1}
    asyncio.run(act.execute())
    workers[0].repair.assert_not_called();workers[1].repair.assert_called_once()


def test_gas_cost_repair_waits_at_zero_gas_but_mineral_only_repair_can_continue():
    act,workers=scene([UnitTask.Gathering],gas=0)
    asyncio.run(act.execute());workers[0].repair.assert_not_called()
    act.ai.calculate_unit_value=lambda _:NS(minerals=400,vespene=0)
    asyncio.run(act.execute());workers[0].repair.assert_called_once()


def fleet(workers=4, ships=3):
    act, scvs = scene([UnitTask.Gathering] * workers)
    zone = act.zone_manager.our_zones[0]
    act.ai.gas_buildings = NS(tags={400})
    for worker in scvs:
        worker.is_carrying_vespene = False
    zone.is_under_attack = False
    zone.our_townhall = NS(is_ready=True)
    zone.our_units = [
        NS(tag=100+i, type_id=U.BATTLECRUISER, is_ready=True,
           health_percentage=.2, is_structure=False, is_mechanical=True)
        for i in range(ships)
    ]
    return act, scvs, zone


@pytest.mark.parametrize("count,expected", [(3, 1), (6, 2), (15, 5), (22, 8)])
def test_repair_capacity_scales_with_free_workers_and_targets_stay_distinct(count, expected):
    act, workers, zone = fleet(workers=count, ships=12)
    asyncio.run(act.execute())
    for worker, ship in zip(workers[:expected], zone.our_units):
        worker.repair.assert_called_once_with(ship)
        worker.is_repairing = True
        worker.orders = [NS(target=ship.tag)]
    asyncio.run(act.execute())
    assert sum(worker.repair.call_count for worker in workers) == expected


@pytest.mark.parametrize("condition", ["one_spare", "defense", "recovered", "same_ship", "scout", "unfinished"])
def test_fleet_repair_keeps_worker_reserve_and_respects_existing_tasks(condition):
    act, workers, zone = fleet(workers=4, ships=2)
    workers[0].is_repairing = True
    workers[0].orders = [NS(target=zone.our_units[0].tag)]
    if condition == "one_spare":
        act.ai.unit_tags_received_action.add(workers[2].tag)
    elif condition == "defense":
        zone.is_under_attack = True
    elif condition == "recovered":
        zone.our_units[1].health_percentage = .3
    elif condition == "same_ship":
        zone.our_units.pop()
    elif condition == "unfinished":
        zone.our_townhall.is_ready = False
    else:
        act.roles.unit_role = lambda w: UnitTask.Scouting if w.tag == 3 else UnitTask.Gathering
    asyncio.run(act.execute())
    for worker in workers:
        worker.repair.assert_not_called()


def test_extra_repairers_leave_vespene_workers_on_gas():
    act, workers, zone = fleet(workers=6, ships=3)
    workers[0].is_repairing = True
    workers[0].orders = [NS(target=zone.our_units[0].tag)]
    workers[1].orders = [NS(target=400)]
    workers[2].is_carrying_vespene = True
    asyncio.run(act.execute())
    workers[1].repair.assert_not_called()
    workers[2].repair.assert_not_called()
    workers[3].repair.assert_called_once_with(zone.our_units[1])
    assert sum(w.repair.call_count for w in workers) == 1


def test_fleet_repair_distinguishes_movement_coordinates_from_gas_tags():
    act, workers, zone = fleet(workers=6, ships=2)
    workers[0].is_repairing = True
    workers[0].orders = [NS(target=zone.our_units[0].tag)]
    # SC2 sends a protobuf Point while an SCV is moving between mineral lines.
    move = raw_pb2.UnitOrder(ability_id=16)
    move.target_world_space_pos.x = 45
    bot = NS(_game_data=NS(abilities={16: None}))
    workers[1].orders = [UnitOrder.from_proto(move, bot)]
    workers[2].orders = [NS(target=400)]
    asyncio.run(act.execute())
    workers[2].repair.assert_not_called()
    assert sum(w.repair.call_count for w in workers) == 1
    assert any(w.repair.call_args and w.repair.call_args.args == (zone.our_units[1],) for w in workers)
