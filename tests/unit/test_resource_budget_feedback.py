"""Resource feedback preserves native scheduling and automatic queue execution."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.units import Units
from sc2bench_env.backends.sharpy.macro import ActOngoingMacroTasks, _estimate_cost
from sc2bench_env.backends.sharpy.races import protoss_warp


def task(action, target, order=1, **extra):
    return dict(task_id=f"task-{order}", action=action, target=target,
                order_index=order, _started=True,
                _act=NS(execute=AsyncMock(return_value=False)), **extra)


def scheduler(tasks, race="terran", minerals=1000, vespene=1000, free_supply=30):
    macro = ActOngoingMacroTasks(tasks, race=race)
    ai = NS(minerals=minerals, vespene=vespene, supply_cap=8 + free_supply,
            supply_used=8, already_pending=lambda kind: 0)
    ai.structures = Units([], ai)
    ai.units = Units([NS(type_id=kind, tag=index, is_ready=True)
                      for index, kind in enumerate((U.SCV, U.PROBE, U.DRONE, U.LARVA), 1)], ai)
    macro.ai = ai
    macro._count_ready = lambda target: 1
    macro._ready_progress = lambda demand: 0
    return macro




@pytest.mark.parametrize("race,target", [
    ("terran", "siege_tank"), ("protoss", "stalker"), ("zerg", "roach")])
@pytest.mark.parametrize("missing,expected", [
    ((True, False), "minerals"), ((False, True), "vespene"),
    ((True, True), "minerals_and_vespene")])
def test_real_macro_distinguishes_single_and_combined_budget_shortfalls(race, target, missing, expected):
    demand = task("train", target)
    cost = _estimate_cost(demand, race=race)
    mineral_bank = cost["minerals"] - int(missing[0])
    gas_bank = cost["vespene"] - int(missing[1])
    macro = scheduler([demand], race, mineral_bank, gas_bank)
    asyncio.run(macro.execute())
    assert demand["_waiting_for"] == expected
    demand["_act"].execute.assert_not_awaited()
    assert (macro.ai.minerals, macro.ai.vespene) == (mineral_bank, gas_bank)


@pytest.mark.parametrize("race,target", [
    ("terran", "siege_tank"), ("protoss", "stalker"), ("zerg", "roach")])
def test_supply_still_precedes_missing_minerals_and_gas(race, target):
    demand = task("train", target)
    macro = scheduler([demand], race, minerals=0, vespene=0, free_supply=0)
    asyncio.run(macro.execute())
    assert demand["_waiting_for"] == "supply"
    demand["_act"].execute.assert_not_awaited()


def test_energy_waiting_does_not_change_a_later_build_budget():
    scan, depot = task("scan", "zone_1"), task("build", "supply_depot", 2)
    macro = scheduler([scan, depot], minerals=100, vespene=0)
    asyncio.run(macro.execute())
    assert scan["_waiting_for"] == "energy"
    scan["_act"].execute.assert_not_awaited()
    depot["_act"].execute.assert_awaited_once()


@pytest.mark.parametrize("race,target", [
    ("terran", "siege_tank"), ("protoss", "stalker"), ("zerg", "roach")])
def test_earlier_soft_reservation_can_block_both_currencies_despite_sufficient_bank(race, target):
    first, second = task("train", target), task("train", target, 2)
    cost = _estimate_cost(first, race=race)
    minerals, gas = cost["minerals"] * 1.5, cost["vespene"] * 1.5
    macro = scheduler([first, second], race, minerals, gas)
    asyncio.run(macro.execute())
    first["_act"].execute.assert_awaited_once()
    second["_act"].execute.assert_not_awaited()
    assert second["_waiting_for"] == "minerals_and_vespene"
    assert macro.ai.minerals >= cost["minerals"] and macro.ai.vespene >= cost["vespene"]
    assert (macro.ai.minerals, macro.ai.vespene) == (minerals, gas)


def test_unfunded_earlier_work_keeps_its_original_soft_reservation():
    first, second = task("build", "engineering_bay"), task("train", "marine", 2)
    macro = scheduler([first, second], minerals=100, vespene=0)
    asyncio.run(macro.execute())
    assert first["_waiting_for"] == second["_waiting_for"] == "minerals"
    for demand in (first, second):
        demand["_act"].execute.assert_not_awaited()
    assert macro.ai.minerals == 100


@pytest.mark.parametrize("race,research,host,build", [
    ("terran", "infantry_armor_1", U.ENGINEERINGBAY, "supply_depot"),
    ("protoss", "ground_armor_1", U.FORGE, "pylon"),
    ("zerg", "ground_carapace_1", U.EVOLUTIONCHAMBER, "hatchery")])
def test_producer_busy_still_leaves_all_budget_for_later_construction(race, research, host, build):
    first, second = task("research", research), task("build", build, 2)
    first["_act"].from_buildings = {host}
    macro = scheduler([first, second], race, minerals=300, vespene=0)
    macro.ai.structures.append(NS(type_id=host, is_ready=True, is_flying=False,
                                  is_powered=True, orders=[object()], tag=100, add_on_tag=0))
    asyncio.run(macro.execute())
    assert first["_waiting_for"] == "producer_busy"
    first["_act"].execute.assert_not_awaited()
    second["_act"].execute.assert_awaited_once()


def test_pending_training_starts_when_slot_frees_without_another_decision():
    demand = task("train", "marine")
    macro = scheduler([demand])
    barracks = NS(type_id=U.BARRACKS, is_ready=True, is_flying=False,
                  orders=[object()], tag=100, add_on_tag=0)
    macro.ai.structures.append(barracks)
    asyncio.run(macro.execute())
    assert demand["_waiting_for"] == "producer_busy"
    demand["_act"].execute.assert_not_awaited()
    # Another engine frame during the same advance: no new task or decision.
    barracks.orders.clear()
    asyncio.run(macro.execute())
    assert "_waiting_for" not in demand
    demand["_act"].execute.assert_awaited_once()


@pytest.mark.parametrize("minerals,gas,expected", [
    (124, 50, "minerals"), (125, 49, "vespene"),
    (124, 49, "minerals_and_vespene")])
def test_native_protoss_gateway_reports_actual_currency_without_issuing_a_train(minerals, gas, expected):
    act = protoss_warp.ActGatewayTrain(U.STALKER, 1)
    ai = NS(minerals=minerals, vespene=gas, already_pending=lambda kind: 0,
            can_afford=lambda kind: False, calculate_cost=lambda kind: NS(minerals=125, vespene=50))
    gate = NS(type_id=U.GATEWAY, is_ready=True, is_idle=True, is_powered=True,
              orders=[], tag=1, train=AsyncMock())
    ai.units, ai.structures = Units([], ai), Units([gate], ai)
    act.ai = ai
    assert asyncio.run(act.execute()) is False
    assert act.waiting_reason == expected
    gate.train.assert_not_called()


def test_native_resource_fallback_does_not_invent_a_currency_when_cost_is_unknown():
    ai = NS(minerals=100, vespene=100)
    assert protoss_warp._unit_resource_waiting(ai, U.STALKER) == "resources"


def test_native_gateway_supply_shortfall_precedes_both_currencies_when_known():
    act = protoss_warp.ActGatewayTrain(U.STALKER, 1)
    ai = NS(minerals=124, vespene=49, supply_left=0,
            already_pending=lambda kind: 0, can_afford=lambda kind: False,
            calculate_cost=lambda kind: NS(minerals=125, vespene=50),
            calculate_supply_cost=lambda kind: 2)
    gate = NS(type_id=U.GATEWAY, is_ready=True, is_idle=True, is_powered=True,
              orders=[], tag=1, train=AsyncMock())
    ai.units, ai.structures = Units([], ai), Units([gate], ai)
    act.ai = ai
    assert asyncio.run(act.execute()) is False
    assert act.waiting_reason == "supply"
    gate.train.assert_not_called()


@pytest.mark.parametrize("minerals,gas,expected", [
    (49, 50, "minerals"), (50, 49, "vespene"),
    (49, 49, "minerals_and_vespene")])
def test_native_warpgate_conversion_preserves_no_order_when_unaffordable(monkeypatch, minerals, gas, expected):
    act = protoss_warp.ActWarpGateConversion(1)
    ai = NS(minerals=minerals, vespene=gas, already_pending_upgrade=lambda kind: 1)
    gate = NS(type_id=U.GATEWAY, is_ready=True, orders=[], tag=1)
    ai.structures = Units([gate], ai)
    act.ai = ai
    monkeypatch.setattr(protoss_warp, "_first_conversion_price", lambda: (50, 50))
    monkeypatch.setattr(protoss_warp, "_raw_ability_ids", AsyncMock(return_value={1: set()}))
    assert asyncio.run(act.execute()) is False
    assert act.waiting_reason == expected
