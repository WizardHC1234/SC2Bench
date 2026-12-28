"""Resource feedback preserves native scheduling and automatic queue execution."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.backends.sharpy.backend import SharpyBackend, _ensure_runtime_paths
from sc2bench_env.interface.observation_text import brief_priority_lines
from sc2bench_env.runtime.task import Demand, DemandState
from sc2bench_env.runtime.task_manager import TaskManager

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.units import Units
from sc2bench_env.backends.sharpy.macro import ActOngoingMacroTasks, _estimate_cost, production_feedback
from sc2bench_env.backends.sharpy.races import protoss_warp


def task(action, target, order=1, **extra):
    return dict(task_id=f"task-{order}", action=action, target=target,
                order_index=order, _started=True,
                _act=NS(execute=AsyncMock(return_value=False)), **extra)


def scheduler(tasks, race="terran", minerals=1000, vespene=1000, free_supply=30, *, native_prereqs=False):
    macro = ActOngoingMacroTasks(tasks, race=race)
    ai = NS(minerals=minerals, vespene=vespene, supply_cap=8 + free_supply,
            supply_used=8, already_pending=lambda kind: 0)
    ai.structures = Units([], ai)
    ai.units = Units([NS(type_id=kind, tag=index, is_ready=True)
                      for index, kind in enumerate((U.SCV, U.PROBE, U.DRONE, U.LARVA), 1)], ai)
    macro.ai = ai
    macro._count_ready = lambda target: 1
    if not native_prereqs:
        # Mirror the scheduler's stubbed technology tree in the read-only feedback pass.
        from unittest.mock import Mock
        macro.adapter = Mock(wraps=macro.adapter, race_name=race, count_ready=lambda ai, target: 1)
    macro._ready_progress = lambda demand: 0
    return macro


def observe(macro, minerals, gas, *, supply=20, in_prod=None, en_route=None):
    """Publish a new SC2 sample before another execute() can refresh the Acts."""
    backend = SharpyBackend()
    backend._adapter = macro.adapter
    manager = TaskManager(race=macro.race)
    for t in macro.active_tasks:
        order = Demand(t["action"], t["target"], demand_id=t["task_id"], count=t.get("count", 1),
                       order_index=t["order_index"], to=t.get("to"), waiting_for=t.get("_waiting_for"))
        manager.demands[order.demand_id] = order
    backend.submit(manager.active_demands())
    snapshot = BackendSnapshot(minerals=minerals, vespene=gas, supply_cap=supply,
                               info={"workers_en_route": en_route or {}})
    reasons, costs = production_feedback(macro.ai, macro.adapter, macro.active_tasks)
    backend._bridge.on_frame(snapshot=snapshot, in_production_units=in_prod or {},
                             in_progress_buildings={}, in_progress_research={}, macro_errors={},
                             waiting_reasons=reasons, production_costs=costs)
    manager.apply_updates(backend.collect_updates(), game_time=1)
    return manager.production_priority_summary()


@pytest.mark.parametrize("race,action,target,minerals,gas", [
    ("terran", "train", "siege_tank", 877, 128),
    ("protoss", "build", "robotics_bay", 1090, 150),
    ("zerg", "train", "roach", 75, 25),
])
def test_new_income_clears_stale_budget_at_pause_without_starting_work(race, action, target, minerals, gas):
    request = task(action, target)
    previous_gas = _estimate_cost(request, race=race)["vespene"] - 1
    macro = scheduler([request], race, minerals, previous_gas)
    asyncio.run(macro.execute())
    assert request["_waiting_for"] == "vespene"
    rows = observe(macro, minerals, gas)
    assert rows[0]["state"] == DemandState.WAITING_TO_START
    assert "waiting_for" not in rows[0]
    assert "budget" not in "\n".join(brief_priority_lines(rows))
    assert request["_waiting_for"] == "vespene"
    request["_act"].execute.assert_not_awaited()


@pytest.mark.parametrize("race,target", [
    ("terran", "siege_tank"), ("protoss", "stalker"), ("zerg", "roach")])
def test_new_frame_retains_priority_but_never_charges_paid_units_twice(race, target):
    first, second = task("train", target), task("train", target, 2)
    macro = scheduler([second, first], race, minerals=0, vespene=0)
    asyncio.run(macro.execute())
    cost = _estimate_cost(first, race=race)
    bank = (2 * cost["minerals"], cost["vespene"])
    rows = observe(macro, *bank)
    assert [row.get("waiting_for") for row in rows] == [None, "vespene"]
    paid = observe(macro, *bank, in_prod={target: 1})
    assert paid[0]["in_production"] == 1
    assert all("waiting_for" not in row for row in paid)


@pytest.mark.parametrize("race,unit,kind,other", [
    ("terran", "marine", U.MARINE, "scv"),
    ("protoss", "immortal", U.IMMORTAL, "stalker"),
    ("zerg", "roach", U.ROACH, "drone"),
])
def test_completion_and_next_payment_share_a_frame(race, unit, kind, other):
    first = task("train", unit, count=3, to_count=3, _ready_seen=1)
    second = task("train", other, 2)
    price = _estimate_cost(first, race=race)
    other_price = _estimate_cost(second, race=race)
    macro = scheduler([second, first], race, free_supply=price["supply"])
    macro._ready_progress = lambda row: 2 if row is first else 0

    async def produce():
        if macro.ai.already_pending(kind):
            return True
        macro.ai.minerals -= price["minerals"]
        macro.ai.vespene -= price["vespene"]
        return False

    first["_act"].execute.side_effect = produce
    asyncio.run(macro.execute())
    # The last slot was spent this frame. It cannot be used by another order.
    assert second["_waiting_for"] == "supply"
    second["_act"].execute.assert_not_awaited()
    assert first["_paid"] and "_budget_hold" not in first

    # Next native snapshot already accounts for the third unit's cost.
    macro.ai.already_pending = lambda target: int(target == kind)
    macro.ai.supply_cap = macro.ai.supply_used + other_price["supply"]
    macro.ai.minerals = other_price["minerals"]
    macro.ai.vespene = other_price["vespene"]
    asyncio.run(macro.execute())
    second["_act"].execute.assert_awaited_once()
    assert "_budget_hold" not in first


def test_parallel_training_completion_does_not_recharge_other_paid_lane():
    order = task("train", "immortal", count=2, to_count=2, _ready_seen=0,
                 _paid=True, _resource_committed=True)
    stalker = task("train", "stalker", 2)
    macro = scheduler([order, stalker], "protoss", minerals=125, vespene=50, free_supply=2)
    macro._ready_progress = lambda row: int(row is order)
    macro.ai.already_pending = lambda kind: int(kind == U.IMMORTAL)
    order["_act"].execute.return_value = True  # One complete, one still training.
    asyncio.run(macro.execute())
    assert "_budget_hold" not in order
    stalker["_act"].execute.assert_awaited_once()


@pytest.mark.parametrize("minerals,gas,free,reason", [
    (400, 150, 6, None), (399, 150, 6, "minerals"),
    (400, 149, 6, "vespene"), (400, 150, 5, "supply"),
])
def test_parallel_production_uses_the_remaining_native_budget(minerals, gas, free, reason):
    from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match
    snapshot = require_snapshot_match(game_version="4.10.0.75689", base_build=75689,
                                      data_version="B89B5D6FA7CBF6452E721311BFBC6CB2")
    first, second = task("train", "immortal"), task("train", "stalker", 2)
    macro = scheduler([second, first], "protoss", minerals, gas, free)

    async def pay():
        macro.ai.minerals -= 275
        macro.ai.vespene -= 100
        return False

    first["_act"].execute.side_effect = pay
    with game_data(snapshot):
        asyncio.run(macro.execute())
    first["_act"].execute.assert_awaited_once()
    assert "_budget_hold" not in first
    assert second.get("_waiting_for") == reason
    assert second["_act"].execute.await_count == int(reason is None)


def test_supply_refresh_and_worker_travel_do_not_repeat_previous_money_block():
    depot, unit = task("build", "supply_depot"), task("train", "marine", 2)
    macro = scheduler([depot, unit], minerals=0, free_supply=0)
    asyncio.run(macro.execute())
    assert unit["_waiting_for"] == "supply"
    rows = observe(macro, 120, 0, supply=1, en_route={"supply_depot": 1})
    assert rows[0]["state"] == DemandState.WORKER_EN_ROUTE
    assert "worker assigned; construction not started" in "\n".join(brief_priority_lines(rows))
    assert "waiting_for" not in rows[0]
    assert rows[1]["waiting_for"] == "minerals"


@pytest.mark.parametrize("race,gas", [
    ("terran", "refinery"), ("protoss", "assimilator"), ("zerg", "extractor"),
])
def test_last_geyser_is_taken_by_the_en_route_worker_only(race, gas):
    orders = [task("build", gas, n, _waiting_for="no_available_geyser") for n in (1, 2)]
    macro = scheduler(orders, race)
    first, second = observe(macro, 200, 0, en_route={gas: 1})
    assert first["state"] == DemandState.WORKER_EN_ROUTE
    assert "waiting_for" not in first
    assert second["waiting_for"] == "no_available_geyser"


def test_zergling_budget_holds_one_pair_and_one_supply_per_larva():
    from sc2bench_env.catalog.registry import cost_table, get_target

    assert get_target("zergling", race="zerg").minerals == 25
    assert cost_table(race="zerg")["zergling"]["minerals"] == 50
    pair = task("train", "zergling", count=6)
    drone = task("train", "drone", 2)
    macro = scheduler([pair, drone], "zerg", minerals=30, vespene=0, free_supply=2)
    asyncio.run(macro.execute())
    pair["_act"].execute.assert_not_awaited()
    assert pair["_waiting_for"] == "minerals"
    assert observe(macro, 30, 0)[0]["shortfall"] == {"minerals": [30, 50]}

    macro.ai.minerals = 75
    asyncio.run(macro.execute())
    pair["_act"].execute.assert_awaited_once()
    drone["_act"].execute.assert_not_awaited()
    assert drone["_waiting_for"] == "minerals"
    rows = observe(macro, 75, 0, supply=2)
    assert "waiting_for" not in rows[0]
    assert rows[1]["shortfall"] == {"minerals": [25, 50]}
    assert all("waiting_for" not in row for row in observe(macro, 100, 0, supply=2))


def test_no_larva_overrides_stale_gas_and_new_larva_clears_old_blocker():
    request = task("train", "roach")
    macro = scheduler([request], "zerg", vespene=0)
    asyncio.run(macro.execute())
    larva = macro.ai.units.pop()
    assert observe(macro, 100, 30)[0]["waiting_for"] == "no_larva"
    asyncio.run(macro.execute())
    assert request["_waiting_for"] == "no_larva"
    macro.ai.units.append(larva)
    assert observe(macro, 100, 0)[0]["waiting_for"] == "vespene"
    assert "waiting_for" not in observe(macro, 100, 30)[0]


def test_lair_uses_morph_cost_at_the_current_gas_boundary():
    request = task("morph_townhall", "townhall_0", to="lair")
    macro = scheduler([request], "zerg", 240, 92)
    asyncio.run(macro.execute())
    assert observe(macro, 240, 92)[0]["waiting_for"] == "vespene"
    assert "waiting_for" not in observe(macro, 240, 100)[0]


@pytest.mark.parametrize("race,unit,gas,price", [
    ("terran", "siege_tank", 45, 125),
    ("protoss", "stalker", 12, 50),
    ("zerg", "mutalisk", 43, 100),
])
def test_partial_train_without_previous_hold_rechecks_only_next_batch(race, unit, gas, price):
    request = task("train", unit, count=3, _paid=True)
    macro = scheduler([request], race)
    partial = observe(macro, 700, gas, in_prod={unit: 2})
    assert partial[0]["shortfall"] == {"gas": [gas, price]}
    assert partial[0]["waiting_to_produce"] == 1
    text = brief_priority_lines(partial)[-1]
    assert f"Waiting for gas ({price} required per unit)" in text
    assert f"{gas}/{price}" not in text and "production active" not in text
    for amount, paid in [(price, 2), (gas, 3)]:
        clear = observe(macro, 700, amount, in_prod={unit: paid})[0]
        assert "shortfall" not in clear and "waiting_for" not in clear
    request["_act"].execute.assert_not_awaited()


def test_active_training_rechecks_only_the_unpaid_remainder():
    request = task("train", "siege_tank", count=2)
    macro = scheduler([request], vespene=0)
    asyncio.run(macro.execute())
    paid = {"siege_tank": 1}
    assert observe(macro, 150, 120, in_prod=paid)[0]["waiting_for"] == "vespene"
    assert "waiting_for" not in observe(macro, 150, 125, in_prod=paid)[0]


@pytest.mark.parametrize("race,unit,producer", [
    ("terran", "marine", U.BARRACKS),
    ("protoss", "stalker", U.GATEWAY),
    ("zerg", "queen", U.HATCHERY),
])
def test_busy_producer_only_blocks_unstarted_units(race, unit, producer):
    request = task("train", unit, count=2)
    macro = scheduler([request], race)
    macro.ai.structures.append(NS(type_id=producer, is_ready=True, is_powered=True,
                                  is_flying=False, orders=[object()], tag=102, add_on_tag=0))
    asyncio.run(macro.execute())
    partial = observe(macro, 500, 200, in_prod={unit: 1})
    assert partial[0]["waiting_for"] == "producer_busy"
    full = observe(macro, 500, 200, in_prod={unit: 2})
    assert full[0]["waiting_to_produce"] == 0
    assert "waiting_for" not in full[0]
    assert "In production: 2" in brief_priority_lines(full)[-1]
    assert "Unstarted" not in brief_priority_lines(full)[-1]


def test_power_outage_overrides_previous_budget_until_gateway_is_powered():
    request = task("train", "stalker")
    macro = scheduler([request], "protoss", vespene=0)
    asyncio.run(macro.execute())
    gateway = NS(type_id=U.GATEWAY, is_ready=True, is_powered=False, orders=[], tag=101)
    macro.ai.structures.append(gateway)
    assert observe(macro, 125, 50)[0]["waiting_for"] == "unpowered"
    asyncio.run(macro.execute())
    assert request["_waiting_for"] == "unpowered"
    gateway.is_powered = True
    assert "waiting_for" not in observe(macro, 125, 50)[0]


def test_newly_completed_prerequisite_exposes_current_mineral_shortfall():
    request = task("train", "marine", _waiting_for="prerequisite:barracks")
    macro = scheduler([request], native_prereqs=True)
    assert observe(macro, 40, 0)[0]["waiting_for"] == "prerequisite:barracks"
    macro.ai.structures.append(NS(type_id=U.BARRACKS, is_ready=True, is_flying=False,
                                  orders=[], tag=100, add_on_tag=0))
    assert observe(macro, 40, 0)[0]["waiting_for"] == "minerals"
    assert "waiting_for" not in observe(macro, 50, 0)[0]


@pytest.mark.parametrize("race,base,worker", [
    ("terran", "command_center", "scv"),
    ("protoss", "nexus", "probe"),
    ("zerg", "hatchery", "drone"),
])
def test_unsafe_expansion_shows_cost_without_reserving_it(race, base, worker):
    from sc2bench_env.catalog.registry import get_target
    cost = get_target(base, race=race).minerals
    expansion = task("build", base, _waiting_for="expansion_unsafe")
    macro = scheduler([expansion, task("train", worker, 2)], race)
    rows = observe(macro, 50, 0)
    assert rows[0]["waiting_for"] == "expansion_unsafe"
    assert rows[0]["shortfall"] == {"minerals": [50, cost]}
    assert "waiting_for" not in rows[1]
    assert "shortfall" not in observe(macro, cost, 0)[0]
    assert "shortfall" not in observe(macro, 0, 0, en_route={base: 1})[0]


def test_server_snapshot_expansion_costs_with_site_blocker():
    from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match
    snapshot = require_snapshot_match(game_version="4.10.0.75689", base_build=75689,
                                      data_version="B89B5D6FA7CBF6452E721311BFBC6CB2")
    with game_data(snapshot):
        for race, base, price in [("terran", "command_center", 400),
                                  ("protoss", "nexus", 400), ("zerg", "hatchery", 300)]:
            request = task("build", base, _waiting_for="expansion_unsafe")
            row = observe(scheduler([request], race), 15, 965)[0]
            assert row["shortfall"] == {"minerals": [15, price]}
            assert row["waiting_for"] == "expansion_unsafe"


@pytest.mark.parametrize("race,unit", [
    ("terran", "siege_tank"), ("protoss", "stalker"), ("zerg", "roach"),
])
def test_partial_order_retains_all_independent_shortages(race, unit):
    macro = scheduler([task("train", unit, count=2)], race)
    row = observe(macro, 0, 0, supply=0, in_prod={unit: 1})[0]
    assert row["waiting_for"] == "supply"
    assert set(row["shortfall"]) == {"minerals", "gas", "supply"}
    paid = observe(macro, 0, 0, supply=0, in_prod={unit: 2})[0]
    assert "shortfall" not in paid and "waiting_for" not in paid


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
    assert observe(macro, minerals, gas)[1]["waiting_for"] == "minerals_and_vespene"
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
    assert "waiting_for" not in observe(macro, 50, 0)[0]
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
