from types import SimpleNamespace as NS

from sc2.ids.unit_typeid import UnitTypeId as U
from sharpy.plans.tactics.distribute_workers import WorkStatus
from sharpy.general.zone import Zone
from sharpy.managers.core.unit_value import UnitValue

from sc2bench_env.backends.sharpy.worker_distribution import GasTarget, DynamicDistributeWorkers


def step(controller, time, minerals=1800, gas=30, workers=20, capacity=9, slots=32):
    return controller.update(time, workers, capacity, slots, minerals, gas, 900, 240)


def test_gas_shortage_ramps_gradually_and_respects_capacity():
    controller = GasTarget()
    assert step(controller, 0) == 7
    assert step(controller, 1) == 7
    assert step(controller, 5) == 8
    assert step(controller, 10) == 9
    assert step(controller, 15) == 9


def test_reversal_waits_then_returns_towards_base():
    controller = GasTarget()
    step(controller, 0)
    step(controller, 5)
    assert step(controller, 10, minerals=20, gas=500) == 8
    assert step(controller, 20, minerals=20, gas=500) == 7
    assert step(controller, 25, minerals=20, gas=500) == 6


def test_no_pressure_holds_target_and_no_speculative_demand_is_needed():
    controller = GasTarget()
    assert step(controller, 0, minerals=50, gas=50) == 6
    assert step(controller, 5, minerals=2000, gas=2000) == 6


def test_losses_and_unavailable_gas_override_cooldown():
    controller = GasTarget()
    step(controller, 0)
    assert step(controller, 1, workers=6) == 0
    assert step(controller, 2, capacity=0) == 0


def test_no_mineral_slots_does_not_reserve_nonexistent_work():
    assert step(GasTarget(), 0, minerals=0, gas=0, slots=0) == 9


def setup_work():
    allocator = DynamicDistributeWorkers()
    safe = NS(is_ours=True, is_under_attack=False, needs_evacuation=False)
    allocator.zone_manager = NS(zone_for_unit=lambda unit: safe)
    hall = NS(type_id=U.COMMANDCENTER, tag=1, is_ready=True, has_vespene=False)
    gas = NS(type_id=U.REFINERY, tag=2, is_ready=True, has_vespene=True)
    allocator.work_queue = [WorkStatus(hall, 4), WorkStatus(gas, 3)]
    allocator.active_gas_workers = 4
    allocator.gas_workers_target = 5
    return allocator, hall, gas


def test_multiple_idle_workers_cannot_overfill_global_gas_goal():
    allocator, hall, gas = setup_work()
    assert allocator.get_new_work(NS(type_id=U.SCV)) is gas
    assert allocator.active_gas_workers == 5
    assert allocator.get_new_work(NS(type_id=U.SCV)) is hall


def test_mules_and_unfinished_or_empty_gas_are_not_gas_destinations():
    for kind in ('mule', 'unfinished', 'empty'):
        allocator, hall, gas = setup_work()
        if kind == 'unfinished':
            gas.is_ready = False
        if kind == 'empty':
            gas.has_vespene = False
        assert allocator.get_new_work(NS(type_id=U.MULE if kind == 'mule' else U.SCV)) is hall


def test_unsafe_gas_is_never_a_destination():
    allocator, hall, gas = setup_work()
    allocator.zone_manager.zone_for_unit = lambda unit: NS(
        is_ours=True, is_under_attack=unit is gas, needs_evacuation=False)
    assert allocator.get_new_work(NS(type_id=U.SCV)) is hall


def test_unguarded_expansion_receives_surplus_workers_even_with_one_scout():
    allocator, hall, gas = setup_work()
    values = UnitValue()
    zone = object.__new__(Zone)
    zone.our_townhall = hall
    zone._is_enemys = zone.needs_evacuation = False
    zone.assaulting_enemies = zone.known_enemy_units = []
    zone.known_enemy_power = zone.assaulting_enemy_power = NS(power=0)
    allocator.zone_manager.zone_for_unit = lambda unit: zone
    allocator.work_queue = [WorkStatus(hall, 16)]
    source = WorkStatus(NS(type_id=U.ORBITALCOMMAND, tag=3, has_vespene=False), -8)
    for n in (0, 1):
        zone.our_power = NS(power=values.power_by_type(U.COMMANDCENTER) + n*values.power_by_type(U.SCV))
        assert zone.is_under_attack
        assert allocator.get_new_work(NS(type_id=U.SCV), source) is hall
    zone.assaulting_enemies = zone.known_enemy_units = [NS(tag=12, type_id=U.SCV)]
    assert allocator.get_new_work(NS(type_id=U.SCV), source) is hall
    assert allocator._gas_usable(gas)
    zone.assaulting_enemies[0].is_attacking = True
    assert allocator.get_new_work(NS(type_id=U.SCV), source) is None
    zone.assaulting_enemies[0].is_attacking = False
    zone.assaulting_enemies = [NS(tag=13, type_id=U.MARINE)]
    assert allocator.get_new_work(NS(type_id=U.SCV), source) is None
    assert not allocator._gas_usable(gas)
    zone.assaulting_enemies = zone.known_enemy_units = []
    zone.needs_evacuation = True
    assert allocator.get_new_work(NS(type_id=U.SCV), source) is None
    assert not allocator._gas_usable(gas)
