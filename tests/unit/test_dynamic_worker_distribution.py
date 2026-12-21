from types import SimpleNamespace as NS

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sharpy.plans.tactics.distribute_workers import DistributeWorkers, WorkStatus
from sharpy.general.zone import Zone
from sharpy.managers.core.unit_value import UnitValue

from sc2bench_env.backends.sharpy.worker_distribution import GasTarget, DynamicDistributeWorkers


def step(controller, time, minerals=1800, gas=30, workers=20, capacity=9, slots=32):
    return controller.update(time, workers, capacity, slots, minerals, gas, 900, 240)


@pytest.mark.parametrize("workers,expected", [(14, 3), (16, 4), (20, 6), (22, 6)])
def test_two_gas_structures_with_balanced_stockpiles(workers, expected):
    assert step(GasTarget(), 0, workers=workers, capacity=6, slots=16,
                minerals=5000, gas=5000) == expected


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


@pytest.mark.parametrize("extractor", [U.REFINERY, U.ASSIMILATOR, U.EXTRACTOR])
def test_gas_line_checks_local_danger_not_neighboring_fight(extractor):
    allocator, hall, gas = setup_work()
    gas.type_id = extractor
    enemy = NS(tag=42, type_id=U.ROACH, is_memory=False,
               distance_to=lambda target: 22 if target is gas else 28)
    zone = NS(is_ours=True, is_under_attack=True, needs_evacuation=False,
              radius=20, center_location=(0, 0), known_enemy_units=[],
              unit_values=NS(real_range=lambda attacker, target: 6),
              assaulting_enemies=[enemy])
    allocator.zone_manager.zone_for_unit = lambda unit: zone
    assert allocator._gas_usable(gas)
    assert not allocator._safe_zone(hall)
    zone.needs_evacuation = True
    assert not allocator._gas_usable(gas)
    zone.needs_evacuation = False
    zone.known_enemy_units = [enemy]
    assert not allocator._gas_usable(gas)
    zone.known_enemy_units = []
    enemy.distance_to = lambda target: 7 if target is gas else 21
    assert not allocator._gas_usable(gas)


@pytest.mark.parametrize("worker,base,extractor", [
    (U.SCV, U.ORBITALCOMMAND, U.REFINERY),
    (U.PROBE, U.NEXUS, U.ASSIMILATOR),
    (U.DRONE, U.HATCHERY, U.EXTRACTOR),
])
def test_distant_enemy_memory_does_not_strand_miners(worker, base, extractor):
    allocator, hall, gas = setup_work()
    hall.type_id, gas.type_id = base, extractor
    sighting = NS(tag=7, type_id=U.MARAUDER, is_memory=True, is_structure=False,
                  is_burrowed=False, distance_to=lambda _: 21)
    zone = NS(is_ours=True, is_under_attack=True, needs_evacuation=False, radius=15,
              center_location=(0, 0), assaulting_enemies=[sighting], known_enemy_units=[])
    allocator.zone_manager.zone_for_unit = lambda unit: zone
    allocator.gas_workers_target = allocator.active_gas_workers
    assert allocator.get_new_work(NS(type_id=worker)) is hall
    assert allocator._gas_usable(gas)
    for flag, value in [('is_memory', False), ('is_burrowed', True), ('is_structure', True),
                        ('distance_to', lambda _: 8)]:
        original = getattr(sighting, flag)
        setattr(sighting, flag, value)
        assert allocator.get_new_work(NS(type_id=worker)) is None
        setattr(sighting, flag, original)
    zone.needs_evacuation = True
    assert allocator.get_new_work(NS(type_id=worker)) is None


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


@pytest.mark.parametrize("kind,gas_kind", [
    (U.SCV, U.REFINERY), (U.PROBE, U.ASSIMILATOR), (U.DRONE, U.EXTRACTOR),
])
def test_gas_budget_is_stable_while_workers_enter_and_leave_gas(kind, gas_kind):
    allocator = DynamicDistributeWorkers()
    gas = [NS(tag=t, type_id=gas_kind, is_ready=True, assigned_harvesters=2) for t in range(4)]
    mineral = NS(type_id=kind, is_gathering=True, order_target=10, is_returning=False)
    returning = NS(type_id=kind, is_gathering=False, is_returning=True, is_carrying_vespene=True)
    for inside in range(5):
        workers = [mineral] * 11 + [returning] * 4 + [
            NS(type_id=kind, is_gathering=True, order_target=t, is_returning=False)
            for t in range(inside, 4)]
        allocator.ai = NS(workers=workers, gas_buildings=gas, supply_workers=19)
        # One visible worker belongs to a different task.
        allocator.roles = NS(free_workers=NS(amount=len(workers) - 1))
        assert allocator._available_worker_count() == 18
        allocator.ai.supply_workers += 2  # two passengers, not mining
        assert allocator._available_worker_count() == 18


def test_evacuated_unstaffed_site_does_not_block_another_source(monkeypatch):
    allocator, hall, gas = setup_work()
    gas.is_ready = False
    monkeypatch.setattr(DistributeWorkers, "generate_worker_queue", lambda self: None)
    allocator.generate_worker_queue()
    assert [s.unit for s in allocator.work_queue] == [hall]
    status = WorkStatus(gas, 0)
    allocator.work_queue.append(status)
    allocator.worker_dict[gas.tag] = [42]
    allocator.generate_worker_queue()
    assert status in allocator.work_queue and status.force_exit


def test_filling_last_gas_slot_does_not_transfer_between_mineral_lines():
    allocator, hall, gas = setup_work()
    source = allocator.work_queue[0]
    allocator.work_queue[1].available = 1
    other = NS(tag=3, type_id=U.COMMANDCENTER, is_ready=True, has_vespene=False)
    allocator.work_queue.append(WorkStatus(other, 16))
    assert allocator.get_new_work(NS(type_id=U.SCV), source) is gas
    assert allocator.get_new_work(NS(type_id=U.SCV)) is other
