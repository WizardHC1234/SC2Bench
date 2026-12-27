import asyncio
from types import SimpleNamespace as NS

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.managers.core.roles import UnitTask
from sharpy.plans.tactics.distribute_workers import DistributeWorkers, WorkStatus
from sharpy.general.zone import Zone
from sharpy.managers.core.unit_value import UnitValue

from sc2bench_env.backends.sharpy.worker_distribution import (
    GasTarget, DynamicDistributeWorkers, worker_assignment_limits,
)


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
    allocator.ai = NS(all_enemy_units=[])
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


@pytest.mark.parametrize("worker,extractor,building", [
    (U.SCV, U.REFINERY, U.COMMANDCENTER),
    (U.PROBE, U.ASSIMILATOR, U.NEXUS),
    (U.DRONE, U.EXTRACTOR, U.HATCHERY),
])
def test_adjacent_raid_checks_new_gas_transfers_without_evicting_existing_workers(worker, extractor, building):
    allocator, hall, gas = setup_work()
    hall.type_id = building
    gas.type_id, gas.ideal_harvesters, gas.assigned_harvesters = extractor, 3, 2
    allocator.ai = NS(gas_buildings=[gas], townhalls=[])
    allocator.gas_workers_target = 3
    allocator.worker_dict[gas.tag] = [11]  # One returning worker and one inside.
    returning = NS(type_id=worker, tag=11, is_returning=True, is_carrying_vespene=True)
    remote, exposed, local = (NS(type_id=worker) for _ in range(3))
    enemy = NS(tag=42, type_id=U.SIEGETANKSIEGED, is_memory=False,
               distance_to=lambda target: 10 if target is exposed else 23)
    zone = NS(is_ours=True, is_enemys=False, is_under_attack=True, needs_evacuation=False,
              radius=20, center_location=(0, 0), known_enemy_units=[], assaulting_enemies=[enemy],
              unit_values=NS(real_range=lambda attacker, target: 15))
    home = NS(is_ours=True, is_under_attack=False, needs_evacuation=False)
    hall.zone = remote.zone = home
    allocator.zone_manager.zone_for_unit = lambda unit: getattr(unit, "zone", zone)
    allocator.generate_worker_queue()
    source, = allocator.work_queue
    assert not source.force_exit and allocator._gas_usable(gas)
    assert allocator.get_new_work(remote) is None
    assert allocator.get_new_work(exposed) is None
    assert allocator.get_new_work(returning, source) is None
    assert allocator.active_gas_workers == 2 and source.available == 1
    assert allocator.get_new_work(local) is gas
    assert allocator.active_gas_workers == 3 and source.available == 0

    # A worker released at another base must not immediately refill its old slot.
    returning.zone = home
    destination = WorkStatus(hall, 4)
    allocator.work_queue.append(destination)
    assert allocator.get_new_work(returning, source) is hall
    assert allocator.active_gas_workers == 2
    source.available = 1
    assert allocator.get_new_work(returning, destination) is None
    assert allocator.active_gas_workers == 2 and source.available == 1

    zone.needs_evacuation = True
    allocator.generate_worker_queue()
    assert allocator.work_queue[0].force_exit
    assert allocator.get_new_work(local) is None
    zone.needs_evacuation = False
    enemy.type_id, enemy.is_structure, enemy.can_attack_ground = building, True, False
    allocator.generate_worker_queue()
    assert allocator.get_new_work(returning) is gas


@pytest.mark.parametrize("worker,base", [
    (U.SCV, U.ORBITALCOMMAND), (U.PROBE, U.NEXUS), (U.DRONE, U.LAIR),
])
def test_adjacent_raid_allows_only_safe_local_mining(worker, base):
    allocator, hall, _ = setup_work()
    hall.type_id = base
    patch = object()
    local, remote = NS(type_id=worker), NS(type_id=worker)
    enemy = NS(tag=42, type_id=U.SIEGETANKSIEGED, is_memory=False, distance_to=lambda _: 23)
    zone = NS(is_ours=True, is_under_attack=True, needs_evacuation=False,
              radius=20, center_location=(0, 0), known_enemy_units=[], mineral_fields=[patch],
              unit_values=NS(real_range=lambda attacker, target: 15),
              assaulting_enemies=[enemy])
    allocator.zone_manager.zone_for_unit = lambda unit: None if unit is remote else zone
    allocator.work_queue = [WorkStatus(hall, 8)]
    assert allocator._safe_zone(hall)
    assert allocator.get_new_work(local) is hall
    assert allocator.get_new_work(remote) is None
    for exposed in (patch, local, hall):
        enemy.distance_to = lambda target: 14 if target is exposed else 23
        assert allocator.get_new_work(local) is None
    enemy.distance_to = lambda _: 23
    zone.known_enemy_units = [enemy]
    assert allocator.get_new_work(local) is None
    zone.known_enemy_units = []
    zone.needs_evacuation = True
    assert allocator.get_new_work(local) is None


@pytest.mark.parametrize("worker,base", [(U.SCV, U.COMMANDCENTER), (U.PROBE, U.NEXUS), (U.DRONE, U.HATCHERY)])
def test_transfer_ignores_only_non_threatening_outer_buildings(worker, base):
    allocator, hall, _ = setup_work()
    hall.type_id = base
    remote = NS(type_id=worker)
    structure = NS(tag=19, type_id=base, is_memory=False, is_structure=True, can_attack_ground=False,
                   distance_to=lambda _: 28.86)
    zone = NS(is_ours=True, is_under_attack=True, needs_evacuation=False,
              radius=15, center_location=(0, 0), known_enemy_units=[], mineral_fields=[object()],
              unit_values=NS(real_range=lambda attacker, target: 8), assaulting_enemies=[structure])
    allocator.zone_manager.zone_for_unit = lambda unit: None if unit is remote else zone
    allocator.work_queue = [WorkStatus(hall, 16)]
    for memory in [False, True]:
        structure.is_memory = memory
        structure.type_id = base
        assert allocator.get_new_work(remote) is hall
        for weapon in [U.BUNKER, U.PHOTONCANNON, U.SPINECRAWLER, U.PLANETARYFORTRESS]:
            structure.type_id = weapon
            assert allocator.get_new_work(remote) is None
    structure.type_id = base
    zone.known_enemy_units = [structure]
    assert allocator.get_new_work(remote) is None
    zone.known_enemy_units = []
    zone.needs_evacuation = True
    assert allocator.get_new_work(remote) is None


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


@pytest.fixture(params=[
    (U.SCV, U.ORBITALCOMMAND, U.REFINERY),
    (U.PROBE, U.NEXUS, U.ASSIMILATOR),
    (U.DRONE, U.HATCHERY, U.EXTRACTOR),
])
def distribution(request):
    kind, base, extractor = request.param
    home = NS(is_ours=True, is_enemys=False, is_under_attack=False, needs_evacuation=False)
    main = NS(is_ours=True, is_enemys=False, is_under_attack=False, needs_evacuation=False)
    hall = NS(tag=1, type_id=base, zone=home, is_ready=True, is_flying=False, has_vespene=False,
              assigned_harvesters=0, ideal_harvesters=16)
    gas = NS(tag=2, type_id=extractor, zone=main, is_ready=True, has_vespene=True,
             assigned_harvesters=0, ideal_harvesters=3)
    workers = [NS(tag=10+i, type_id=kind, zone=home, orders=[], is_idle=False,
                  is_using_ability=lambda _: False) for i in range(20)]
    ai = NS(time=415, minerals=1800, vespene=10, state=NS(game_loop=100, score=NS()),
            client=NS(game_step=10), supply_workers=len(workers))
    ai.workers, ai.townhalls, ai.gas_buildings = (Units(xs, ai) for xs in (workers, [hall], [gas]))
    act = DynamicDistributeWorkers()
    act.ai = ai
    act.zone_manager = NS(zone_for_unit=lambda unit: unit.zone)
    act.roles = NS(free_workers=ai.workers, unit_role=lambda _: UnitTask.Gathering,
                   all_from_task=lambda role: ai.workers if role == UnitTask.Gathering else Units([], ai))
    act.print = lambda *_: None
    return act, hall, gas


def run_pass(act):
    assert asyncio.run(act.execute())
    act.ai.state.game_loop += act.ai.client.game_step
    return worker_assignment_limits(act.ai)


def test_lost_gas_zone_limits_real_demand_and_recovers(distribution):
    act, hall, gas = distribution
    gas.zone.is_ours = False
    assert run_pass(act) == {gas.tag: "no_base"}
    expected = GasTarget()
    expected.update(415, 20, 0, 16, 1800, 10)
    assert act.gas_target == expected
    assert act.gas_workers_target == 0
    gas.zone.is_ours = True
    assert worker_assignment_limits(act.ai) == {}
    assert run_pass(act) == {}
    assert act.gas_workers_target == 3


def test_worker_limits_reach_both_observations_only_while_blocked(distribution):
    from sc2bench_env.backends.sharpy.state_reader import read_snapshot
    from sc2bench_env.interface.config import EpisodeConfig
    from sc2bench_env.interface.observations import render_brief_observation_text, render_observation_text
    from sc2bench_env.runtime.observation_builder import build_observation
    from sc2bench_env.runtime.task_manager import TaskManager

    act, hall, gas = distribution
    race = {U.ORBITALCOMMAND: "terran", U.NEXUS: "protoss", U.HATCHERY: "zerg"}[hall.type_id]
    ai = act.ai
    ai.state.upgrades = []
    ai.zone_manager = NS(expansion_zones=[hall.zone, gas.zone])
    ai.units = Units([], ai)
    ai.structures = Units([hall, gas], ai)
    for index, site in enumerate(ai.structures):
        site.is_structure, site.orders, site.build_progress = True, [], 1
        site.zone.center_location = NS(x=index * 30, y=0)
        site.zone.our_units = [site]
    adapter = NS(race_name=race, normalize_unit_name=lambda name: name.lower())

    def observe():
        snapshot, *_ = read_snapshot(ai, adapter)
        return build_observation(snapshot, TaskManager(race=race), EpisodeConfig(race=race)).to_dict()

    gas.zone.is_ours = False
    run_pass(act)
    blocked = observe()
    assert blocked["economy"]["vespene_worker_saturation"] == 3
    assert blocked["economy"]["worker_assignment_limits"] == [
        {"zone_id": "zone_1", "resource": "gas", "reason": "no_base"}]
    gas.zone.is_ours = True
    recovered = observe()
    assert "worker_assignment_limits" not in recovered["economy"]
    for render in (render_brief_observation_text, render_observation_text):
        assert render(blocked).count("Worker assignment limited: zone_1 gas (zone not controlled)") == 1
        assert "Worker assignment limited" not in render(recovered)
    hall.is_ready = False
    assert "Resource delivery: no completed base" in render_brief_observation_text(observe())
    hall.is_ready = True
    if race == "terran":
        hall.is_flying = True
        assert "Resource delivery: no completed base" in render_brief_observation_text(observe())
        hall.is_flying = False
    assert "Resource delivery:" not in render_brief_observation_text(observe())


def test_unstaffed_minerals_when_every_worker_is_reserved(distribution):
    act, hall, gas = distribution
    act.roles.free_workers = Units([], act.ai)
    assert run_pass(act) == {hall.tag: "no_workers"}
    act.roles.free_workers = act.ai.workers[:1]
    assert worker_assignment_limits(act.ai) == {}


def test_no_alert_for_unused_gas_capacity_or_expired_evidence(distribution):
    act, hall, gas = distribution
    gas.zone.needs_evacuation = True
    act.roles.free_workers = Units(act.ai.workers[:8], act.ai)
    assert run_pass(act) == {}
    act.roles.free_workers = act.ai.workers
    assert run_pass(act) == {gas.tag: "evacuation"}
    gas.assigned_harvesters = 3
    assert worker_assignment_limits(act.ai) == {}
    gas.assigned_harvesters = 0
    gas.has_vespene = False
    assert worker_assignment_limits(act.ai) == {}
    gas.has_vespene = True
    for loop in (0, 110, 130):
        act.ai.state.game_loop = loop
        assert worker_assignment_limits(act.ai) == {}


def test_mineral_warning_needs_a_failed_assignment(distribution):
    act, hall, gas = distribution
    act.ai.gas_buildings.clear()
    hall.zone.is_under_attack = True
    hall.zone.known_enemy_units = hall.zone.assaulting_enemies = [NS(tag=100, type_id=U.ROACH)]
    assert run_pass(act) == {}
    act.ai.workers[0].is_idle = True
    assert run_pass(act) == {hall.tag: "unsafe"}
    act.ai.workers[0].is_idle = False
    assert run_pass(act) == {}


def remote_gas_site(distribution):
    act, hall, gas = distribution
    act.ai.townhalls.clear()
    enemy = NS(tag=42, type_id=U.SIEGETANKSIEGED, is_memory=False, distance_to=lambda _: 23)
    gas.zone = NS(is_ours=True, is_enemys=False, is_under_attack=True, needs_evacuation=False,
                  radius=20, center_location=(0, 0), known_enemy_units=[], assaulting_enemies=[enemy],
                  unit_values=NS(real_range=lambda attacker, target: 15))
    return act, hall, gas


def test_remote_workers_blocked_but_local_mining_stays_available(distribution):
    act, hall, gas = remote_gas_site(distribution)
    worker = act.ai.workers[0]
    worker.is_idle = True
    assert run_pass(act) == {gas.tag: "transfer"}
    assert act.gas_workers_target == 3
    worker.zone = gas.zone
    assert worker_assignment_limits(act.ai) == {}
    assert act.get_new_work(worker) is gas


def test_no_transfer_warning_if_local_workers_fill_the_request(distribution):
    act, hall, gas = remote_gas_site(distribution)
    for i, worker in enumerate(act.ai.workers[:4]):
        worker.is_idle = True
        worker.zone = hall.zone if i == 0 else gas.zone
    assigned = []
    act.assign_to_work = lambda w, site: assigned.append((w.tag, site.tag))
    assert run_pass(act) == {}
    assert assigned == [(w.tag, gas.tag) for w in act.ai.workers[1:4]]


def test_released_defender_never_mines_an_unowned_expansion(distribution):
    act, hall, _ = distribution
    worker = act.ai.workers[0]
    orders = []
    worker.gather = lambda field: orders.append(field.tag)
    worker.stop = lambda: orders.append("stop")
    hall.position = Point2((10, 10))
    zone = hall.zone
    zone.ai = NS(townhalls=NS(exists=True, closest_to=lambda _: hall),
                 mineral_field=NS(exists=True, closest_to=lambda _: NS(tag=999)))
    zone.center_location, zone.our_townhall = hall.position, hall
    zone.mineral_fields = []
    Zone.go_mine(zone, worker)
    assert orders == ["stop"]
    zone.mineral_fields = [NS(tag=81)]
    Zone.go_mine(zone, worker)
    assert orders[-1] == 81
    zone.our_townhall = None
    Zone.go_mine(zone, worker)
    assert orders[-1] == "stop"


def test_cross_base_transfer_waits_for_a_clear_lane(distribution):
    act, hall, gas = distribution
    worker = act.ai.workers[0]
    worker.position = Point2((5, 10))
    remote = gas.zone
    gas.position = Point2((35, 10))
    raider = NS(type_id=U.ROACH, position=Point2((20, 11)), is_visible=True, can_attack=True,
                is_memory=False, is_snapshot=False, is_hallucination=False, is_ready=True)
    act.ai.all_enemy_units = [raider]
    act.unit_values = NS(real_range=lambda enemy, target: 5)
    route = [(x, 10) for x in range(5, 36)]
    act.pather = NS(map=NS(find_path=lambda *args: (route, 30)))
    act.work_queue = [WorkStatus(gas, 3)]
    act.active_gas_workers, act.gas_workers_target = 0, 3
    assert act.get_new_work(worker) is None
    assert act.work_queue[0].available == 3 and act.active_gas_workers == 0
    assert act._safe_zone(gas) and act._safe_zone(hall, worker)
    worker.zone = remote
    assert act._safe_zone(gas, worker)
    worker.zone = hall.zone
    raider.is_memory = True
    assert act._safe_zone(gas, worker)
    raider.is_memory = False
    raider.type_id, raider.is_powered = U.PHOTONCANNON, False
    assert act._safe_zone(gas, worker)
    raider.is_powered = True
    assert not act._safe_zone(gas, worker)
    raider.type_id = U.ROACH
    worker.position = Point2((5.9, 10.5))
    raider.position = Point2((3, 10.5))
    assert act._safe_zone(gas, worker)
    raider.position = Point2((9, 10.5))
    assert not act._safe_zone(gas, worker)
    raider.position = Point2((20, 21))
    assert act.get_new_work(worker) is gas
    assert act.active_gas_workers == 1
