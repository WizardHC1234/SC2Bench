"""A Battlecruiser may pause for real repair, never merely for a nearby SCV."""
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import UnitOrder
from sc2.units import Units
from sharpy.combat import Action, MoveType, NoAction
from sharpy.combat.micro_rules import MicroRules
from sharpy.combat.terran.micro_battlecruisers import MicroBattleCruisers
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.backends.sharpy.terran_micro import MicroBattlecruiserSafe
from tests.unit.test_combat_execution import UnitStub


CONTROLLERS = (MicroBattleCruisers, MicroBattlecruiserSafe)


def order(ability, target):
    return UnitOrder(NS(id=ability, exact_id=ability), target)


def scene(controller=MicroBattlecruiserSafe, *, worker_orders=(), jump_ready=False):
    bc = UnitStub(1, U.BATTLECRUISER, position=(10, 10), flying=True,
                  health=400, health_max=550, health_percentage=400 / 550,
                  shield=0, shield_max=0, radius=1.25, ground_range=6, air_range=6,
                  weapon_cooldown=0, orders=[])
    worker = UnitStub(2, U.SCV, position=(11, 10), orders=list(worker_orders))
    micro = controller()
    micro.ai = NS(time=0., realtime=False, start_location=Point2((0, 0)),
                  state=NS(game_loop=0), minerals=500, vespene=500)
    micro.ai._distance_units_to_pos = lambda units, point: [u.distance_to(point) for u in units]
    micro.client = NS(game_step=10)
    micro.ai.units = Units([bc, worker], micro.ai)
    micro.cd_manager = NS(is_ready=lambda tag, ability:
                          jump_ready and ability == A.EFFECT_TACTICALJUMP,
                          used_ability=lambda *_: None)
    micro.unit_values = UnitValue()
    micro.knowledge = NS(unit_cache=NS(own=lambda kind:
                         Units([worker] if kind == worker.type_id else [], micro.ai)))
    micro.cache = NS(enemy_in_range=lambda *_: Units([], micro.ai))
    micro.rules = MicroRules()
    micro.rules.load_default_methods()
    micro.enemies_near_by = Units([], micro.ai)
    micro.closest_group, micro.closest_units = None, {}
    micro.engaged_power = NS(air_power=0)
    micro.zone_manager = NS(our_zones_with_minerals=[NS(behind_mineral_position_center=Point2((0, 0)))])
    micro.cyclone_dodge = False
    micro.move_type = MoveType.Assault
    command = Action(Point2((80, 10)), True)
    return micro, bc, worker, command


def solve(micro, bc, command, *, loop=0, health=None):
    micro.ai.state.game_loop = loop
    micro.ai.time = loop / 22.4
    if health is not None:
        bc.health, bc.health_percentage = health, health / bc.health_max
    return micro.unit_solve_combat(bc, command)


@pytest.mark.parametrize("controller", CONTROLLERS)
@pytest.mark.parametrize("worker_orders", [
    [],
    [order(A.HARVEST_GATHER_SCV, 20)],
    [order(A.MOVE_MOVE, Point2((80, 10)))],
    [order(A.EFFECT_REPAIR, 99)],
    [order(A.HARVEST_GATHER_SCV, 20), order(A.EFFECT_REPAIR, 1)],
])
def test_nearby_worker_without_repair_for_this_bc_does_not_stop_the_attack(controller, worker_orders):
    micro, bc, _, command = scene(controller, worker_orders=worker_orders)
    result = solve(micro, bc, command)
    assert result.is_attack and result.position == command.position
    assert result.ability is None


@pytest.mark.parametrize("controller", CONTROLLERS)
@pytest.mark.parametrize("ability", [A.EFFECT_REPAIR, A.EFFECT_REPAIR_SCV])
def test_observed_repair_for_this_bc_can_pause_it_while_health_improves(controller, ability):
    micro, bc, _, command = scene(controller, worker_orders=[order(ability, 1)])
    first = solve(micro, bc, command)
    assert not first.is_attack and first.position == bc.position
    for loop, health in [(10, 405), (20, 410), (30, 415)]:
        result = solve(micro, bc, command, loop=loop, health=health)
        assert not result.is_attack and result.position == bc.position
    recovered = solve(micro, bc, command, loop=40, health=500)
    assert recovered.is_attack and recovered.position == command.position


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_repair_order_with_no_health_progress_does_not_hold_forever(controller):
    micro, bc, _, command = scene(controller, worker_orders=[order(A.EFFECT_REPAIR, 1)])
    assert solve(micro, bc, command).position == bc.position
    # Allow startup through two ordinary controller observations, then a
    # failed repair must stop postponing an otherwise valid attack command.
    solve(micro, bc, command, loop=10)
    solve(micro, bc, command, loop=20)
    result = solve(micro, bc, command, loop=30)
    assert result.is_attack and result.position == command.position
    later = solve(micro, bc, command, loop=40)
    assert later.is_attack and later.position == command.position


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_interrupted_repair_resumes_attack_immediately(controller):
    micro, bc, worker, command = scene(controller, worker_orders=[order(A.EFFECT_REPAIR, 1)])
    assert solve(micro, bc, command).position == bc.position
    worker.orders = [order(A.HARVEST_GATHER_SCV, 20)]
    result = solve(micro, bc, command, loop=10)
    assert result.is_attack and result.position == command.position


@pytest.mark.parametrize("controller", CONTROLLERS)
def test_worker_repairing_this_bc_from_far_away_does_not_freeze_it(controller):
    micro, bc, worker, command = scene(controller, worker_orders=[order(A.EFFECT_REPAIR, 1)])
    worker.position = Point2((30, 10))
    result = solve(micro, bc, command)
    assert result.is_attack and result.position == command.position


@pytest.mark.parametrize("controller", CONTROLLERS)
@pytest.mark.parametrize("ability", [A.EFFECT_REPAIR_MULE, A.EFFECT_REPAIR])
def test_mule_native_or_remapped_repair_for_this_bc_is_recognized(controller, ability):
    micro, bc, worker, command = scene(controller, worker_orders=[order(ability, 1)])
    worker.type_id = U.MULE
    worker.orders[0].ability.exact_id = A.EFFECT_REPAIR_MULE
    first = solve(micro, bc, command)
    assert not first.is_attack and first.position == bc.position
    result = solve(micro, bc, command, loop=10, health=405)
    assert not result.is_attack and result.position == bc.position


@pytest.mark.parametrize("step", [1, 4, 10, 20])
def test_no_progress_grace_uses_controller_sampling_intervals(step):
    micro, bc, _, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)])
    micro.client.game_step = step
    assert solve(micro, bc, command).position == bc.position
    assert solve(micro, bc, command, loop=step).position == bc.position
    result = solve(micro, bc, command, loop=3 * step)
    assert result.is_attack and result.position == command.position


def test_genuine_health_progress_can_resume_after_a_stalled_repair():
    micro, bc, _, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)])
    assert solve(micro, bc, command).position == bc.position
    assert solve(micro, bc, command, loop=30).is_attack
    result = solve(micro, bc, command, loop=40, health=405)
    assert not result.is_attack and result.position == bc.position


def test_lost_order_and_health_recovery_clear_the_previous_wait():
    micro, bc, worker, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)])
    solve(micro, bc, command)
    assert solve(micro, bc, command, loop=30).is_attack
    worker.orders = []
    assert solve(micro, bc, command, loop=40).is_attack
    worker.orders = [order(A.EFFECT_REPAIR, 1)]
    assert solve(micro, bc, command, loop=50).position == bc.position
    assert solve(micro, bc, command, loop=60, health=500).is_attack
    assert solve(micro, bc, command, loop=100, health=400).position == bc.position


def test_split_group_updates_do_not_restart_a_live_bcs_stalled_wait():
    micro, bc, _, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)])
    solve(micro, bc, command)
    micro.group_solve_combat(Units([], micro.ai), command)
    assert solve(micro, bc, command, loop=30).is_attack


def test_dead_bc_wait_state_is_pruned_from_the_shared_micro():
    micro, bc, worker, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)])
    solve(micro, bc, command)
    assert bc.tag in micro._repair_progress
    micro.ai.units = Units([worker], micro.ai)
    micro.group_solve_combat(Units([], micro.ai), command)
    assert not micro._repair_progress


def test_restored_earlier_game_loop_does_not_inherit_a_future_grace_deadline():
    micro, bc, _, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)])
    solve(micro, bc, command, loop=100)
    assert solve(micro, bc, command, loop=110, health=405).position == bc.position
    solve(micro, bc, command, loop=0, health=400)
    assert solve(micro, bc, command, loop=30).is_attack


@pytest.mark.parametrize("ability", [A.EFFECT_TACTICALJUMP, A.YAMATO_YAMATOGUN])
def test_safe_bc_preserves_an_observed_spell_channel_during_repair(ability):
    micro, bc, _, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)])
    bc.orders = [order(ability, Point2((0, 0)))]
    assert isinstance(solve(micro, bc, command), NoAction)


def test_critical_bc_keeps_emergency_jump_priority_over_repair_wait():
    micro, bc, _, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)], jump_ready=True)
    result = solve(micro, bc, command, health=100)
    assert result.ability == A.EFFECT_TACTICALJUMP
    assert result.position == micro.ai.start_location


@pytest.mark.parametrize("retreat", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_explicit_retreat_does_not_wait_for_repairs(retreat):
    micro, bc, _, command = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)])
    micro.move_type = retreat
    result = solve(micro, bc, command)
    assert not result.is_attack and result.position == command.position
