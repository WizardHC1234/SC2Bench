"""New siege deployment must preserve the mobile gun in close weapon contact."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, MoveType, NoAction
from sharpy.combat.terran.micro_tanks import MicroTanks
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.backends.sharpy.micro import MicroDefendTanks, MissionMicroRules
from tests.unit.test_combat_execution import UnitStub, mission


PATHS = ("normal", "station", "approaching_station")


@pytest.mark.parametrize("worker", [U.SCV, U.PROBE, U.DRONE])
def test_assault_tank_keeps_mobile_gun_after_workers_leave_during_siege(worker):
    enemy = soldier(2, worker, (21, 10), ground_range=.1)
    micro, tank, command = scene(enemies=[enemy])
    micro.rules.immediate_attack_siege = True

    def decide(time, enemies):
        micro.ai.time = time
        micro.enemies_near_by = Units(enemies, micro.ai)
        return micro.unit_solve_combat(tank, command).ability

    assert decide(10, [enemy]) == A.SIEGEMODE_SIEGEMODE
    tank.type_id = U.SIEGETANKSIEGED
    assert decide(13, []) == A.UNSIEGE_UNSIEGE
    tank.type_id = U.SIEGETANK
    assert decide(16, [enemy]) is None
    tank.position = Point2((13, 10))
    assert decide(17, [enemy]) is None
    assert decide(18, [enemy, soldier(3, position=(23, 10))]) == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("change", ["defend", "expired", "fired", "retreat"])
def test_worker_contact_does_not_override_tank_mission(change):
    enemy = soldier(2, U.SCV, (21, 10), ground_range=.1)
    micro, tank, command = scene(enemies=[enemy])
    micro.rules.immediate_attack_siege = True
    status = micro.get_siege_status(tank)
    status.empty_site, status.empty_time = tank.position, micro.ai.time
    if change == "defend":
        micro.rules.defense_goal = tank.position
    elif change == "expired":
        micro.ai.time += 13
    elif change == "fired":
        tank.type_id, tank.weapon_cooldown = U.SIEGETANKSIEGED, 12
        micro.unit_solve_combat(tank, command)
        tank.type_id, tank.weapon_cooldown = U.SIEGETANK, 0
    else:
        tank.type_id = U.SIEGETANKSIEGED
        micro.move_type = MoveType.PanicRetreat
        micro.enemies_near_by = Units([], micro.ai)
        assert micro.unit_solve_combat(tank, command).ability == A.UNSIEGE_UNSIEGE
        return
    assert micro.unit_solve_combat(tank, command).ability == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("change", ["flicker", "mobile_shot", "moved", "stationary_target", "fired", "expired"])
def test_assault_tank_reacquiring_contact_after_empty_deployments(change):
    enemy = soldier(2, position=(21, 10))
    micro, tank, command = scene(enemies=[enemy])
    micro.rules.immediate_attack_siege = True

    def decide(time, form, seen):
        micro.ai.time = time
        tank.type_id = form
        micro.enemies_near_by = Units([enemy] if seen else [], micro.ai)
        return micro.unit_solve_combat(tank, command).ability

    for t in (10, 16):
        assert decide(t, U.SIEGETANK, True) == A.SIEGEMODE_SIEGEMODE
        tank.weapon_cooldown = 10 if change == "fired" else 0
        assert decide(t + 3, U.SIEGETANKSIEGED, False) == A.UNSIEGE_UNSIEGE
        tank.weapon_cooldown = 0
    if change == "moved":
        tank.position = Point2((13, 10))
    if change == "stationary_target":
        enemy.movement_speed = 0
    if change == "mobile_shot":
        # A mobile shot on the way forward did not make either siege successful.
        tank.weapon_cooldown = 5
    if change in {"flicker", "mobile_shot"}:
        assert decide(22, U.SIEGETANK, True) is None
        tank.weapon_cooldown = 0
        assert decide(22.5, U.SIEGETANK, False) is None
        assert decide(23, U.SIEGETANK, True) is None
        assert decide(24, U.SIEGETANK, True) == A.SIEGEMODE_SIEGEMODE
    else:
        assert decide(32 if change == "expired" else 22, U.SIEGETANK, True) == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("scenario", ["reappears", "lost", "retreat", "new_order", "distant", "air", "quiet"])
def test_first_shot_wait_only_during_nearby_ground_exchange(scenario):
    enemy = soldier(2, position=(21, 10))
    micro, tank, command = scene(enemies=[enemy])
    micro.rules.immediate_attack_siege = True
    ally = soldier(3, position=(28 if scenario == "distant" else 17, 10),
                   weapon_cooldown=0 if scenario == "quiet" else 5)
    ally.is_flying = scenario == "air"
    micro.rules.mission_units = (tank, ally)
    assert micro.unit_solve_combat(tank, command).ability == A.SIEGEMODE_SIEGEMODE
    tank.type_id = U.SIEGETANKSIEGED
    micro.ai.time = 13.5
    micro.enemies_near_by = Units([], micro.ai)
    if scenario in ("distant", "air", "quiet"):
        assert micro.unit_solve_combat(tank, command).ability == A.UNSIEGE_UNSIEGE
        return
    assert isinstance(micro.unit_solve_combat(tank, command), NoAction)
    micro.ai.time += .45
    if scenario == "reappears":
        micro.enemies_near_by = Units([enemy], micro.ai)
        assert isinstance(micro.unit_solve_combat(tank, command), NoAction)
        micro.enemies_near_by = Units([], micro.ai)
    elif scenario == "lost":
        assert isinstance(micro.unit_solve_combat(tank, command), NoAction)
        micro.ai.time += .9
    elif scenario == "retreat":
        micro.move_type = MoveType.PanicRetreat
    else:
        micro.rules.immediate_attack_siege = False
    assert micro.unit_solve_combat(tank, command).ability == A.UNSIEGE_UNSIEGE


def soldier(tag, kind=U.MARINE, position=(16, 10), **changes):
    # Current retail weapon ranges; radius is included by the real UnitValue.
    tank = kind in {U.SIEGETANK, U.SIEGETANKSIEGED}
    defaults = dict(
        radius=.875 if tank else .375,
        ground_range=13 if kind == U.SIEGETANKSIEGED else 7 if tank else 5,
        air_range=0 if tank else 5,
        movement_speed=0 if kind == U.SIEGETANKSIEGED else 2.25,
        health=175 if tank else 45, health_max=175 if tank else 45,
        shield=0, shield_max=0, shield_health_percentage=1,
        can_be_attacked=True, is_mine=tag == 1, weapon_cooldown=0, orders=[],
        has_buff=lambda _: False,
        calculate_damage_vs_target=lambda _: (15, 1, 1),
    )
    defaults.update(changes)
    return UnitStub(tag, kind, position=position, **defaults)


def scene(path="normal", *, cooldown=0, enemies=None):
    tank = soldier(1, U.SIEGETANK, (10, 10), weapon_cooldown=cooldown)
    enemies = [soldier(2)] if enemies is None else enemies
    micro = MicroTanks() if path == "normal" else MicroDefendTanks()
    micro.ai = NS(time=10., realtime=False, all_enemy_units=enemies,
                  _distance_units_to_pos=lambda units, point:
                  [item.distance_to(point) for item in units])
    micro.client = NS(game_step=10)
    micro.unit_values = UnitValue()
    micro.unit_values.ai = micro.ai
    micro.move_type = MoveType.Assault
    micro.zone_manager = NS(expansion_zones=[NS(ramp=NS(bottom_center=Point2((100, 100))))])
    micro.rules = MissionMicroRules()
    micro.rules.load_default_methods()
    micro.rules.hold_position = path != "normal"
    micro.rules.return_point = Point2((10, 10)) if path == "station" else Point2((50, 50))
    micro.rules.station_before_deploy = path == "approaching_station"
    micro.enemies_near_by = Units(enemies, micro.ai)
    micro.cache = NS(enemy_in_range=lambda position, radius:
                     micro.enemies_near_by.closer_than(radius, position))
    local = micro._local_ground_enemies(tank)
    closest = local.closest_to(tank) if local else None
    micro.closest_units = {tank.tag: closest}
    micro.closest_group = NS(center=closest.position) if closest else None
    micro.cyclone_dodge = False
    micro.pather = NS(find_low_inside_ground=lambda start, enemy, reach:
                      start.towards(enemy, -reach))
    command = Action(Point2((50, 50)), True)
    return micro, tank, command


def after_stagger(micro, tank, command):
    first = micro.unit_solve_combat(tank, command)
    if first.ability == A.SIEGEMODE_SIEGEMODE:
        return first
    micro.ai.time += micro.get_siege_status(tank).delay * .25 + .01
    return micro.unit_solve_combat(tank, command)


@pytest.mark.parametrize("change", ["expires", "retreat", "renewed", "different_task"])
def test_auto_defense_flicker_does_not_lock_tank_in_place(change):
    micro, tank, command = scene(enemies=[soldier(2, position=(20, 10))])
    micro.rules.defense_goal = Point2((32, 10))
    tank.type_id = U.SIEGETANKSIEGED
    assert isinstance(micro.unit_solve_combat(tank, command), NoAction)
    enemies = micro.enemies_near_by
    micro.enemies_near_by = Units([], micro.ai)
    micro.ai.time += .6
    assert isinstance(micro.unit_solve_combat(tank, command), NoAction)
    if change == "expires":
        micro.ai.time += 4
    elif change == "retreat":
        micro.move_type = MoveType.DefensiveRetreat
    elif change == "different_task":
        micro.rules.defense_goal = None
    else:
        micro.enemies_near_by = enemies
        assert isinstance(micro.unit_solve_combat(tank, command), NoAction)
        return
    assert micro.unit_solve_combat(tank, command).ability == A.UNSIEGE_UNSIEGE


@pytest.mark.parametrize("path", ["normal", "approaching_station"])
def test_firing_tank_can_reacquire_a_contact_during_reload(path):
    micro, tank, command = scene(path, cooldown=32, enemies=[])
    tank.type_id = U.SIEGETANKSIEGED
    rules = micro.rules
    rules.immediate_attack_siege = path == "normal"

    def step():
        return rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)

    assert isinstance(step(), NoAction)
    micro.enemies_near_by = Units([soldier(2, position=(21, 10))], micro.ai)
    tank.weapon_cooldown = 0
    assert isinstance(step(), NoAction)
    micro.enemies_near_by = Units([], micro.ai)
    assert step().ability == A.UNSIEGE_UNSIEGE


@pytest.mark.parametrize("move", [MoveType.Assault, MoveType.ReGroup,
                                  MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_reload_never_holds_a_tank_on_relocation_or_retreat(move):
    micro, tank, command = scene(cooldown=32, enemies=[])
    tank.type_id = U.SIEGETANKSIEGED
    # Clear and emergency movement use Assault without the attack/hold flags.
    micro.move_type = move
    micro.rules.hold_position = move != MoveType.Assault
    result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert result.ability == A.UNSIEGE_UNSIEGE


@pytest.mark.parametrize("formation", ["legacy", "roles"])
@pytest.mark.parametrize("style, phase, distance, immediate", [
    ("attack", "fight", 7.8, True),
    ("attack", "fight", 6.3, True),
    ("attack", "fight", 6.0, False),  # mutual weapon contact
    ("attack", "fight", 13.1, False),
    ("attack", "transit", 7.8, False),
    ("clear", "fight", 7.8, False),
    ("defend", "fight", 7.8, False),
])
def test_first_siege_order_during_mission(formation, style, phase, distance, immediate):
    enemy = soldier(2, position=(10 + distance, 10))
    micro, tank, command = scene(enemies=[enemy])
    act = mission(style, own=[tank], enemies=[enemy])
    act.phase = phase
    act._micro_started = True
    act._micro_rules = micro.rules
    micro.rules.terran_formation = formation
    actions = []

    def execute(target, move_type, rules):
        micro.rules = rules
        micro.move_type = move_type
        actions.append(micro.unit_solve_combat(tank, command).ability)

    act.combat = NS(add_unit=lambda u: None, execute=execute)
    asyncio.run(act._drive_combat(act.ai.units, command.target, MoveType.Assault))
    assert len(actions) == 1
    assert (actions[0] == A.SIEGEMODE_SIEGEMODE) is immediate
    assert not getattr(act._micro_rules, "immediate_attack_siege", False)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("cooldown", [0, 6, 12, 30])
def test_mutual_mobile_weapon_contact_keeps_firing_or_cooldown_micro(path, cooldown):
    micro, tank, command = scene(path, cooldown=cooldown)
    enemy = micro.enemies_near_by[0]
    result = after_stagger(micro, tank, command)
    assert result.ability is None
    # The actual Sharpy readiness function allows 11.5 loops at game_step=10.
    # This guard therefore does not mistake that predicate for a CD0 shot.
    if cooldown <= 11.5:
        assert result.is_attack and result.target is enemy
    else:
        assert not result.is_attack and result.position.x < tank.position.x
    assert micro.get_siege_status(tank).requested_status is None


@pytest.mark.parametrize("path", PATHS)
def test_ready_mobile_tank_shoots_reachable_threat_instead_of_chasing_distant_tank(path):
    near = soldier(2)
    distant = soldier(3, U.SIEGETANKSIEGED, (19.7, 10), health=1,
                       shield_health_percentage=.01)
    micro, tank, command = scene(path, enemies=[near, distant])
    tank.orders = [NS(ability=NS(id=A.ATTACK), target=distant.tag)]
    result = after_stagger(micro, tank, command)
    assert result.is_attack and result.target is near and result.ability is None


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("distance", [10, 11, 12.9])
@pytest.mark.parametrize("cooldown", [0, 30])
def test_distant_deployed_tank_still_allows_counterbattery_siege(path, distance, cooldown):
    enemy = soldier(2, U.SIEGETANKSIEGED, (10 + distance, 10))
    micro, tank, command = scene(path, cooldown=cooldown, enemies=[enemy])
    assert tank.distance_to(enemy) <= micro.unit_values.real_range(enemy, tank)
    assert tank.distance_to(enemy) > micro.unit_values.real_range(tank, enemy)
    assert after_stagger(micro, tank, command).ability == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("distance, deploy", [(6.25, False), (6.26, True), (8.25, True)])
def test_enemy_current_weapon_range_includes_both_radii(path, distance, deploy):
    enemy = soldier(2, position=(10 + distance, 10))
    micro, tank, command = scene(path, enemies=[enemy])
    assert micro.unit_values.real_range(enemy, tank) == 6.25
    result = after_stagger(micro, tank, command)
    assert (result.ability == A.SIEGEMODE_SIEGEMODE) is deploy


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("distance, deploy", [(8.75, False), (8.76, True)])
def test_mobile_tank_threat_uses_current_mobile_range_with_both_radii(path, distance, deploy):
    enemy = soldier(2, U.SIEGETANK, (10 + distance, 10))
    micro, tank, command = scene(path, enemies=[enemy])
    assert micro.unit_values.real_range(tank, enemy) == 8.75
    result = after_stagger(micro, tank, command)
    assert (result.ability == A.SIEGEMODE_SIEGEMODE) is deploy


@pytest.mark.parametrize("path", PATHS)
def test_mobile_enemy_fire_beyond_our_current_gun_does_not_block_needed_siege(path):
    # A Thermal Lance Colossus reaches us while the mobile tank cannot reply.
    enemy = soldier(2, U.COLOSSUS, (19.5, 10), ground_range=9, air_range=0, radius=1)
    micro, tank, command = scene(path, enemies=[enemy])
    micro.ai.time = 400  # Sharpy's enemy Thermal Lance range assumption.
    assert tank.distance_to(enemy) <= micro.unit_values.real_range(enemy, tank)
    assert tank.distance_to(enemy) > micro.unit_values.real_range(tank, enemy)
    assert after_stagger(micro, tank, command).ability == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("flags", [
    {"is_visible": False}, {"is_memory": True}, {"is_snapshot": True},
    {"is_hallucination": True}, {"can_be_attacked": False}, {"flying": True},
])
def test_unseen_invalid_or_air_threat_does_not_block_another_siege_target(path, flags):
    ignored = soldier(2, **flags)
    distant = soldier(3, U.SIEGETANKSIEGED, (21, 10))
    micro, tank, command = scene(path, enemies=[ignored, distant])
    assert after_stagger(micro, tank, command).ability == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind, flags", [
    (U.DISRUPTOR, {"ground_range": 0, "air_range": 0, "can_attack": False}),
    (U.MARINE, {"ground_range": 0, "air_range": 5, "can_attack": True}),
    (U.SIEGETANKSIEGED, {}),
])
def test_spell_only_air_only_and_stationary_targets_do_not_veto_deployment(path, kind, flags):
    enemy = soldier(2, kind, **flags)
    micro, tank, command = scene(path, enemies=[enemy])
    if kind == U.DISRUPTOR:
        assert micro.unit_values.can_shoot_ground(enemy)  # Sharpy's spell reach.
        assert not enemy.can_attack
    assert after_stagger(micro, tank, command).ability == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("path", PATHS)
def test_close_threat_clears_unissued_siege_and_deployment_resumes_after_contact(path):
    micro, tank, command = scene(path, cooldown=30)
    status = micro.get_siege_status(tank)
    status.requested_status = A.SIEGEMODE_SIEGEMODE
    status.requested_time = 1
    assert micro.unit_solve_combat(tank, command).ability is None
    assert status.requested_status is None
    micro.enemies_near_by[0].position = Point2((20, 10))
    assert after_stagger(micro, tank, command).ability == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("ability", [A.SIEGEMODE_SIEGEMODE, A.UNSIEGE_UNSIEGE])
def test_native_pending_transform_is_never_cancelled_by_close_contact(path, ability):
    micro, tank, command = scene(path)
    tank.orders = [NS(ability=NS(id=ability))]
    micro.cache.enemy_in_range = lambda *_: (_ for _ in ()).throw(AssertionError("pending transform queried"))
    assert isinstance(micro.unit_solve_combat(tank, command), NoAction)


@pytest.mark.parametrize("path", PATHS)
def test_already_sieged_tank_stays_deployed_during_close_mobile_contact(path):
    micro, tank, command = scene(path)
    tank.type_id = U.SIEGETANKSIEGED
    tank.ground_range = 13
    assert isinstance(micro.unit_solve_combat(tank, command), NoAction)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("retreat", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_retreat_still_unsieges_despite_mutual_mobile_weapon_contact(path, retreat):
    micro, tank, command = scene(path)
    micro.move_type = retreat
    tank.type_id = U.SIEGETANKSIEGED
    first = micro.unit_solve_combat(tank, command)
    assert isinstance(first, NoAction)
    micro.ai.time += micro.get_siege_status(tank).delay + .01
    assert micro.unit_solve_combat(tank, command).ability == A.UNSIEGE_UNSIEGE


@pytest.mark.parametrize("method", ["move", "zone"])
def test_ordered_withdrawal_starts_unsieging_on_first_control_tick(method):
    enemy = soldier(2, position=(21, 10))
    micro, tank, _ = scene("station", cooldown=26, enemies=[enemy])
    # A gun at the ramp can have less time to live than the normal stagger.
    tank.tag, tank.type_id, tank.health = 5, U.SIEGETANKSIEGED, 37
    act = mission("defend", own=[tank], enemies=[enemy])
    act._micro_rules, act._micro_started = micro.rules, True
    act.update_order("defend", "zone_0", True, 1, retreat_method=method)
    actions = []

    def execute(target, move_type, rules):
        micro.move_type = move_type
        actions.append(rules.solve_unit_action(
            micro, tank, Action(target, False), micro.unit_solve_combat))

    act.combat = NS(add_unit=lambda u: None, execute=execute)
    act._home_point = lambda: Point2((35, 35))
    act._run_withdraw(act.ai.units, act._home_point() if method == "zone" else None)
    assert actions[0].ability == A.UNSIEGE_UNSIEGE
    tank.orders = [NS(ability=NS(id=A.UNSIEGE_UNSIEGE))]
    micro.ai.time += .45
    act._run_withdraw(act.ai.units)
    assert isinstance(actions[-1], NoAction)
