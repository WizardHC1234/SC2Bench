"""Ready ordinary weapons fire locally before pursuing a preferred enemy."""
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, MoveType
from sharpy.combat.default_micro_methods import DefaultMicroMethods
from sharpy.combat.generic_micro import CombatModel, GenericMicro
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from tests.unit.test_combat_execution import UnitStub


def actor(kind=U.MARINE, tag=1, point=(0, 0)):
    weapon, radius, health = {
        U.MARINE: (5, .375, 45),
        U.MARAUDER: (6, .5625, 125),
        U.SIEGETANK: (7, .875, 175),
        U.SIEGETANKSIEGED: (13, .875, 175),
    }[kind]
    return UnitStub(
        tag, kind, position=point, ground_range=weapon,
        air_range=5 if kind == U.MARINE else 0, radius=radius,
        health=health, health_max=health, shield=0, shield_max=0,
        weapon_cooldown=0, shield_health_percentage=1, orders=[],
        has_buff=lambda _: False, can_be_attacked=True,
        calculate_damage_vs_target=lambda _: (6, 0, 0),
    )


def setup(own, enemies, model=CombatModel.StalkerToStalker):
    micro = GenericMicro()
    micro.cyclone_dodge = False
    micro.unit_values = UnitValue()
    micro.ai = NS(
        time=0, realtime=False, enemy_units=list(enemies), enemy_structures=[],
        in_pathing_grid=lambda _: True,
        _distance_units_to_pos=lambda units, position: [
            member.distance_to(position) for member in units],
    )
    micro.enemies_near_by = Units(enemies, micro.ai)
    micro.cache = NS(enemy_in_range=lambda point, distance:
        Units([enemy for enemy in enemies if enemy.distance_to(point) < distance], micro.ai))
    micro.closest_units = {own.tag: min(enemies, key=own.distance_to)}
    micro.closest_group = NS(center=enemies[0].position)
    micro.group = NS(units=[own])
    micro.model = model
    micro.ready_to_shoot = lambda _: True
    micro.rules = NS(focus_fire_func=DefaultMicroMethods.focus_fire)
    return micro


@pytest.mark.parametrize("kind", [U.MARINE, U.MARAUDER, U.SIEGETANK])
@pytest.mark.parametrize("bias", ["hurt_high_power", "priority", "previous_target"])
def test_focus_fire_uses_in_range_enemy_before_a_preferred_chase(kind, bias):
    own = actor(kind)
    near = actor(tag=2, point=(4, 0))
    far = actor(U.SIEGETANKSIEGED, 3)
    distance = UnitValue().real_range(own, far) + .25
    far.position = Point2((distance, 0))
    micro = setup(own, [near, far])
    priority = None
    if bias == "previous_target":
        own.orders = [NS(target=far.tag)]
    else:
        near.shield_health_percentage = .9
        far.shield_health_percentage = .5
        if bias == "priority":
            priority = {U.MARINE: 1, U.SIEGETANKSIEGED: 100}
    result = DefaultMicroMethods.focus_fire(
        micro, own, Action(Point2((30, 0)), True), priority,
    )
    assert result.target is near
    assert micro.focus_fired == {near.tag: 6}


def test_focus_fire_retains_chase_when_no_legal_enemy_is_in_range():
    own = actor()
    far = actor(U.SIEGETANKSIEGED, 3, (6.5, 0))
    micro = setup(own, [far])
    result = DefaultMicroMethods.focus_fire(
        micro, own, Action(Point2((30, 0)), True), None,
    )
    assert result.target is far


@pytest.mark.parametrize("formation", ["legacy", "roles"])
def test_ready_marine_in_siege_model_fires_before_chasing_out_of_range_tank(formation):
    own = actor()
    near = actor(tag=2, point=(4, 0))
    far = actor(U.SIEGETANKSIEGED, 3, (6.5, 0))
    micro = setup(own, [near, far], CombatModel.StalkerToSiege)
    ally = actor(U.SIEGETANK, 4, (-2, 0))
    micro.group.units.append(ally)
    rules = MissionMicroRules(terran_formation=formation)
    rules.formation_context = {"tags": {own.tag, ally.tag}, "goal": (30, 0)}
    command = Action(Point2((30, 0)), True)
    assert own.distance_to(near) < micro.unit_values.real_range(own, near)
    assert own.distance_to(far) > micro.unit_values.real_range(own, far)
    result = rules.solve_unit_action(micro, own, command, micro.unit_solve_combat)
    assert result.is_attack and result.target is near
    assert micro.focus_fired == {near.tag: 6}


def test_siege_model_retains_chase_when_no_enemy_is_in_range():
    own = actor()
    far = actor(U.SIEGETANKSIEGED, 3, (6.5, 0))
    micro = setup(own, [far], CombatModel.StalkerToSiege)
    result = micro.unit_solve_combat(own, Action(Point2((30, 0)), True))
    assert result.is_attack and result.target is far


@pytest.mark.parametrize("kind,remaining,distance", [
    (U.VOIDRAY, 88 / 250, 3.91),
    (U.PHOENIX, 26 / 180, 2.83),
    (U.INTERCEPTOR, 15 / 80, 2.34),
])
def test_stalker_can_finish_an_unlisted_aircraft_instead_of_chasing_a_pylon(kind, remaining, distance):
    from sharpy.combat.protoss.micro_stalkers import high_priority

    own = actor()
    own.type_id, own.air_range, own.ground_range, own.radius = U.STALKER, 6, 6, .625
    aircraft = actor(tag=2, point=(distance, 0))
    aircraft.type_id, aircraft.is_flying, aircraft.shield_health_percentage = kind, True, remaining
    pylon = actor(tag=3, point=(8.8, 0))
    pylon.type_id, pylon.is_structure, pylon.can_attack = U.PYLON, True, False
    pylon.shield_health_percentage = .875
    micro = setup(own, [pylon, aircraft])
    cmd = Action(Point2((30, 0)), True)
    assert DefaultMicroMethods.focus_fire(micro, own, cmd, high_priority).target is aircraft


@pytest.mark.parametrize("case", ["out_of_range", "explicit_deprioritization", "untargetable", "structure"])
def test_unlisted_target_fallback_is_limited_to_legal_local_unit_shots(case):
    own = actor()
    other = actor(tag=2, point=(7 if case == "out_of_range" else 4, 0))
    other.shield_health_percentage = .01
    other.is_structure = case == "structure"
    other.can_be_attacked = case != "untargetable"
    prio = {U.MARINE: -1} if case == "explicit_deprioritization" else {U.ZEALOT: 2}
    micro = setup(own, [other])
    cmd = Action(Point2((30, 0)), True)
    assert DefaultMicroMethods.focus_fire(micro, own, cmd, prio) is cmd
