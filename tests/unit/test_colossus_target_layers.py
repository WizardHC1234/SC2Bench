"""Colossi remain ground units but accept both ground and air weapon fire."""
from types import SimpleNamespace as NS

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, MoveType
from sharpy.combat.combat_units import CombatUnits
from sharpy.combat.default_micro_methods import DefaultMicroMethods
from sharpy.managers.core.unit_value import UnitValue
from tests.unit.test_combat_execution import UnitStub


def attacker(ground, air):
    return UnitStub(1, U.VIKINGFIGHTER if not ground else U.MARINE,
                    ground_range=ground, air_range=air, radius=.5,
                    calculate_damage_vs_target=lambda _: (10, 1, 1))


def target(kind=U.COLOSSUS, flying=False, position=(3, 0)):
    return UnitStub(2, kind, position=position, flying=flying, radius=1,
                    health=100, shield_health_percentage=.5, has_buff=lambda _: False)


@pytest.mark.parametrize("ground,air,expected", [(0,9,10.5),(6,0,7.5),(6,9,10.5),(0,0,0)])
def test_real_range_uses_either_weapon_for_ground_colossus(ground, air, expected):
    assert UnitValue().real_range(attacker(ground, air), target()) == expected


@pytest.mark.parametrize("ground,air", [(0,9),(6,0),(6,9)])
@pytest.mark.parametrize("flying", [False,True])
def test_real_range_of_ordinary_targets_keeps_its_weapon_layer(ground, air, flying):
    weapon = air if flying else ground
    expected = weapon + 1.5 if weapon else 0
    assert UnitValue().real_range(attacker(ground,air), target(U.MARINE,flying)) == expected


def focus_step(actor, enemy, move_type=MoveType.Assault):
    values = UnitValue()
    return NS(unit_values=values, min_range=lambda _: max(actor.ground_range,actor.air_range),
              cache=NS(enemy_in_range=lambda *_: Units([enemy],None)),
              last_targeted=lambda _: None, move_type=move_type, is_target=lambda _: True,
              ai=NS(time=0), focus_fired={})


@pytest.mark.parametrize("ground,air,can_hit", [(0,9,True),(6,0,True),(6,9,True),(0,0,False)])
def test_focus_fire_can_select_colossus_with_either_weapon(ground, air, can_hit):
    actor = attacker(ground,air)
    enemy = target()
    command = Action(Point2((10,0)),True)
    result = DefaultMicroMethods.focus_fire(focus_step(actor,enemy),actor,command,{U.COLOSSUS:1})
    assert (result.target is enemy) is can_hit


def test_push_can_fire_at_a_colossus_behind_it_within_air_range():
    actor = attacker(0,9)
    enemy = target(position=(-3,0))
    command = Action(Point2((10,0)),True)
    result = DefaultMicroMethods.focus_fire(focus_step(actor,enemy,MoveType.Push),actor,command,{U.COLOSSUS:1})
    assert result.target is enemy


@pytest.mark.parametrize("ground,air", [(0,9),(6,0),(6,9)])
@pytest.mark.parametrize("flying", [False,True])
def test_focus_fire_keeps_ordinary_target_legality(ground,air,flying):
    actor = attacker(ground,air)
    enemy = target(U.MARINE,flying)
    command = Action(Point2((10,0)),True)
    result = DefaultMicroMethods.focus_fire(focus_step(actor,enemy),actor,command,{U.MARINE:1})
    assert (result.target is enemy) is bool(air if flying else ground)


@pytest.mark.parametrize("shoots_ground,shoots_air,can_hit", [(False,True,True),(True,False,True),(True,True,True),(False,False,False)])
def test_group_selection_accepts_either_weapon_for_colossus(shoots_ground,shoots_air,can_hit):
    own = object.__new__(CombatUnits)
    own.center = Point2((0,0))
    own.power = NS(air_power=int(shoots_air),ground_power=int(shoots_ground))
    enemy = target()
    group = NS(ground_units=Units([enemy],None), units=Units([enemy],None),
               power=NS(air_presence=0,ground_presence=1),center=enemy.position)
    assert (own.closest_target_group([group]) is group) is can_hit


@pytest.mark.parametrize("shoots_ground,shoots_air", [(False,True),(True,False),(True,True)])
@pytest.mark.parametrize("flying", [False,True])
def test_group_selection_keeps_ordinary_target_legality(shoots_ground,shoots_air,flying):
    own = object.__new__(CombatUnits)
    own.center = Point2((0,0))
    own.power = NS(air_power=int(shoots_air),ground_power=int(shoots_ground))
    enemy = target(U.MARINE,flying)
    group = NS(ground_units=Units([] if flying else [enemy],None), units=Units([enemy],None),
               power=NS(air_presence=int(flying),ground_presence=int(not flying)),center=enemy.position)
    assert (own.closest_target_group([group]) is group) is (shoots_air if flying else shoots_ground)
