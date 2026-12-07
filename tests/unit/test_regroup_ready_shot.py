"""Regrouping may take a ready local shot without following distant targets."""
from math import hypot
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.data import CloakState, DisplayType
from sc2.game_data import UnitTypeData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.unit_command import UnitCommand
from sc2.units import Units
from s2clientprotocol import common_pb2, data_pb2, raw_pb2
from sharpy.combat import Action, MoveType
from sharpy.combat.default_micro_methods import DefaultMicroMethods
from sharpy.combat.generic_micro import CombatModel, GenericMicro


def setup(*, cooldown=0, move_type=MoveType.ReGroup):
    ai = NS(time=0, realtime=False, state=NS(game_loop=1, visibility=NS(
        data_numpy=np.full((32, 32), 2, dtype=np.uint8))),
        unit_command_uses_self_do=True, _game_data=NS(unit_types={}, units={}))
    ai._distance_squared_unit_to_unit = lambda a, b: a.position.distance_to(b.position) ** 2
    ai.distance_math_hypot = lambda a, b: hypot(a[0] - b[0], a[1] - b[1])
    ai._distance_units_to_pos = lambda units, point: [u.distance_to(point) for u in units]

    def native_unit(tag, kind=U.MARINE, x=0, *, flying=False, cloaked=False):
        ai._game_data.units.setdefault(kind.value, UnitTypeData(None, data_pb2.UnitTypeData(
            unit_id=kind.value, name=kind.name, weapons=[data_pb2.Weapon(
                type=1, damage=6, attacks=1, range=5, speed=.61,
            )],
        )))
        return Unit(raw_pb2.Unit(
            tag=tag, unit_type=kind.value, pos=common_pb2.Point(x=x, y=0),
            health=45, health_max=45, build_progress=1, radius=.375,
            weapon_cooldown=cooldown if tag == 1 else 0, is_flying=flying,
            display_type=DisplayType.Visible.value,
            cloak=(CloakState.Cloaked if cloaked else CloakState.NotCloaked).value,
        ), ai)

    actor = native_unit(1)
    actor.calculate_damage_vs_target = lambda _: (6, 1, 1)
    micro = GenericMicro()
    micro.ai, micro.client = ai, NS(game_step=4)
    micro.move_type, micro.model = move_type, CombatModel.StalkerToSiege
    micro.cyclone_dodge = False
    micro.rules = NS(ready_to_shoot_func=DefaultMicroMethods.ready_to_shoot,
                     focus_fire_func=DefaultMicroMethods.focus_fire)
    micro.unit_values = NS(
        can_shoot_ground=lambda _: True, can_shoot_air=lambda _: False,
        ground_range=lambda _: 5, air_range=lambda _: 0,
        real_range=lambda unit, target: 0 if target.is_flying else 5.75,
        power_by_type=lambda kind, _: 20 if kind == U.SIEGETANKSIEGED else 1,
    )
    micro.enemies_near_by = Units([], ai)
    micro.closest_group = None
    micro.cache = NS(enemy_in_range=lambda point, distance: micro.enemies_near_by.filter(
        lambda enemy: enemy.distance_to(point) <= distance))
    command = Action(Point2((-10, 0)), False)
    return micro, actor, command, native_unit


def test_ready_regroup_unit_fires_at_nearby_enemy_instead_of_moving_past_it():
    micro, actor, command, unit = setup()
    siege = unit(2, U.SIEGETANKSIEGED, 6.5)
    shootable = unit(3, x=4)
    micro.enemies_near_by.extend([siege, shootable])
    micro.closest_group = NS(center=siege.position)
    result = micro.unit_solve_combat(actor, command)
    assert result.is_attack and result.target is shootable
    emitted = result.to_commmand(actor)
    assert isinstance(emitted, UnitCommand)
    assert emitted.ability == A.ATTACK and emitted.target is shootable
    assert micro.focus_fired == {shootable.tag: 6}


def test_regroup_focus_keeps_original_move_when_only_out_of_range_targets_exist():
    micro, actor, command, unit = setup()
    micro.enemies_near_by.append(unit(2, x=6.5))
    result = micro.focus_fire(actor, command, None)
    assert result is command
    assert micro.focus_fired == {}


@pytest.mark.parametrize("invalid", ["flying", "cloaked", "no_weapon_range"])
def test_regroup_focus_does_not_substitute_an_illegal_or_distant_target(invalid):
    micro, actor, command, unit = setup()
    options = {invalid: True} if invalid != "no_weapon_range" else {}
    close = unit(2, x=3, **options)
    distant = unit(3, x=6.5)
    micro.enemies_near_by.extend([close, distant])
    if invalid == "no_weapon_range":
        micro.unit_values.real_range = lambda actor, target: 0 if target is close else 5.75
    result = micro.focus_fire(actor, command, None)
    assert result is command
    assert micro.focus_fired == {}


def test_regroup_focus_accepts_a_target_exactly_at_its_real_weapon_range():
    micro, actor, command, unit = setup()
    enemy = unit(2, x=5.75)
    micro.enemies_near_by.append(enemy)
    assert micro.focus_fire(actor, command, None).target is enemy


def test_regroup_without_a_shot_keeps_moving_and_does_not_reserve_damage():
    micro, actor, command, unit = setup()
    micro.enemies_near_by.append(unit(2, x=6.5))
    assert micro.unit_solve_combat(actor, command) is command
    assert micro.focus_fired == {}


def test_regroup_weapon_cooldown_keeps_its_existing_movement():
    micro, actor, command, unit = setup(cooldown=20)
    micro.enemies_near_by.append(unit(2, x=4))
    assert actor.can_attack and actor.weapon_cooldown == 20
    assert not micro.ready_to_shoot(actor)
    assert micro.unit_solve_combat(actor, command) is command
    assert micro.focus_fired == {}


@pytest.mark.parametrize("move_type, attack", [
    (MoveType.Assault, False),
    (MoveType.Assault, True),
    (MoveType.ReGroup, True),
])
def test_other_focus_commands_keep_their_existing_target_selection(move_type, attack):
    micro, actor, command, unit = setup(move_type=move_type)
    command.is_attack = attack
    enemy = unit(2, x=6.5)
    micro.enemies_near_by.append(enemy)
    assert micro.focus_fire(actor, command, None).target is enemy


@pytest.mark.parametrize("move_type, shoots", [
    (MoveType.DefensiveRetreat, True),
    (MoveType.PanicRetreat, False),
])
def test_retreat_priority_stays_ahead_of_regroup_shots(move_type, shoots):
    micro, actor, command, unit = setup(move_type=move_type)
    enemy = unit(2, x=4)
    micro.enemies_near_by.append(enemy)
    micro.closest_units[actor.tag] = enemy
    result = micro.unit_solve_combat(actor, command)
    if shoots:
        assert result.is_attack and result.target is enemy
    else:
        assert result is command
