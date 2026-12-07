"""Real Push regroup dispatch must count target radii for a local ready shot."""
from types import SimpleNamespace as NS

import pytest

from sc2.data import Alliance
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, MoveType
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.general.extended_power import ExtendedPower
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from tests.unit.test_regroup_ready_shot import setup as native_setup


def dispatch(monkeypatch, *, distance, behind=True, cooldown=0, formation="legacy"):
    micro, actor, _, native_unit = native_setup(cooldown=cooldown, move_type=MoveType.Push)
    actor._proto.alliance, actor._proto.owner = Alliance.Self.value, 1
    actor._proto.pos.x, actor._proto.pos.y = 20, 20
    enemy = native_unit(2, x=20 + (-distance if behind else distance))
    enemy._proto.alliance, enemy._proto.owner = Alliance.Enemy.value, 2
    enemy._proto.pos.y = 20
    micro.enemies_near_by = Units([enemy], micro.ai)
    micro.ai.enemy_units, micro.ai.enemy_structures = micro.enemies_near_by, Units([], micro.ai)
    micro.unit_values = UnitValue()
    micro.engaged_power = ExtendedPower(micro.unit_values)
    micro.knowledge = NS(unit_cache=micro.cache)
    micro.pather = NS(find_path=lambda start, target, _: target,
        find_influence_ground_path=lambda start, target, _: target)

    rules = MissionMicroRules(terran_formation=formation)
    rules.load_default_methods()
    rules.generic_micro, rules.unit_micros = micro, {U.MARINE: micro}
    rules.formation_context = {"tags": {actor.tag}, "goal": (30, 20)}
    original_solver = micro.unit_solve_combat
    micro.unit_solve_combat = lambda unit, command: rules.solve_unit_action(
        micro, unit, command, original_solver)
    group = NS(units=Units([actor], micro.ai), ground_units=Units([actor], micro.ai),
        center=actor.position, power=ExtendedPower(micro.unit_values),
        closest_target_group=lambda _: None)

    combat = object.__new__(GroupCombatManager)
    combat.ai, combat.unit_values, combat.pather = micro.ai, micro.unit_values, micro.pather
    combat.rules, combat.enemy_groups, combat._debug = rules, [], False
    emitted = []
    native_command = Action.to_commmand

    def collect(action, unit):
        command = native_command(action, unit)
        emitted.append(command)
        return command

    monkeypatch.setattr(Action, "to_commmand", collect)
    # This is the production regroup entry point, which selects MoveType.Push.
    combat.regroup(group, Point2((30, 20)))
    assert len(emitted) == 1
    return actor, enemy, micro, emitted[0]


@pytest.mark.parametrize("formation", ["legacy", "roles"])
@pytest.mark.parametrize("distance", [5.25, 5.5])
def test_push_regroup_shoots_enemy_behind_within_radius_corrected_range(monkeypatch, formation, distance):
    actor, enemy, micro, command = dispatch(monkeypatch, distance=distance, formation=formation)
    assert actor.weapon_cooldown == 0
    assert actor.ground_range < actor.distance_to(enemy) < micro.unit_values.real_range(actor, enemy)
    assert actor.target_in_range(enemy)
    assert command.ability == A.ATTACK
    assert command.target is enemy


@pytest.mark.parametrize("formation", ["legacy", "roles"])
@pytest.mark.parametrize("distance,behind,cooldown,shoots", [
    (5.0, True, 0, True),
    (6.0, True, 0, False),
    (5.5, False, 0, True),
    (4.0, True, 20, False),
])
def test_push_regroup_retains_cooldown_direction_and_range_limits(
        monkeypatch, formation, distance, behind, cooldown, shoots):
    _, enemy, _, command = dispatch(monkeypatch, distance=distance,
        behind=behind, cooldown=cooldown, formation=formation)
    if shoots:
        assert command.ability == A.ATTACK and command.target is enemy
    else:
        assert command.ability in {A.MOVE, A.MOVE_MOVE}
        assert command.target == Point2((30, 20))
