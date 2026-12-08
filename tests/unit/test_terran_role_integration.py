"""Role-mode integration uses real Actions and the real readiness contract."""
import asyncio
from math import dist, floor
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.combat import Action, MoveType, NoAction
from sharpy.combat.default_micro_methods import DefaultMicroMethods
from sharpy.combat.micro_rules import MicroRules
from sharpy.combat.terran.micro_bio import MicroBio
from sc2bench_env.backends.sharpy.micro import MissionMicroRules, build_combat_micro_rules
from tests.unit.test_combat_execution import UnitStub, mission


def unit(tag, kind=U.MARINE, point=(0, 0), **changes):
    ma = kind == U.MARAUDER
    result = UnitStub(
        tag, kind, position=point, health=125 if ma else 45,
        health_max=125 if ma else 45, radius=.5625 if ma else .375,
        ground_range=6 if ma else 5, weapon_cooldown=0, shield=0, shield_max=0,
        can_be_attacked=True, orders=[], buffs=set(), **changes,
    )
    result.has_buff = lambda buff: buff in result.buffs
    return result


def arrange(*, cooldown=False, mode="roles"):
    marine = unit(1, point=(0, 2) if cooldown else (0, 0))
    ma = unit(2, U.MARAUDER, (0, 0) if cooldown else (0, -2))
    rules = build_combat_micro_rules(terran_formation=mode)
    rules.formation_context = {"tags": {1, 2}, "goal": (0, 20)}
    micro = MicroBio()
    micro.rules = rules
    micro.group = NS(units=[marine, ma])
    micro.move_type = MoveType.Assault
    micro.model = 0
    micro.ai = NS(realtime=False, enemy_units=[], enemy_structures=[],
                  in_pathing_grid=lambda point: True)
    micro.client = NS(game_step=10)
    # These geometry/readiness cases use an explicitly connected open plane.
    # Production role queries must not silently accept missing pathing facts.
    def connected_path(_kind, start, end, **kwargs):
        nodes = [tuple(floor(value + .5) for value in point) for point in (start, end)]
        return nodes, dist(start, end)
    micro.pather = NS(map=NS(height_map=NS(shape=(64, 64)), find_path=connected_path))
    micro.unit_values = NS(real_range=lambda attacker, target:
        attacker.ground_range + attacker.radius + target.radius if attacker.ground_range else 0)
    micro.focus_fired = {7: 3}
    return marine, ma, rules, micro


def invoke(rules, micro, own, result, command=None):
    def original(unit, incoming):
        micro.focus_fired[99] = 12
        return result
    return rules.solve_unit_action(
        micro, own, command or Action(Point2((0, 20)), True), original,
    )


def test_legacy_default_keeps_original_object_and_focus_claims():
    marine, _, rules, micro = arrange(mode="legacy")
    old = Action(Point2((0, 20)), True)
    assert MissionMicroRules().terran_formation == "legacy"
    assert invoke(rules, micro, marine, old) is old
    assert micro.focus_fired == {7: 3, 99: 12}


def test_mixed_role_approach_keeps_lateral_and_restores_discarded_damage_claim():
    marine, _, rules, micro = arrange()
    old = Action(Point2((0, 20)), True)
    result = invoke(rules, micro, marine, old)
    assert result is not old and result.is_attack and result.ability is None
    assert result.position == Point2((0, 2))
    assert micro.focus_fired == {7: 3}


def test_start_wraps_mission_instances_once_without_patching_the_micro_class(monkeypatch):
    marine, _, rules, micro = arrange()
    original = MicroBio.unit_solve_combat

    async def start_base(self, knowledge):
        pass

    monkeypatch.setattr(MicroRules, "start", start_base)
    micro.closest_group = None
    rules.focus_fire_func = lambda step, unit, command, priority: command
    rules.generic_micro = micro
    rules.unit_micros = {U.MARINE: micro, U.MARAUDER: micro}
    asyncio.run(rules.start(NS()))
    result = micro.unit_solve_combat(marine, Action(Point2((0, 20)), True))
    assert result.is_attack and result.position == Point2((0, 2))
    assert MicroBio.unit_solve_combat is original


def test_native_transform_order_keeps_existing_no_action_guard():
    _, tank, rules, micro = arrange()
    tank.type_id = U.SIEGETANK
    tank.orders = [NS(ability=NS(id=AbilityId.SIEGEMODE_SIEGEMODE))]
    assert isinstance(invoke(rules, micro, tank, Action(Point2((0, 20)), True)), NoAction)


@pytest.mark.parametrize("case", ["move", "cast", "no_action", "final", "retreat", "regroup",
                                  "unpathable", "pure_type", "no_context", "outside_mission"])
def test_approach_preserves_commands_and_scope(case):
    marine, ma, rules, micro = arrange()
    old = Action(Point2((0, 20)), True)
    if case == "move":
        old.is_attack = False
    elif case == "cast":
        old.ability = AbilityId.EFFECT_STIM_MARINE
    elif case == "no_action":
        old = NoAction()
    elif case == "final":
        old.is_final = True
    elif case == "retreat":
        micro.move_type = MoveType.DefensiveRetreat
    elif case == "regroup":
        micro.move_type = MoveType.ReGroup
    elif case == "unpathable":
        micro.ai.in_pathing_grid = lambda point: False
    elif case == "pure_type":
        ma.type_id = U.MARINE
    elif case == "no_context":
        rules.formation_context = None
    elif case == "outside_mission":
        rules.formation_context["tags"] = {ma.tag}
    assert invoke(rules, micro, marine, old) is old


@pytest.mark.parametrize("cooldown", [0, 100])
def test_existing_shot_is_preserved_even_during_cooldown(cooldown):
    marine, _, rules, micro = arrange()
    marine.weapon_cooldown = cooldown
    micro.ai.enemy_units = [unit(90, point=(0, 5.4), can_attack=False)]
    old = Action(Point2((0, 20)), True)
    assert invoke(rules, micro, marine, old) is old


def test_longer_visible_enemy_weapon_preserves_original_approach():
    marine, _, rules, micro = arrange()
    micro.ai.enemy_units = [unit(90, U.MARAUDER, (0, 7.2))]
    old = Action(Point2((0, 20)), True)
    assert invoke(rules, micro, marine, old) is old


@pytest.mark.parametrize("kind", [U.REAPER, U.HELLION, U.CYCLONE, U.WIDOWMINE,
                                 U.WIDOWMINEBURROWED, U.SIEGETANKSIEGED,
                                 U.LIBERATORAG, U.MEDIVAC])
def test_specialized_mobile_deployed_and_air_units_keep_their_micro(kind):
    marine, _, rules, micro = arrange()
    marine.type_id = kind
    marine.is_flying = kind in {U.MEDIVAC, U.LIBERATORAG}
    old = Action(Point2((0, 20)), True)
    assert invoke(rules, micro, marine, old) is old


def test_missing_screen_does_not_disable_marine_and_mobile_tank_roles():
    marine, ma, rules, micro = arrange()
    ma.type_id = U.SIEGETANK
    ma.health = ma.health_max = 175
    old = Action(Point2((0, 20)), True)
    assert invoke(rules, micro, marine, old) is not old


@pytest.mark.parametrize("cooldown,changes", [(0, False), (11.5, False), (11.5001, True)])
def test_cooldown_forward_move_obeys_real_ready_threshold(cooldown, changes):
    _, ma, rules, micro = arrange(cooldown=True)
    ma.weapon_cooldown = cooldown
    enemy = unit(90, U.MARAUDER, (0, 6))
    micro.ai.enemy_units = [enemy]
    micro.closest_units = {ma.tag: enemy}
    old = Action(Point2((0, -1)), False)
    result = invoke(rules, micro, ma, old)
    assert (result is not old) is changes
    if changes:
        assert not result.is_attack and result.position == Point2((0, 1))


@pytest.mark.parametrize("case", ["hurt", "lockon", "tank_enemy", "own_tank", "near_enemy", "forward_move",
                                  "wrong_goal", "other_model"])
def test_cooldown_exception_remains_only_the_tested_mm_case(case):
    _, ma, rules, micro = arrange(cooldown=True)
    ma.weapon_cooldown = 12
    enemy = unit(90, U.MARAUDER, (0, 6))
    micro.ai.enemy_units = [enemy]
    micro.closest_units = {ma.tag: enemy}
    old = Action(Point2((0, -1)), False)
    if case == "hurt":
        ma.health = .5 * ma.health_max - .01
    elif case == "lockon":
        ma.buffs.add(BuffId.LOCKON)
    elif case == "tank_enemy":
        enemy.type_id = U.SIEGETANK
    elif case == "own_tank":
        tank = unit(3, U.SIEGETANK)
        micro.group.units.append(tank)
        rules.formation_context["tags"].add(tank.tag)
    elif case == "near_enemy":
        enemy.position = Point2((0, 3))
    elif case == "forward_move":
        old.target = Point2((0, 3))
    elif case == "wrong_goal":
        rules.formation_context["goal"] = (0, -20)
        old.target = Point2((1, 0))
        micro.group.units[0].position = Point2((0, -2))
    elif case == "other_model":
        micro.model = 4
    assert invoke(rules, micro, ma, old) is old


def test_real_bio_resumes_targeted_attack_on_next_ready_observation():
    _, ma, rules, micro = arrange(cooldown=True)
    ma.weapon_cooldown = 12
    enemy = unit(90, U.MARAUDER, (0, 6))
    micro.ai.enemy_units = [enemy]
    micro.closest_units = {ma.tag: enemy}
    micro.closest_group = NS(center=enemy.position)
    micro.pather.find_low_inside_ground = lambda *args: Point2((0, -1))
    rules.focus_fire_func = lambda *args: Action(enemy, True)
    command = Action(Point2((0, 20)), True)
    first = rules.solve_unit_action(micro, ma, command, micro.unit_solve_combat)
    assert not first.is_attack and first.position == Point2((0, 1))
    ma.weapon_cooldown = 11.5
    second = rules.solve_unit_action(micro, ma, command, micro.unit_solve_combat)
    assert second.is_attack and second.target is enemy


@pytest.mark.parametrize("style,phase,mode,active", [
    ("attack", "fight", MoveType.Assault, True),
    ("clear", "fight", MoveType.Assault, False),
    ("defend", "fight", MoveType.Assault, False),
    ("attack", "transit", MoveType.Assault, False),
    ("attack", "withdrawing", MoveType.DefensiveRetreat, False),
])
def test_mission_context_is_full_local_and_restored_on_execute_error(style, phase, mode, active):
    marine, ma = unit(1), unit(2, U.MARAUDER, (0, -2))
    locked = unit(3, U.GHOST)
    act = mission(style=style, own=[marine, ma, locked],
                  enemies=[unit(90, point=(0, 8))])
    act.phase = phase
    act._creep_locked = {locked.tag}
    act._units_to_keep_with_army = lambda *args: ([], None)
    rules = build_combat_micro_rules(terran_formation="roles")
    sentinel = object()
    rules.formation_context = sentinel
    act._micro_rules, act._micro_started = rules, True
    # Avoid Raven's async ability cache preparation in this isolated test.
    rules.unit_micros.pop(U.RAVEN)
    added = []

    def execute(target, move_type, used_rules):
        context = rules.formation_context
        if active:
            assert context["tags"] == {marine.tag, ma.tag}
            assert context["goal"] == (0, 20)
        else:
            assert context is None
        raise RuntimeError("execute stopped")

    act.combat = NS(add_unit=added.append, execute=execute)
    with pytest.raises(RuntimeError, match="execute stopped"):
        asyncio.run(act._drive_combat(act.ai.units, Point2((0, 20)), mode))
    assert {member.tag for member in added} == {marine.tag, ma.tag}
    assert rules.formation_context is sentinel
