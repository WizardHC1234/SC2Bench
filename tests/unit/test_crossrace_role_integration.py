"""Cross-race role geometry uses the real final-action and path guards.

Composition policy stays in production role_depth/role_summary; these tests
exercise behavior without maintaining another copy of the unit-role table.
"""
from math import dist
from types import SimpleNamespace as NS

import pytest

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, GenericMicro, MoveType, NoAction

from sc2bench_env.backends.sharpy.formation import approach_waypoint, role_depth
from tests.unit.test_terran_role_integration import arrange, invoke, unit


PAIRS = [(U.ROACH, U.HYDRALISK), (U.ZEALOT, U.STALKER)]


def assert_local_route_step(actor, result, route):
    step = tuple(result.position[i] - actor.position[i] for i in (0, 1))
    toward = tuple(route[i] - actor.position[i] for i in (0, 1))
    assert step[0] * toward[1] - step[1] * toward[0] == pytest.approx(0)
    assert dist(result.position, route) < dist(actor.position, route)
    assert dist(result.position, actor.position) <= min(3, dist(actor.position, route)) + 1e-9


def crossrace(screen_kind, main_kind):
    main, screen, rules, template = arrange()
    screen.type_id, main.type_id = screen_kind, main_kind
    screen.position, main.position = Point2((15, 16)), Point2((17, 16))
    screen.health = screen.health_max = 100
    main.health = main.health_max = 100
    screen.shield = screen.shield_max = 50 if screen_kind == U.ZEALOT else 0
    main.shield = main.shield_max = 80 if main_kind == U.STALKER else 0
    rules.formation_context = {"tags": {screen.tag, main.tag}, "goal": (16, 40)}
    # Reuse the connected open-plane path and real readiness setup, without
    # applying Terran bio behavior to another race's proposal.
    micro = GenericMicro()
    micro.__dict__.update(template.__dict__)
    return screen, main, rules, micro


@pytest.mark.parametrize("screen_kind,main_kind", PAIRS)
def test_mixed_crossrace_ground_roles_make_only_local_forward_path_adjustments(screen_kind, main_kind):
    screen, main, rules, micro = crossrace(screen_kind, main_kind)
    for actor in (screen, main):
        original = Action(Point2((16, 40)), True)
        result = invoke(rules, micro, actor, original, original)
        assert result is not original
        assert result.is_attack and result.ability is None
        assert_local_route_step(actor, result, original.position)
        assert 0 < result.position.y - actor.position.y <= 3
        assert dist(result.position, actor.position) <= 3 + 1e-9
        assert micro.focus_fired == {7: 3}  # Discarded proposal claims are restored.


@pytest.mark.parametrize("screen_kind,main_kind", PAIRS)
def test_rear_unit_already_at_its_relative_rank_keeps_original_forward_micro(screen_kind, main_kind):
    screen, main, rules, micro = crossrace(screen_kind, main_kind)
    center = (16, 16)
    plan = role_depth(rules._formation_unit(main))
    # Ask the public geometry for this role's ideal progress; no test-side
    # unit/depth table is needed to place the rear unit at its existing rank.
    candidate = approach_waypoint(center, center, rules.formation_context["goal"], plan["depth"])
    assert candidate is not None
    progress = candidate["ideal_progress"]
    main.position = Point2((17, center[1] + progress))
    screen.position = Point2((15, center[1] - progress))
    assert approach_waypoint(tuple(main.position), center,
                             rules.formation_context["goal"], plan["depth"]) is None
    original = Action(Point2((16, 40)), True)
    assert invoke(rules, micro, main, original, original) is original


@pytest.mark.parametrize("screen_kind,main_kind", PAIRS)
@pytest.mark.parametrize("priority", ["shot", "spell", "retreat", "no_action"])
def test_crossrace_formation_preserves_existing_action_priorities(screen_kind, main_kind, priority):
    screen, main, rules, micro = crossrace(screen_kind, main_kind)
    actor = main
    original = Action(Point2((16, 40)), True)
    if priority == "shot":
        target = unit(90, point=(main.position.x, main.position.y + .5), can_attack=False)
        micro.ai.enemy_units = [target]
        # An in-range current shot remains intact even during weapon cooldown.
        main.weapon_cooldown = 100
        original = Action(target, True)
    elif priority == "spell":
        caster_kind, ability = ((U.RAVAGER, A.EFFECT_CORROSIVEBILE)
                                if screen_kind == U.ROACH else (U.HIGHTEMPLAR, A.PSISTORM_PSISTORM))
        actor = unit(3, caster_kind, (16, 16))
        micro.group.units.append(actor)
        rules.formation_context["tags"].add(actor.tag)
        original = Action(Point2((16, 23)), False, ability)
    elif priority == "retreat":
        micro.move_type = MoveType.DefensiveRetreat
        original = Action(Point2((16, 5)), False)
    elif priority == "no_action":
        original = NoAction()
    assert invoke(rules, micro, actor, original, Action(Point2((16, 40)), True)) is original


@pytest.mark.parametrize("screen_kind,main_kind", PAIRS)
@pytest.mark.parametrize("composition", ["pure_main", "single_main"])
def test_no_front_rank_does_not_invent_slots_for_pure_or_single_composition(screen_kind, main_kind, composition):
    screen, main, rules, micro = crossrace(screen_kind, main_kind)
    if composition == "pure_main":
        screen.type_id = main_kind
    else:
        micro.group.units = [main]
        rules.formation_context["tags"] = {main.tag}
    original = Action(Point2((16, 40)), True)
    assert invoke(rules, micro, main, original, original) is original


@pytest.mark.parametrize("shield,adjusts", [(50, True), (0, False)])
def test_protoss_front_rank_uses_observed_shield_in_effective_durability(shield, adjusts):
    zealot, stalker, rules, micro = crossrace(U.ZEALOT, U.STALKER)
    # Hull alone is below the front-rank health requirement. Charged shields
    # make this unit healthy enough; depleted shields must not do so.
    zealot.health, zealot.health_max = 30, 100
    zealot.shield, zealot.shield_max = shield, 50
    zealot.position, stalker.position = Point2((16, 18)), Point2((16, 14))
    facts = rules._formation_unit(zealot)
    assert facts["shield"] == shield and facts["shield_max"] == 50
    original = Action(Point2((16, 40)), True)
    result = invoke(rules, micro, zealot, original, original)
    assert (result is not original) is adjusts
    if adjusts:
        assert result.is_attack and 0 < result.position.y - zealot.position.y <= 3


@pytest.mark.parametrize("screen_kind,main_kind", PAIRS)
def test_terran_mm_cooldown_exception_is_not_applied_to_crossrace_compositions(screen_kind, main_kind):
    screen, main, rules, micro = crossrace(screen_kind, main_kind)
    screen.weapon_cooldown = 100
    target = unit(90, point=(16, 22))
    micro.ai.enemy_units = [target]
    micro.closest_units = {screen.tag: target}
    original = Action(screen.position.offset((0, -1)), False)
    assert invoke(rules, micro, screen, original, Action(Point2((16, 40)), True)) is original


def plain_hydra_follow():
    _, hydra, rules, template = crossrace(U.ROACH, U.HYDRALISK)
    hydra.health_percentage = 1.0
    hydra.is_burrowed = False
    return hydra, rules, template, Action(Point2((16, 40)), True)


def solve_hydra_follow(hydra, rules, micro, command):
    # Test the role modifier's MOVE input contract independently of which
    # controller produced it. Healthy combat now correctly reaches Generic;
    # its actual weapon/dispatch behavior is in test_healthy_zerg_combat.py.
    original = Action(command.position, False)
    return original, invoke(rules, micro, hydra, original, command)


@pytest.mark.parametrize("observed_order", [None, A.MOVE_MOVE, A.ATTACK])
def test_plain_hydra_follow_move_gets_only_a_local_forward_move(observed_order):
    hydra, rules, micro, command = plain_hydra_follow()
    if observed_order is not None:
        hydra.orders = [NS(ability=NS(id=observed_order), target=command.position)]
    original, result = solve_hydra_follow(hydra, rules, micro, command)
    assert not original.is_attack and original.ability is None
    assert original.position == command.position
    assert result is not original and not result.is_attack and result.ability is None
    assert_local_route_step(hydra, result, command.position)
    assert 0 < result.position.y - hydra.position.y <= 3
    assert dist(result.position, hydra.position) <= 3 + 1e-9


@pytest.mark.parametrize("case", ["visible_contact", "weapon_contact", "backward_follow",
                                  "burrow_order", "burrowed", "legacy"])
def test_hydra_follow_adjustment_preserves_contact_native_state_and_legacy(case):
    hydra, rules, micro, command = plain_hydra_follow()
    if case in {"visible_contact", "weapon_contact"}:
        gap = 8 if case == "visible_contact" else .5
        target = unit(90, point=(hydra.position.x, hydra.position.y + gap), can_attack=False)
        micro.ai.enemy_units = [target]
        micro.enemies_near_by = Units([target], micro.ai)
        # Role geometry preserves a supplied MOVE at contact; the healthy
        # fighter's real shot selection is tested through native dispatch.
    elif case == "backward_follow":
        command = Action(hydra.position.offset((0, -4)), True)
    elif case == "burrow_order":
        hydra.orders = [NS(ability=NS(id=A.BURROWDOWN_HYDRALISK))]
    elif case == "burrowed":
        hydra.type_id, hydra.is_burrowed = U.HYDRALISKBURROWED, True
    elif case == "legacy":
        rules.terran_formation = "legacy"
    original, result = solve_hydra_follow(hydra, rules, micro, command)
    if case == "burrow_order" and isinstance(result, NoAction):
        return  # Existing native transform lock may take precedence.
    assert result is original
    if case in {"visible_contact", "weapon_contact"}:
        assert not result.is_attack and result.position == command.position


def test_different_target_safety_move_is_not_replaced_by_role_pacing():
    hydra, rules, micro, command = plain_hydra_follow()
    safety = Action(hydra.position.offset((-2, 1)), False)
    assert invoke(rules, micro, hydra, safety, command) is safety


def test_observed_ravager_spell_order_preserves_its_existing_move_proposal():
    _, ravager, rules, micro = crossrace(U.ROACH, U.RAVAGER)
    command = Action(Point2((16, 40)), True)
    ravager.orders = [NS(ability=NS(id=A.EFFECT_CORROSIVEBILE), target=Point2((16, 22)))]
    original = Action(command.position, False)
    assert invoke(rules, micro, ravager, original, command) is original


def test_observed_roach_burrow_order_preserves_real_existing_attack_proposal():
    from sharpy.managers.core.unit_value import UnitValue
    from sc2bench_env.backends.sharpy.zerg_micro import MicroRoachSafe

    roach, _, rules, template = crossrace(U.ROACH, U.HYDRALISK)
    micro = rules.unit_micros[U.ROACH]
    assert isinstance(micro, MicroRoachSafe)
    micro.__dict__.update(template.__dict__)
    micro.rules, micro.unit_values = rules, UnitValue()
    micro.enemies_near_by = Units([], micro.ai)
    micro.cache = NS(enemy_in_range=lambda *_: Units([], micro.ai))
    micro.cd_manager = NS(is_ready=lambda *_: False)
    micro.closest_group, micro.cyclone_dodge = None, False
    roach.health_percentage, roach.is_burrowed = .6, False
    roach.ground_range, roach.air_range = 4, 0
    roach.orders = [NS(ability=NS(id=A.BURROWDOWN, exact_id=A.BURROWDOWN_ROACH), target=0)]
    command = Action(Point2((16, 40)), True)
    proposals = []

    def specialized(unit, incoming):
        # Exercise the real RoachSafe -> Generic chain, including its old
        # proposal during burrow. This test does not claim engine form safety.
        proposal = micro.unit_solve_combat(unit, incoming)
        proposals.append(proposal)
        return proposal

    result = rules.solve_unit_action(micro, roach, command, specialized)
    assert len(proposals) == 1
    original = proposals[0]
    assert original.is_attack and original.ability is None
    assert original.position == command.position
    assert result is original  # New formation pacing must not alter that action.
    assert result.position == command.position
