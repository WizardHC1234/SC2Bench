"""Mission role context is local to actual contact, not the whole march."""
import asyncio
from types import SimpleNamespace as NS

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.combat import MoveType

from sc2bench_env.backends.sharpy.micro import build_combat_micro_rules
from tests.unit.test_combat_execution import mission
from tests.unit.test_terran_role_integration import unit


def capture_context(own, enemies=(), *, structures=(), locked=(), held=(), ranges=None):
    act = mission(own=own, enemies=enemies, structures=structures)
    act.phase = "fight"
    act._creep_locked = set(locked)
    held_units = [member for member in own if member.tag in held]
    act._units_to_keep_with_army = lambda *_: (
        held_units, Point2((0, 0)) if held_units else None,
    )
    if ranges is not None:
        act.unit_values.real_range = ranges
    rules = build_combat_micro_rules(terran_formation="roles")
    rules.unit_micros.pop(U.RAVEN)  # No ability-cache preparation in this fixture.
    original_context = object()
    rules.formation_context = original_context
    act._micro_rules, act._micro_started = rules, True
    captured, added = [], []

    def execute(target, move_type, used_rules):
        assert used_rules is rules
        context = rules.formation_context
        captured.append(None if context is None else {
            "tags": set(context["tags"]), "goal": context["goal"],
        })

    act.combat = NS(add_unit=added.append, execute=execute)
    asyncio.run(act._drive_combat(act.ai.units, Point2((0, 100)), MoveType.Assault))
    assert len(captured) == 1
    assert rules.formation_context is original_context
    return captured[0], {member.tag for member in added}


def bio():
    return [unit(1), unit(2, U.MARAUDER, (0, -2))]


def test_an_unopposed_long_march_has_no_role_context():
    context, added = capture_context(bio())
    assert context is None
    assert added == {1, 2}


def test_distant_visible_scouting_information_does_not_enable_role_pacing():
    context, added = capture_context(bio(), [unit(90, point=(70, 80))])
    assert context is None
    assert added == {1, 2}


@pytest.mark.parametrize("changes", [
    {"is_visible": False}, {"is_snapshot": True}, {"is_memory": True},
    {"is_hallucination": True}, {"is_ready": False},
])
def test_noncurrent_nearby_enemy_information_does_not_enable_roles(changes):
    context, added = capture_context(bio(), [unit(90, point=(0, 8), **changes)])
    assert context is None
    assert added == {1, 2}


def test_current_nearby_enemies_enable_contact_members_only():
    context, added = capture_context(bio(), [unit(90, point=(0, 8))])
    assert context == {"tags": {1, 2}, "goal": (0, 100)}
    assert added == {1, 2}


def test_current_nearby_enemy_structure_also_enables_contact_stage():
    structure = unit(90, U.BUNKER, (0, 8), is_structure=True)
    context, _ = capture_context(bio(), structures=[structure])
    assert context["tags"] == {1, 2}


@pytest.mark.parametrize("own_reach,enemy_reach", [(14.25, 5.75), (5.75, 14.25)])
def test_either_active_weapon_reach_can_enable_roles_beyond_twelve_tiles(own_reach, enemy_reach):
    marine, enemy = unit(1), unit(90, U.SIEGETANKSIEGED, (0, 13))
    context, _ = capture_context(
        [marine], [enemy],
        ranges=lambda attacker, target: enemy_reach if attacker is enemy else own_reach,
    )
    assert context["tags"] == {marine.tag}


def test_current_unit_sight_can_enable_contact_before_weapon_reach():
    marine = unit(1, sight_range=20)
    context, _ = capture_context([marine], [unit(90, point=(0, 18))])
    assert context["tags"] == {marine.tag}


def test_spell_range_without_an_active_weapon_is_not_contact():
    marine, raven = unit(1), unit(90, U.RAVEN, (0, 16), can_attack=False)
    context, _ = capture_context(
        [marine], [raven], ranges=lambda attacker, target: 20 if attacker is raven else 5,
    )
    assert context is None


def test_locked_and_march_held_members_are_excluded_even_at_contact():
    own = bio() + [unit(3, U.GHOST), unit(4, point=(0, 1))]
    context, added = capture_context(own, [unit(90, point=(0, 8))], locked={3}, held={4})
    assert context["tags"] == {1, 2}
    assert added == {1, 2}


def test_contact_at_the_front_does_not_include_distant_members_of_the_same_mission():
    own = bio() + [unit(3, U.SIEGETANK, (60, 60)), unit(4, point=(65, 60))]
    context, added = capture_context(own, [unit(90, point=(0, 8))])
    assert context["tags"] == {1, 2}
    assert added == {1, 2, 3, 4}  # Rear members retain their ordinary march.


def test_enemy_by_a_separate_member_does_not_enable_roles_at_the_main_body():
    own = bio() + [unit(3, U.SIEGETANK, (60, 60))]
    context, added = capture_context(own, [unit(90, point=(60, 68))])
    assert context["tags"] == {3}
    assert added == {1, 2, 3}
