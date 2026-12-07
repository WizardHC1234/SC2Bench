"""Every combat execute supplies local peers to split support subgroups."""
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, MoveType
from sharpy.combat.group_combat_manager import GroupCombatManager
from sc2bench_env.backends.sharpy.micro import build_combat_micro_rules
from tests.unit.test_medivac_mission_escort import bot, native_unit, support


def setup():
    ai = bot()
    med = native_unit(ai, 1, U.MEDIVAC, (40, 0))
    marine = native_unit(ai, 2, position=(10, 0))
    micro = support(ai, med)  # Air-only Sharpy subgroup, no explicit mission.
    rules = build_combat_micro_rules()
    micro.rules = rules
    combat = GroupCombatManager()
    combat._tags, combat._debug = [med.tag, marine.tag], False
    combat.default_rules = rules
    combat.get_all_units = lambda: Units([med, marine], ai)
    combat.group_own_units = lambda members: []
    return combat, rules, micro, med, marine


def test_default_auto_defense_gives_split_medivac_its_actual_defender_peers():
    combat, rules, micro, med, marine = setup()
    observed = []

    def handle(manager, target, move_type):
        observed.append(micro.unit_solve_combat(med, Action(target, True)))

    rules.handle_groups_func = handle
    combat.execute(Point2((100, 0)), MoveType.Assault)
    assert observed[0].position.x < marine.position.x
    assert observed[0].position.distance_to(marine) < 4
    assert rules.mission_units == ()
    assert combat._tags == []


def test_explicit_mission_scope_preserves_held_ground_peers():
    combat, rules, micro, med, _ = setup()
    held = native_unit(micro.ai, 3, position=(5, 0))
    rules.mission_units = (med, held)
    observed = []
    rules.handle_groups_func = lambda manager, target, mode: observed.append(
        micro.unit_solve_combat(med, Action(target, True)))
    combat.execute(Point2((100, 0)), MoveType.Assault, rules)
    assert observed[0].position.x < held.position.x
    assert rules.mission_units == (med, held)


def test_scope_is_restored_after_handler_error():
    combat, rules, _, _, _ = setup()

    def fail(*_args):
        assert len(rules.mission_units) == 2
        raise RuntimeError("controlled failure")

    rules.handle_groups_func = fail
    with pytest.raises(RuntimeError, match="controlled failure"):
        combat.execute(Point2((100, 0)), MoveType.Assault)
    assert rules.mission_units == ()
    assert combat._tags == []


def test_automatic_defense_does_not_send_a_lone_medivac_into_enemy_center():
    combat, rules, micro, med, _ = setup()
    combat.get_all_units = lambda: Units([med], micro.ai)
    observed = []
    rules.handle_groups_func = lambda manager, target, mode: observed.append(
        micro.unit_solve_combat(med, Action(target, True)))
    combat.execute(Point2((100, 0)), MoveType.Assault)
    assert observed[0].position == med.position


def test_an_explicit_medivac_only_mission_still_follows_its_order():
    combat, rules, micro, med, _ = setup()
    combat.get_all_units = lambda: Units([med], micro.ai)
    rules.mission_units = (med,)
    observed = []
    rules.handle_groups_func = lambda manager, target, mode: observed.append(
        micro.unit_solve_combat(med, Action(target, True)))
    combat.execute(Point2((100, 0)), MoveType.Assault)
    assert observed[0].position.x > 95


def test_a_healer_does_not_continue_the_old_assault_after_losing_its_ground_body():
    combat, rules, micro, med, _ = setup()
    combat.get_all_units = lambda: Units([med], micro.ai)
    rules.mission_units = (med,)
    rules.support_ground_expected = True
    observed = []
    rules.handle_groups_func = lambda manager, target, mode: observed.append(
        micro.unit_solve_combat(med, Action(target, True)))
    combat.execute(Point2((100, 0)), MoveType.Assault)
    assert observed[0].position == med.position


def test_new_explicit_order_clears_ground_escort_history():
    from tests.unit.test_combat_execution import mission

    _, rules, _, _, _ = setup()
    act = mission()
    act._micro_rules = rules
    rules.support_ground_expected = True
    act.update_order("attack", "zone_10", False, 1)
    assert rules.support_ground_expected is False
