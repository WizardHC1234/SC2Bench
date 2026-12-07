"""Observed Terran acquisition/channel orders survive the final station guard."""
from types import SimpleNamespace as NS

import pytest

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, GenericMicro, MoveType, NoAction
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from sc2bench_env.backends.sharpy.terran_micro import MicroGhost, MicroCyclone
from tests.unit.test_combat_execution import UnitStub
from tests.unit.test_terran_micro import configure


CHANNELS = [(MicroGhost, U.GHOST, A.EFFECT_GHOSTSNIPE),
            (MicroCyclone, U.CYCLONE, A.LOCKON_LOCKON)]


def scene(cls, kind, ability, formation, compact=False):
    micro = configure(cls())
    unit = UnitStub(1, kind, position=(30, 10), health=100, health_max=100,
                    orders=[NS(ability=NS(id=ability), target=2)],
                    energy=0, is_cloaked=False)
    micro.ai.units = Units([unit], micro.ai)
    # A current visible target can be in spell range but outside either
    # unit's weapon reach and outside the defended station.
    target_kind, distance, hp = (U.MARINE, 6.5, 45) if kind == U.CYCLONE else (U.MARAUDER, 8, 125)
    target = UnitStub(2, target_kind, position=(30 + distance, 10),
                      health=hp, health_max=hp, can_attack_ground=True,
                      can_attack_air=False)
    micro.ai.all_enemy_units = Units([target], micro.ai)
    micro.ai.workers = Units([], micro.ai)
    micro.ai._macro_tasks = []
    micro.ai.state = NS(game_loop=10)
    micro.focus_fired = {}
    micro.group = NS(units=Units([unit], micro.ai))
    micro.unit_values = NS(real_range=lambda attacker, target: 6)
    rules = MissionMicroRules(terran_formation=formation)
    rules.load_default_methods()
    rules.ai, rules.unit_values = micro.ai, micro.unit_values
    rules.hold_position = True
    rules.compact_station = compact
    rules.return_point = Point2((0, 0))
    rules.boundary = lambda point: point.distance_to(rules.return_point) <= 18
    if formation == "roles":
        rules.formation_context = {"tags": {unit.tag}, "goal": (0, 0)}
    micro.rules = rules
    return micro, unit, rules, Action(rules.return_point, True)


@pytest.mark.parametrize("cls,kind,ability", CHANNELS)
@pytest.mark.parametrize("formation", ["legacy", "roles"])
@pytest.mark.parametrize("compact", [False, True])
def test_observed_channel_outside_station_is_not_replaced_with_movement(cls, kind, ability, formation, compact):
    micro, unit, rules, command = scene(cls, kind, ability, formation, compact)
    result = rules.solve_unit_action(micro, unit, command, micro.unit_solve_combat)
    assert isinstance(result, NoAction)
    assert rules.return_point == Point2((0, 0))
    assert unit.orders[0].ability.id == ability


@pytest.mark.parametrize("cls,kind,ability", CHANNELS)
@pytest.mark.parametrize("formation", ["legacy", "roles"])
def test_explicit_retreat_requests_movement_instead_of_preserving_channel(cls, kind, ability, formation):
    micro, unit, rules, command = scene(cls, kind, ability, formation)
    micro.move_type = MoveType.DefensiveRetreat
    result = rules.solve_unit_action(micro, unit, command, micro.unit_solve_combat)
    assert not isinstance(result, NoAction)
    assert not result.is_attack and result.position == rules.return_point


@pytest.mark.parametrize("cls,kind,ability", CHANNELS)
@pytest.mark.parametrize("formation", ["legacy", "roles"])
def test_unobserved_order_does_not_exempt_ordinary_wait_from_station(cls, kind, ability, formation, monkeypatch):
    micro, unit, rules, command = scene(cls, kind, ability, formation)
    unit.orders = []
    monkeypatch.setattr(GenericMicro, "unit_solve_combat", lambda self, unit, command: NoAction())
    result = rules.solve_unit_action(micro, unit, command, micro.unit_solve_combat)
    assert not isinstance(result, NoAction)
    assert not result.is_attack and result.position == rules.return_point
