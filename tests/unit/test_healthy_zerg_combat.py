"""Healthy mobile fighters keep real weapon/mission/dispatch behavior.

Native Unit metadata is copied from the committed98745 snapshot. This is an
offline command-contract test, not a claim of native cast or damage success.
"""
import json
from math import hypot
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()
from sc2.data import Alliance, Attribute, CloakState, DisplayType, Race
from sc2.game_data import UnitTypeData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import common_pb2, data_pb2, raw_pb2
from sharpy.combat import Action, GenericMicro, MoveType, NoAction
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.general.extended_power import ExtendedPower
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.backends.sharpy.micro import build_combat_micro_rules

SNAPSHOT = Path(__file__).resolve().parents[2] / "data/sc2/snapshots/5.0.17.98745_7360F2797C4A59583C27507DFCCC48C6"
DATA = {u["unit_id"]: u for u in json.loads((SNAPSHOT / "units.json").read_text())["units"]}
LIFE = json.loads((SNAPSHOT / "runtime_stats.json").read_text())["units"]
KINDS = [U.ZERGLING, U.HYDRALISK, U.ULTRALISK]


def dispatch(monkeypatch, kind, *, health=1., retreat=None, burrowed=False, ready=()):
    ai = NS(time=10., realtime=False, unit_command_uses_self_do=True,
        state=NS(game_loop=100, upgrades=set(), visibility=NS(data_numpy=np.full((64, 64), 2, dtype=np.uint8))),
        _game_data=NS(unit_types={}, units={}), in_pathing_grid=lambda _: True)
    ai._distance_squared_unit_to_unit = lambda a, b: a.position.distance_to(b.position) ** 2
    ai.distance_math_hypot = lambda a, b: hypot(a[0] - b[0], a[1] - b[1])
    ai._distance_units_to_pos = lambda units, point: [u.distance_to(point) for u in units]
    if burrowed:
        kind = getattr(U, kind.name + "BURROWED")

    def native(tag, native_kind, point, fraction=1.):
        row = DATA[native_kind.value]
        ai._game_data.units[native_kind.value] = UnitTypeData(None, data_pb2.UnitTypeData(
            unit_id=native_kind.value, name=row["name"], armor=row["armor"],
            attributes=[Attribute[attr].value for attr in row["attributes"]],
            movement_speed=row["movement_speed"], sight_range=row["sight_range"],
            weapons=[data_pb2.Weapon(type={"Ground": 1, "Air": 2, "Any": 3}[weapon["targets"]],
                damage=weapon["damage"], attacks=weapon["attacks"], range=weapon["range"], speed=weapon["speed"])
                for weapon in row["weapons"]]))
        hp = LIFE[str(native_kind.value)]["health_max"]
        return Unit(raw_pb2.Unit(tag=tag, unit_type=native_kind.value, owner=1 if tag == 1 else 2,
            alliance=(Alliance.Self if tag == 1 else Alliance.Enemy).value,
            pos=common_pb2.Point(x=point[0], y=point[1]), health=hp * fraction,
            health_max=hp, build_progress=1, radius=.5, weapon_cooldown=0,
            is_burrowed=burrowed if tag == 1 else False,
            display_type=DisplayType.Visible.value, cloak=CloakState.NotCloaked.value), ai)

    actor, enemy = native(1, kind, (20, 20), health), native(2, U.MARINE, (20.7, 20))
    ai.units, ai.enemy_units = Units([actor], ai), Units([enemy], ai)
    ai.enemy_structures = Units([], ai)
    values = UnitValue()
    rules = build_combat_micro_rules(terran_formation="roles")
    rules.ai, rules.unit_values = ai, values
    rules.formation_context = {"tags": {actor.tag}, "goal": (40, 20)}
    micro = rules.unit_micros[kind]
    micro.ai, micro.client, micro.unit_values = ai, NS(game_step=10), values
    micro.engaged_power = ExtendedPower(values)
    micro.cache = NS(enemy_in_range=lambda point, radius: ai.enemy_units.closer_than(radius, point))
    micro.knowledge = NS(unit_cache=micro.cache, enemy_race=Race.Terran)
    micro.cd_manager = NS(is_ready=lambda tag, ability: ability in ready, used_ability=lambda *_: None)
    micro.pather = NS(find_path=lambda start, target, _: target,
        find_influence_ground_path=lambda start, target, _: target)
    micro.cyclone_dodge = False
    original = micro.unit_solve_combat
    actions, emitted = [], []

    def solve(unit, command):
        result = rules.solve_unit_action(micro, unit, command, original)
        actions.append(result)
        return result

    micro.unit_solve_combat = solve
    group = NS(units=ai.units, ground_units=ai.units, center=actor.position,
               power=ExtendedPower(values), closest_target_group=lambda _: None)
    combat = object.__new__(GroupCombatManager)
    combat.ai, combat.unit_values, combat.pather = ai, values, micro.pather
    combat.rules, combat.enemy_groups, combat._debug = rules, [], False
    native_command = Action.to_commmand

    def record(action, unit):
        command = native_command(action, unit)
        emitted.append(command)
        return command

    monkeypatch.setattr(Action, "to_commmand", record)
    goal = Point2((10, 20)) if retreat is not None else Point2((40, 20))
    combat.action_to(group, goal, retreat or MoveType.Assault, retreat is None)
    assert len(actions) == 1
    return actor, enemy, micro, actions[0], emitted, goal


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("health", [.8, 1.])
def test_healthy_mobile_ready_fighter_dispatches_current_target_attack(monkeypatch, kind, health):
    actor, enemy, micro, _, emitted, _ = dispatch(monkeypatch, kind, health=health)
    assert actor.weapon_cooldown == 0 and actor.can_attack_ground and actor.target_in_range(enemy)
    baseline = GenericMicro.unit_solve_combat(micro, actor, Action(Point2((40, 20)), True))
    assert baseline.is_attack and baseline.target is enemy
    assert len(emitted) == 1 and emitted[0].ability == A.ATTACK and emitted[0].target is enemy


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("health", [.6, .7])
def test_existing_midhealth_mobile_firing_contract_stays_unchanged(monkeypatch, kind, health):
    _, enemy, _, _, emitted, _ = dispatch(monkeypatch, kind, health=health)
    assert len(emitted) == 1 and emitted[0].ability == A.ATTACK and emitted[0].target is enemy


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("retreat", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_explicit_retreat_keeps_movement_even_with_a_ready_target(monkeypatch, kind, retreat):
    _, _, _, result, emitted, goal = dispatch(monkeypatch, kind, retreat=retreat)
    assert not result.is_attack
    assert len(emitted) == 1 and emitted[0].ability in {A.MOVE, A.MOVE_MOVE} and emitted[0].target == goal


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("available", [False, True])
def test_healthy_burrowed_recovery_still_surfaces_or_waits(monkeypatch, kind, available):
    up = getattr(A, "BURROWUP_" + kind.name)
    _, _, _, result, emitted, _ = dispatch(monkeypatch, kind, health=.8, burrowed=True,
                                          ready=[up] if available else [])
    if available:
        assert result.ability == up and len(emitted) == 1 and emitted[0].ability == up
    else:
        assert isinstance(result, NoAction) and emitted == []


@pytest.mark.parametrize("kind", KINDS)
def test_hurt_mobile_burrow_threshold_and_proposal_stay_unchanged(monkeypatch, kind):
    down = getattr(A, "BURROWDOWN_" + kind.name)
    _, _, _, result, emitted, _ = dispatch(monkeypatch, kind, health=.2, ready=[down])
    assert result.ability == down and len(emitted) == 1 and emitted[0].ability == down
