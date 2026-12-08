"""Current real98745Unit -> GCM.execute -> registered Viper -> Mission -> BenchDo.

Orders/energy here are offline inputs, not claimed native casts or cancellation.
Every Consume order targets a real own healthy Hatchery in the ordinary range.
"""
from types import SimpleNamespace as NS

import pytest

from sc2.data import Alliance, Attribute, CloakState, DisplayType
from sc2.game_data import AbilityData, UnitTypeData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import common_pb2, data_pb2, raw_pb2
from sharpy.combat import MoveType, NoAction
from sc2bench_env.backends.sharpy.combat_actions import NativeChannelNoAction, SafetyRetreatAction
from sharpy.combat.group_combat_manager import GroupCombatManager
from tests.unit.test_overseer_execution import scene as base_scene, META, LIFE, ABILITIES

CONSUME = A.VIPERCONSUMESTRUCTURE_VIPERCONSUME


def scene(monkeypatch, *, station=False, retreat=None, regroup=True, queued=False,
          active=True, remote_enemy=False, ready=(), energy=80):
    setup = base_scene(monkeypatch, kind=U.VIPER,
        orders=([A.MOVE_MOVE, CONSUME] if queued else [CONSUME]) if active or queued else (),
        enemies=False, energy=energy, station=(0, 20) if station else None)
    bot, actor, micro, rules = setup.bot, setup.actor, setup.micro, setup.rules
    row = META[U.HATCHERY.value]
    bot._game_data.units[U.HATCHERY.value] = UnitTypeData(None, data_pb2.UnitTypeData(
        unit_id=U.HATCHERY.value, name=row["name"], movement_speed=row["movement_speed"],
        sight_range=row["sight_range"], attributes=[Attribute[a].value for a in row["attributes"]]))
    hp = LIFE[str(U.HATCHERY.value)]["health_max"]
    target = Unit(raw_pb2.Unit(tag=3, unit_type=U.HATCHERY.value, owner=1,
        alliance=Alliance.Self.value, display_type=DisplayType.Visible.value,
        cloak=CloakState.NotCloaked.value, health=hp, health_max=hp,
        pos=common_pb2.Point(x=23, y=20), radius=2.5, build_progress=1), bot)
    bot.structures = Units([target], bot)
    bot.workers = Units([], bot)
    if remote_enemy:
        enemy = Unit(raw_pb2.Unit(tag=4, unit_type=U.MARINE.value, owner=2,
            alliance=Alliance.Enemy.value, display_type=DisplayType.Visible.value,
            cloak=CloakState.NotCloaked.value, health=45, health_max=45,
            pos=common_pb2.Point(x=60, y=60), radius=.375, build_progress=1), bot)
        bot.enemy_units = bot.all_enemy_units = Units([enemy], bot)
    if active or queued:
        for order in actor._proto.orders:
            if order.ability_id == CONSUME.value:
                order.target_unit_tag = target.tag
                order.progress = .3
            else:
                order.target_world_space_pos.x = 50
                order.target_world_space_pos.y = 20
    ability = ABILITIES[CONSUME.value]
    bot._game_data.abilities[CONSUME.value] = AbilityData(None, data_pb2.AbilityData(
        ability_id=CONSUME.value, remaps_to_ability_id=ability["remaps_to_ability_id"],
        target=int(ability["target"])))
    micro.cd_manager.is_ready = lambda tag, ability: ability in ready
    assert target.is_mine and target.is_structure and target.is_ready
    assert micro._consume_legal(actor, target, list(bot.structures), [])
    rules.regroup = regroup
    # Exactly one production-style registered wrapper; do not retain the
    # base fixture's convenience action_to capture wrapper.
    original = type(micro).unit_solve_combat.__get__(micro, type(micro))
    trace = []
    def solve(unit, command):
        result = rules.solve_unit_action(micro, unit, command, original)
        trace.append(NS(incoming=command, result=result, move_type=micro.move_type))
        return result
    micro.unit_solve_combat = solve
    combat = GroupCombatManager()
    combat.ai, combat.unit_values, combat.pather = bot, rules.unit_values, micro.pather
    combat.knowledge = NS(unit_values=rules.unit_values, unit_cache=micro.cache, debug=False)
    combat.cache = NS(by_tag=lambda tag: actor if tag == actor.tag else None)
    combat._tags, combat.enemy_groups = [], []
    def drive():
        combat.add_unit(actor)
        goal = Point2((10, 20)) if retreat else Point2((50, 20))
        combat.execute(goal, retreat or MoveType.Assault, rules)
        assert len(trace) == 1
        return trace[0]
    return NS(bot=bot, actor=actor, target=target, micro=micro, rules=rules, trace=trace, drive=drive)


@pytest.mark.parametrize("regroup", [False, True])
@pytest.mark.parametrize("remote_enemy", [False, True])
def test_observed_consume_outside_station_is_not_replaced_by_movement(monkeypatch, regroup, remote_enemy):
    s = scene(monkeypatch, station=True, regroup=regroup, remote_enemy=remote_enemy)
    assert s.actor.orders[0].ability.exact_id == CONSUME
    assert s.actor.orders[0].target == s.target.tag
    trace = s.drive()
    assert isinstance(trace.result, NativeChannelNoAction)
    assert s.bot.actions == []


@pytest.mark.parametrize("regroup", [False, True])
@pytest.mark.parametrize("retreat", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_explicit_retreat_does_not_remain_silent_during_consume(monkeypatch, regroup, retreat):
    s = scene(monkeypatch, regroup=regroup, retreat=retreat)
    trace = s.drive()
    assert trace.incoming.is_attack is False, "Actual execute must deliver the retreat movement contract"
    assert s.bot.actions, "Explicit retreat must submit an action, not silently retain Consume"
    # Native cancellation is deliberately not inferred from a queued MOVE.
    plain = scene(monkeypatch, active=False, regroup=regroup, retreat=retreat)
    plain_trace = plain.drive()
    assert plain_trace.incoming.is_attack is False
    assert not isinstance(plain_trace.result, SafetyRetreatAction)
    assert [command.ability for command in plain.bot.actions] == [A.MOVE_MOVE]
    assert plain.bot.actions[0].target == Point2((10, 20))


@pytest.mark.parametrize("regroup", [False, True])
def test_queued_consume_behind_move_is_not_an_active_channel(monkeypatch, regroup):
    s = scene(monkeypatch, active=False, queued=True, regroup=regroup)
    trace = s.drive()
    assert s.actor.orders[0].ability.id in {A.MOVE, A.MOVE_MOVE}
    assert s.actor.orders[1].target == s.target.tag
    assert not s.micro._consume_in_progress(s.actor)
    assert not isinstance(trace.result, NoAction)


@pytest.mark.parametrize("regroup", [False, True])
def test_observed_consume_without_station_already_leaves_native_order_alone(monkeypatch, regroup):
    s = scene(monkeypatch, regroup=regroup)
    assert isinstance(s.drive().result, NoAction)
    assert s.bot.actions == []


def test_new_consume_proposal_uses_real_own_healthy_building(monkeypatch):
    s = scene(monkeypatch, active=False, energy=10, ready=[CONSUME])
    s.drive()
    assert len(s.bot.actions) == 1 and s.bot.actions[0].ability == CONSUME
    assert s.bot.actions[0].target is s.target
