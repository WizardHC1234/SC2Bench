"""Real Terran solver/mission guard/UnitCommand dispatch fallback contracts.

No native game is started. Native rejection responses are controlled inputs;
they establish recovery behavior, not ability support in every engine build.
"""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from sc2.game_data import UnitTypeData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.unit import Unit
from sc2.unit_command import UnitCommand
from sc2.units import Units
from s2clientprotocol import data_pb2, raw_pb2, sc2api_pb2
from sharpy.combat import Action, GenericMicro, MoveType, NoAction
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.knowledges import KnowledgeBot
from sharpy.managers.core.cooldown_manager import CooldownManager
from sharpy.managers.core.action_manager import ActionManager

from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from sc2bench_env.backends.sharpy.terran_micro import MicroCyclone, MicroHellionSafe
from tests.unit.test_regroup_ready_shot import setup


def scene(kind=U.HELLION, *, formation="roles", building=True, available=()):
    template, _, _, native_unit = setup(move_type=MoveType.Assault)
    actor = native_unit(1, kind)
    template.ai._game_data.units[kind.value] = UnitTypeData(None, data_pb2.UnitTypeData(
        unit_id=kind.value, name=kind.name,
        weapons=[data_pb2.Weapon(type=1, damage=8, attacks=1,
                                range=2 if kind == U.HELLIONTANK else 5, speed=1)],
    ))
    actor.calculate_damage_vs_target = lambda _: (8, 1, 1)
    target_kind = U.SUPPLYDEPOT if building else U.MARINE
    target = native_unit(2, target_kind, x=2)
    if building:
        template.ai._game_data.units[target_kind.value] = UnitTypeData(None, data_pb2.UnitTypeData(
            unit_id=target_kind.value, name=target_kind.name,
            attributes=[data_pb2.Attribute.Structure],
        ))
    bot = object.__new__(BenchBot)
    bot.__dict__.update(template.ai.__dict__)
    bot.actions, bot.unit_tags_received_action = [], set()
    bot.units, bot.structures = Units([actor], bot), Units([], bot)
    bot.enemy_units = Units([] if building else [target], bot)
    bot.enemy_structures = Units([target] if building else [], bot)
    bot.all_enemy_units = Units([target], bot)
    bot._client = NS(game_step=4, _execute=AsyncMock(return_value=NS(action=NS(result=[2]))))
    cooldown = CooldownManager()
    cooldown.knowledge = NS(ai=bot)
    cooldown.available_dict = {actor.tag: [A.ATTACK, *available]}
    action_handler = ActionManager()
    bot.knowledge = NS(ai=bot, cooldown_manager=cooldown, started=True,
                       action_handler=action_handler, iteration=0)
    action_handler.knowledge = bot.knowledge
    micro = MicroCyclone() if kind == U.CYCLONE else MicroHellionSafe()
    for name in ("model", "move_type", "unit_values", "cache", "closest_group", "client"):
        setattr(micro, name, getattr(template, name))
    micro.ai, micro.cd_manager = bot, cooldown
    micro.unit_values.ground_range = lambda unit: unit.ground_range
    micro.unit_values.real_range = lambda unit, enemy: (
        unit.ground_range + unit.radius + enemy.radius
        if unit.can_attack_ground and not enemy.is_flying else 0)
    micro.cyclone_dodge = False
    micro.enemies_near_by = Units([target], bot)
    micro.cache = NS(enemy_in_range=lambda point, distance: micro.enemies_near_by.filter(
        lambda enemy: enemy.distance_to(point) <= distance))
    micro.group = NS(units=bot.units)
    rules = MissionMicroRules(terran_formation=formation)
    rules.load_default_methods()
    rules.ai, rules.unit_values = bot, micro.unit_values
    micro.rules = rules
    micro.original_target = target.position
    combat = GroupCombatManager()
    combat.ai, combat.unit_values = bot, micro.unit_values
    return NS(bot=bot, actor=actor, target=target, micro=micro, rules=rules,
              combat=combat, cooldown=cooldown)


def solve_and_dispatch(s, command=None, *, solver=None):
    command = command or Action(s.target.position, True)
    result = s.rules.solve_unit_action(s.micro, s.actor, command, solver or s.micro.unit_solve_combat)
    result = s.combat.legal_lurker_action(s.actor, result)
    result = s.combat.legal_deployment_action(s.actor, result, command.position)
    result = s.combat.legal_attack_action(s.actor, result, command.position,
                                         attack_move=command.is_attack)
    count = len(s.bot.actions)
    native_command = result.to_commmand(s.actor)
    if isinstance(native_command, UnitCommand):
        s.bot.do(native_command)
    return result, s.bot.actions[count:]


def observe_rejection(s, monkeypatch, *, tag=None, ability=A.LOCKON_LOCKON, result=2):
    """Use the real immediate-result capture and next-frame error merge."""
    s.bot._client._execute = AsyncMock(return_value=NS(action=NS(result=[result])))
    s.bot._capture_action_results()
    request = sc2api_pb2.RequestAction(actions=[sc2api_pb2.Action(action_raw=raw_pb2.ActionRaw(
        unit_command=raw_pb2.ActionRawUnitCommand(
            ability_id=ability.value, unit_tags=[s.actor.tag if tag is None else tag],
            target_unit_tag=s.target.tag)))])
    asyncio.run(s.bot.client._execute(action=request))
    state = NS(game_loop=5, action_errors=[], dead_units=[])
    monkeypatch.setattr(KnowledgeBot, "_prepare_step", lambda self, state, _: setattr(self, "state", state))
    s.bot._prepare_step(state, None)
    assert [(e.unit_tag, e.ability_id, e.result) for e in state.action_errors] == [
        (s.actor.tag if tag is None else tag, ability.value, result)]


@pytest.mark.parametrize("kind", [U.HELLION, U.HELLIONTANK])
@pytest.mark.parametrize("formation", ["legacy", "roles"])
@pytest.mark.parametrize("target_form", ["attack_region", "clear_structure"])
def test_hellion_ground_building_contact_dispatches_attack(kind, formation, target_form):
    s = scene(kind, formation=formation)
    assert s.target.is_structure and s.actor.can_attack_ground
    command = Action(s.target if target_form == "clear_structure" else s.target.position, True)
    result, sent = solve_and_dispatch(s, command)
    assert result.is_attack and result.ability is None
    assert len(sent) == 1 and sent[0].ability in {A.ATTACK, A.ATTACK_ATTACK}
    assert sent[0].target is s.target


def test_empty_attack_route_preserves_attack_move_instead_of_forcing_move():
    s = scene()
    s.micro.enemies_near_by = Units([], s.bot)
    result, sent = solve_and_dispatch(s)
    assert result.is_attack and sent[0].ability in {A.ATTACK, A.ATTACK_ATTACK}


@pytest.mark.parametrize("kind", [U.HELLION, U.HELLIONTANK])
def test_generic_control_can_attack_the_same_in_range_building(kind):
    s = scene(kind)
    assert s.actor.distance_to(s.target) <= s.micro.unit_values.real_range(s.actor, s.target)
    result, sent = solve_and_dispatch(s, solver=lambda unit, command:
                                      GenericMicro.unit_solve_combat(s.micro, unit, command))
    assert result.is_attack and result.target is s.target
    assert sent[0].ability in {A.ATTACK, A.ATTACK_ATTACK}


@pytest.mark.parametrize("kind", [U.HELLION, U.HELLIONTANK])
@pytest.mark.parametrize("move_type", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_explicit_hellion_retreat_still_requests_move(kind, move_type):
    s = scene(kind)
    s.micro.move_type = move_type
    result, sent = solve_and_dispatch(s, Action(s.actor.position.offset((-10, 0)), False))
    assert not result.is_attack and sent[0].ability == A.MOVE_MOVE


@pytest.mark.parametrize("kind,ability", [(U.HELLION, A.MORPH_HELLBAT),
                                        (U.HELLIONTANK, A.MORPH_HELLION)])
def test_observed_hellion_morph_is_not_interrupted_at_dispatch(kind, ability):
    s = scene(kind)
    s.bot._game_data.abilities = {ability.value: NS(id=ability)}
    s.actor._proto.orders.add(ability_id=ability.value)
    result, sent = solve_and_dispatch(s)
    assert isinstance(result, NoAction) and sent == []


def test_hellion_mobile_contact_keeps_existing_hellbat_morph_priority():
    s = scene(building=False, available=[A.MORPH_HELLBAT])
    result, sent = solve_and_dispatch(s)
    assert result.ability == A.MORPH_HELLBAT and sent[0].ability == A.MORPH_HELLBAT


@pytest.mark.parametrize("kind,ability", [(U.HELLION, A.MORPH_HELLBAT),
                                        (U.HELLIONTANK, A.MORPH_HELLION)])
def test_building_contact_uses_weapons_without_a_travel_or_mobile_contact_morph(kind, ability):
    s = scene(kind, available=[ability])
    result, sent = solve_and_dispatch(s)
    assert result.is_attack and result.ability is None
    assert sent[0].ability in {A.ATTACK, A.ATTACK_ATTACK}


def test_empty_hellbat_route_keeps_existing_travel_morph():
    s = scene(U.HELLIONTANK, available=[A.MORPH_HELLION])
    s.micro.enemies_near_by = Units([], s.bot)
    result, sent = solve_and_dispatch(s)
    assert result.ability == A.MORPH_HELLION and sent[0].ability == A.MORPH_HELLION


def test_cyclone_terminal_rejection_immediately_restores_normal_fire(monkeypatch):
    s = scene(U.CYCLONE, building=False, available=[A.LOCKON_LOCKON])
    _, first = solve_and_dispatch(s)
    assert first[0].ability == A.LOCKON_LOCKON
    observe_rejection(s, monkeypatch)
    result, sent = solve_and_dispatch(s)
    assert not isinstance(result, NoAction)
    assert result.ability is None and result.is_attack
    assert sent and sent[0].ability in {A.ATTACK, A.ATTACK_ATTACK}
    assert s.actor.tag not in s.micro.pending_locks


def test_cyclone_same_failed_target_does_not_reenter_pending_loop(monkeypatch):
    s = scene(U.CYCLONE, building=False, available=[A.LOCKON_LOCKON])
    solve_and_dispatch(s)
    observe_rejection(s, monkeypatch)
    # After the original pending deadline, but within one second of rejection:
    # a short bounded backoff must allow ordinary fire rather than another wait.
    s.bot.state.game_loop = 25
    result, sent = solve_and_dispatch(s)
    assert result.ability is None and result.is_attack
    assert sent[0].ability in {A.ATTACK, A.ATTACK_ATTACK}
    assert s.actor.tag not in s.micro.pending_locks


def test_others_lockon_buff_does_not_turn_our_rejection_into_a_confirmed_lock(monkeypatch):
    s = scene(U.CYCLONE, building=False, available=[A.LOCKON_LOCKON])
    solve_and_dispatch(s)
    observe_rejection(s, monkeypatch)
    proto = raw_pb2.Unit()
    proto.CopyFrom(s.target._proto)
    proto.buff_ids.append(BuffId.LOCKON.value)
    s.target = Unit(proto, s.target._bot_object)
    s.micro.enemies_near_by = Units([s.target], s.bot)
    assert s.target.has_buff(BuffId.LOCKON)
    result, sent = solve_and_dispatch(s)
    assert result.ability is None and result.is_attack
    assert sent[0].ability in {A.ATTACK, A.ATTACK_ATTACK}
    assert s.actor.tag not in s.micro.locks
    assert s.actor.tag not in s.micro.pending_locks


@pytest.mark.parametrize("change", ["actor", "target"])
def test_failed_pair_does_not_disable_other_actor_or_new_target(monkeypatch, change):
    s = scene(U.CYCLONE, building=False, available=[A.LOCKON_LOCKON])
    solve_and_dispatch(s)
    observe_rejection(s, monkeypatch)
    # Consume the rejection on its actual actor/target before changing the pair.
    solve_and_dispatch(s)
    s.bot.state.action_errors = []
    s.bot.state.game_loop = 25
    proto = raw_pb2.Unit()
    previous = s.actor if change == "actor" else s.target
    proto.CopyFrom(previous._proto)
    proto.tag = 3
    replacement = Unit(proto, previous._bot_object)
    if change == "actor":
        s.actor = replacement
        s.cooldown.available_dict[s.actor.tag] = [A.ATTACK, A.LOCKON_LOCKON]
    else:
        s.target = replacement
        s.micro.enemies_near_by = Units([s.target], s.bot)
    result, sent = solve_and_dispatch(s)
    assert result.ability == A.LOCKON_LOCKON and sent[0].ability == A.LOCKON_LOCKON


def test_cyclone_same_target_can_retry_after_short_backoff_expires(monkeypatch):
    s = scene(U.CYCLONE, building=False, available=[A.LOCKON_LOCKON])
    solve_and_dispatch(s)
    observe_rejection(s, monkeypatch)
    solve_and_dispatch(s)
    s.bot.state.action_errors = []
    s.bot.state.game_loop = 30  # More than one second after rejection.
    result, sent = solve_and_dispatch(s)
    assert result.ability == A.LOCKON_LOCKON and sent[0].ability == A.LOCKON_LOCKON


@pytest.mark.parametrize("tag,ability", [(99, A.LOCKON_LOCKON), (1, A.EFFECT_GHOSTSNIPE)])
def test_unrelated_rejection_does_not_cancel_an_unconfirmed_lock_wait(monkeypatch, tag, ability):
    s = scene(U.CYCLONE, building=False, available=[A.LOCKON_LOCKON])
    solve_and_dispatch(s)
    observe_rejection(s, monkeypatch, tag=tag, ability=ability)
    result, sent = solve_and_dispatch(s)
    assert isinstance(result, NoAction) and not sent
    assert s.actor.tag in s.micro.pending_locks


def test_cyclone_explicit_retreat_clears_pending_even_after_rejection(monkeypatch):
    s = scene(U.CYCLONE, building=False, available=[A.LOCKON_LOCKON])
    solve_and_dispatch(s)
    observe_rejection(s, monkeypatch)
    s.micro.move_type = MoveType.PanicRetreat
    result, sent = solve_and_dispatch(s, Action(s.actor.position.offset((-10, 0)), False))
    assert not result.is_attack and sent[0].ability == A.MOVE_MOVE
    assert not s.micro.pending_locks and not s.micro.locks


def test_observed_cyclone_acquisition_remains_stronger_than_old_rejection(monkeypatch):
    s = scene(U.CYCLONE, building=False, available=[A.LOCKON_LOCKON])
    solve_and_dispatch(s)
    observe_rejection(s, monkeypatch)
    s.bot._game_data.abilities = {A.LOCKON_LOCKON.value: NS(id=A.LOCKON_LOCKON)}
    proto = raw_pb2.Unit()
    proto.CopyFrom(s.actor._proto)
    proto.orders.add(ability_id=A.LOCKON_LOCKON.value, target_unit_tag=s.target.tag)
    s.actor = Unit(proto, s.actor._bot_object)
    result, sent = solve_and_dispatch(s)
    assert isinstance(result, NoAction) and sent == []


def test_home_micro_backoff_round_trip_is_independent_of_later_branch_mutations():
    s = scene(U.CYCLONE, building=False)
    s.micro.lock_backoff = {1: (2, 1.25)}
    s.bot._home_micro_objects = lambda: [s.micro]
    s.bot._remember_home_micro()
    s.micro.lock_backoff.clear()
    s.bot._restore_home_micro()
    assert s.micro.lock_backoff == {1: (2, 1.25)}
    s.micro.lock_backoff[3] = (4, 9)
    assert s.bot._saved_home_micro[0]["lock_backoff"] == {1: (2, 1.25)}
