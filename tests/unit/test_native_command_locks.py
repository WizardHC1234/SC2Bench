"""Native command locks also cover auto-defense and worker controllers."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.buff_id import BuffId as B
from sharpy.knowledges import KnowledgeBot
from sharpy.managers.core.cooldown_manager import CooldownManager
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.combat_observation import observe_group_activity


@pytest.mark.parametrize("kind,morph", [
    (U.MARINE, None), (U.STALKER, None), (U.HYDRALISK, None),
    (U.VIKINGASSAULT, A.MORPH_VIKINGASSAULTMODE),
    (U.SIEGETANK, A.SIEGEMODE_SIEGEMODE),
])
def test_locked_member_keeps_vision_but_reserves_no_shots(monkeypatch, kind, morph):
    from tests.unit.test_overseer_execution import scene
    from sharpy.combat import Action, NoAction

    s = scene(monkeypatch, kind=kind, orders=[morph] if morph else [])
    actor = s.actor
    if not morph:
        actor._proto.buff_ids.append(B.GRAVITONBEAM.value)
        actor._proto.is_flying = True
        actor.cache.clear()

    def observe():
        return observe_group_activity([actor], s.bot.enemy_units, [], unit_values=s.micro.unit_values)

    assert isinstance(s.drive(), NoAction)
    assert not s.bot.actions and not s.micro.focus_fired
    assert observe()["visible_enemy_nearby"]["units"] == 1
    assert "target_in_range" not in observe()

    del actor._proto.buff_ids[:]
    del actor._proto.orders[:]
    actor._proto.is_flying = False
    actor.cache.clear()
    assert observe()["target_in_range"]
    if not morph:
        enemy = s.bot.enemy_units.first
        result = s.micro.unit_solve_combat(actor, Action(enemy.position, True))
        assert result.target == enemy and s.micro.focus_fired[enemy.tag] > 0


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_next_shooter_can_finish_target_while_ally_is_lifted(monkeypatch, kind):
    from sc2.unit import Unit
    from s2clientprotocol.raw_pb2 import Unit as RawUnit
    from sharpy.combat import Action
    from tests.unit.test_overseer_execution import scene

    s = scene(monkeypatch, kind=kind)

    def copy_unit(unit, tag):
        raw = RawUnit()
        raw.CopyFrom(unit._proto)
        raw.tag = tag
        return Unit(raw, s.bot)

    shooter = copy_unit(s.actor, 4)
    wounded = s.bot.enemy_units.first
    healthy = copy_unit(wounded, 3)
    healthy._proto.pos.x += .5
    s.bot.enemy_units.append(healthy)
    s.bot.all_enemy_units.append(healthy)
    wounded._proto.health = 4
    wounded.cache.clear()
    s.actor._proto.buff_ids.append(B.GRAVITONBEAM.value)
    s.actor._proto.is_flying = True
    s.actor.cache.clear()
    s.drive()
    result = s.micro.unit_solve_combat(shooter, Action(healthy.position, True))
    assert result.target == wounded
    facts = observe_group_activity([s.actor, shooter], s.bot.enemy_units, [], unit_values=s.micro.unit_values)
    assert facts["target_in_range"]


@pytest.mark.parametrize("kind", [U.SCV, U.PROBE, U.DRONE, U.MARINE, U.IMMORTAL, U.HYDRALISK])
@pytest.mark.parametrize("ability", [A.MOVE, A.MOVE_MOVE])
def test_move_waits_only_for_explicit_lock(monkeypatch, kind, ability):
    parent = MagicMock(return_value=True)
    monkeypatch.setattr(KnowledgeBot, "do", parent)
    bot = object.__new__(BenchBot)
    bot.actions = []
    order = NS(unit=NS(tag=1, type_id=kind, buffs=[], orders=[]), ability=ability)
    manager = CooldownManager()
    bot.knowledge = NS(cooldown_manager=manager)
    manager.ai = NS(all_own_units=[order.unit], get_available_abilities=AsyncMock())
    manager.cache = NS(own=lambda _: [])
    for offers, allowed in [([], True), ([ability], True), ([], False), ([], False), ([ability], True)]:
        manager.ai.get_available_abilities.return_value = [offers]
        asyncio.run(manager.update())
        assert bot.do(order) is allowed
    assert parent.call_count == 3


@pytest.mark.parametrize('kind',[U.SCV,U.PROBE,U.DRONE,U.MARINE,U.STALKER,U.HYDRALISK])
def test_lifted_units_wait_until_released_without_sending_or_deducting(monkeypatch,kind):
    parent=MagicMock(return_value=True);monkeypatch.setattr(KnowledgeBot,'do',parent)
    bot=object.__new__(BenchBot)
    bot.actions=[]
    unit=NS(type_id=kind,buffs=[B.GRAVITONBEAM],orders=[])
    command=NS(unit=unit)
    assert bot.do(command,subtract_cost=True) is False
    parent.assert_not_called()
    unit.buffs=[]
    assert bot.do(command,subtract_cost=True) is True
    assert parent.call_args.kwargs['subtract_cost'] is True


@pytest.mark.parametrize('kind,ability',[(U.VIKINGASSAULT,A.MORPH_VIKINGFIGHTERMODE),
    (U.THOR,A.MORPH_THORHIGHIMPACTMODE),(U.THORAP,A.MORPH_THOREXPLOSIVEMODE)])
def test_auto_defense_cannot_repeat_a_morph_in_progress(monkeypatch,kind,ability):
    parent=MagicMock(return_value=True);monkeypatch.setattr(KnowledgeBot,'do',parent)
    bot=object.__new__(BenchBot)
    bot.actions=[]
    unit=NS(type_id=kind,buffs=[],orders=[NS(ability=NS(id=ability))])
    assert bot.do(NS(unit=unit)) is False
    parent.assert_not_called()
    unit.orders=[]
    assert bot.do(NS(unit=unit)) is True


@pytest.mark.parametrize('kind',[U.MARINE,U.COLOSSUS,U.HYDRALISK])
@pytest.mark.parametrize('ability',[A.ATTACK,A.ATTACK_ATTACK])
def test_temporarily_unavailable_native_attack_waits_and_resumes(monkeypatch,kind,ability):
    parent=MagicMock(return_value=True);monkeypatch.setattr(KnowledgeBot,'do',parent)
    bot=object.__new__(BenchBot);bot.actions=[]
    available={1:[A.MOVE_MOVE,A.STOP_STOP]}
    bot.knowledge=NS(cooldown_manager=NS(available_dict=available))
    unit=NS(type_id=kind,tag=1,buffs=[],orders=[])
    command=NS(unit=unit,ability=ability)
    assert bot.do(command,subtract_cost=True) is False
    parent.assert_not_called()
    available[1]=[A.ATTACK_ATTACK,A.MOVE_MOVE]
    assert bot.do(command,subtract_cost=True) is True
    parent.assert_called_once()


def test_missing_native_ability_query_is_unknown_rather_than_a_disabled_attack(monkeypatch):
    parent=MagicMock(return_value=True);monkeypatch.setattr(KnowledgeBot,'do',parent)
    bot=object.__new__(BenchBot);bot.actions=[]
    bot.knowledge=NS(cooldown_manager=NS(available_dict={}))
    unit=NS(type_id=U.COLOSSUS,tag=1,buffs=[],orders=[])
    assert bot.do(NS(unit=unit,ability=A.ATTACK)) is True
    parent.assert_called_once()


@pytest.mark.parametrize('ability',[A.ATTACK,A.ATTACK_ATTACK])
def test_battlecruiser_specific_attack_offer_allows_generic_attack(monkeypatch,ability):
    parent=MagicMock(return_value=True);monkeypatch.setattr(KnowledgeBot,'do',parent)
    bot=object.__new__(BenchBot);bot.actions=[]
    bot._game_data=NS(abilities={A.ATTACK_BATTLECRUISER.value:NS(id=A.ATTACK)})
    bot.knowledge=NS(cooldown_manager=NS(available_dict={1:[A.ATTACK_BATTLECRUISER,A.MOVE_MOVE]}))
    unit=NS(type_id=U.BATTLECRUISER,tag=1,buffs=[],orders=[])
    assert bot.do(NS(unit=unit,ability=ability)) is True
    parent.assert_called_once()
    parent.reset_mock()
    bot.knowledge.cooldown_manager.available_dict[1]=[A.MOVE_MOVE]
    assert bot.do(NS(unit=unit,ability=ability)) is False
    parent.assert_not_called()


@pytest.mark.parametrize('flying',[False,True])
def test_carrier_can_target_enemies_despite_missing_library_weapon_flags(monkeypatch,flying):
    parent=MagicMock(return_value=True);monkeypatch.setattr(KnowledgeBot,'do',parent)
    bot=object.__new__(BenchBot);bot.actions=[]
    bot.knowledge=NS(cooldown_manager=NS(available_dict={1:[A.ATTACK_ATTACK]}))
    unit=NS(type_id=U.CARRIER,tag=1,buffs=[],orders=[],can_attack_ground=False,can_attack_air=False)
    target=NS(type_id=U.VIKINGFIGHTER if flying else U.MARINE,is_flying=flying)
    command=NS(unit=unit,ability=A.ATTACK,target=target)
    assert bot.do(command) is True
    parent.assert_called_once()
    # A genuinely disabled attack must still be held back.
    parent.reset_mock()
    bot.knowledge.cooldown_manager.available_dict[1]=[A.MOVE_MOVE]
    assert bot.do(command) is False
    parent.assert_not_called()


@pytest.mark.parametrize('ground,air,allowed',[(False,True,True),(True,False,True),(False,False,False)])
def test_colossus_accepts_either_weapon_layer(monkeypatch,ground,air,allowed):
    parent=MagicMock(return_value=True);monkeypatch.setattr(KnowledgeBot,'do',parent)
    bot=object.__new__(BenchBot);bot.actions=[]
    unit=NS(type_id=U.VIKINGFIGHTER,tag=1,buffs=[],orders=[],can_attack_ground=ground,can_attack_air=air)
    target=NS(type_id=U.COLOSSUS,is_flying=False)
    assert bot.do(NS(unit=unit,ability=A.ATTACK,target=target)) is allowed
    assert parent.called is allowed


@pytest.mark.parametrize('role,ability,queued,interrupted',[(6,A.ATTACK,True,True),(0,A.ATTACK,True,False),
    (6,A.EFFECT_INJECTLARVA,True,False),(6,A.ATTACK,False,False)])
def test_actual_defense_command_marks_a_pending_spell_interruption(monkeypatch,role,ability,queued,interrupted):
    def send(ai,action,**kwargs):
        if queued:ai.actions.append(action)
        return True
    monkeypatch.setattr(KnowledgeBot,'do',send)
    bot=object.__new__(BenchBot)
    bot.actions=[]
    unit=NS(type_id=U.QUEEN,tag=1,buffs=[],orders=[])
    cast={'caster':1,'ability':A.EFFECT_INJECTLARVA}
    bot.roles=NS(unit_role=lambda _:role)
    bot._macro_tasks=[{'_act':NS(_pending_cast=cast)}]
    assert bot.do(NS(unit=unit,ability=ability)) is True
    assert bool(cast.get('interrupted_by_combat'))==interrupted
