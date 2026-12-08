"""Real cached availability, native Unit and registered GCM.execute channel cancellation."""
from types import SimpleNamespace as NS

import pytest

from sc2.data import Race
from sc2.game_data import AbilityData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import data_pb2,raw_pb2
from sharpy.combat import MoveType
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.general.extended_power import ExtendedPower
from sharpy.managers.core.cooldown_manager import CooldownManager
from tests.unit.test_overseer_execution import ABILITIES
from tests.unit.test_phoenix_channel_retention import phoenix


def scene(monkeypatch,*,mode=MoveType.DefensiveRetreat,available=(),station=False,formation="roles"):
    setup=phoenix(monkeypatch,station=station,retreat=mode,formation=formation)
    for ability in (A.CANCEL_GRAVITONBEAM,A.CANCEL):
        row=ABILITIES[ability.value]
        setup.bot._game_data.abilities[ability.value]=AbilityData(None,data_pb2.AbilityData(
            ability_id=ability.value,remaps_to_ability_id=row["remaps_to_ability_id"],target=int(row["target"])))
    cooldown=CooldownManager()
    cooldown.knowledge=NS(ai=setup.bot)
    cooldown.available_dict={} if available is None else {setup.actor.tag:list(available)}
    setup.micro.cd_manager=cooldown
    setup.bot.knowledge.cooldown_manager=cooldown
    values=setup.micro.unit_values
    values.ai,values.knowledge=setup.bot,NS(enemy_race=Race.Terran)
    combat=GroupCombatManager()
    combat.ai,combat.unit_values,combat.pather=setup.bot,values,setup.micro.pather
    combat.knowledge=NS(unit_values=values,unit_cache=setup.micro.cache,debug=False)
    combat.cache=NS(by_tag=lambda tag:setup.bot.units.find_by_tag(tag))
    combat._tags,combat._debug=[],False
    def run():
        setup.bot.actions.clear()
        setup.bot.unit_tags_received_action.clear()
        combat.enemy_groups=combat.group_enemy_units()
        combat.all_enemy_power=ExtendedPower(values)
        for group in combat.enemy_groups:
            combat.all_enemy_power.add_units(group.units)
        combat.add_unit(setup.actor)
        combat.execute(Point2((10,20)),mode,setup.rules)
        return list(setup.bot.actions)
    def observe(*,beam,available):
        setup.bot.state.game_loop+=10
        actor=raw_pb2.Unit();actor.CopyFrom(setup.actor._proto)
        if not beam:
            actor.ClearField("orders")
        setup.actor=Unit(actor,setup.bot)
        setup.bot.units=Units([setup.actor],setup.bot)
        enemy=raw_pb2.Unit();enemy.CopyFrom(setup.bot.enemy_units.first._proto)
        if not beam:
            enemy.ClearField("buff_ids")
        setup.bot.enemy_units=Units([Unit(enemy,setup.bot)],setup.bot)
        setup.bot.all_enemy_units=setup.bot.enemy_units
        cooldown.available_dict={} if available is None else {setup.actor.tag:list(available)}
    setup.run,setup.observe,setup.cooldown=run,observe,cooldown
    return setup


CASES=[
    (MoveType.DefensiveRetreat,A.CANCEL_GRAVITONBEAM,False,"legacy"),
    (MoveType.DefensiveRetreat,A.CANCEL,True,"roles"),
    (MoveType.PanicRetreat,A.CANCEL_GRAVITONBEAM,True,"roles"),
    (MoveType.PanicRetreat,A.CANCEL,False,"legacy"),
]


@pytest.mark.parametrize("mode,offer,station,formation",CASES)
def test_observed_beam_retreat_sends_specific174_not_move(monkeypatch,mode,offer,station,formation):
    setup=scene(monkeypatch,mode=mode,available=[offer],station=station,formation=formation)
    assert setup.bot._game_data.abilities[174].id==A.CANCEL
    assert setup.cooldown.is_ready(setup.actor.tag,offer)
    commands=setup.run()
    assert len(commands)==1 and commands[0].ability==A.CANCEL_GRAVITONBEAM,commands
    assert commands[0].target is None
    assert A.CANCEL_GRAVITONBEAM in setup.cooldown.used_dict[setup.actor.tag]


@pytest.mark.parametrize("available",[None,[]])
def test_active_channel_waits_if_current_cancel_availability_unknown_or_empty(monkeypatch,available):
    setup=scene(monkeypatch,available=available)
    assert not setup.cooldown.is_ready(setup.actor.tag,A.CANCEL_GRAVITONBEAM)
    assert not setup.cooldown.is_ready(setup.actor.tag,A.CANCEL)
    assert setup.run()==[]


@pytest.mark.parametrize("offer",[A.CANCEL_GRAVITONBEAM,A.CANCEL])
def test_assault_keeps_observed_channel_even_when_cancel_available(monkeypatch,offer):
    setup=scene(monkeypatch,mode=MoveType.Assault,available=[offer])
    assert setup.run()==[]


@pytest.mark.parametrize("mode",[MoveType.DefensiveRetreat,MoveType.PanicRetreat])
def test_no_observed_beam_does_not_cast_cancel_even_with_stale_offer(monkeypatch,mode):
    setup=scene(monkeypatch,mode=mode,available=[A.CANCEL])
    setup.observe(beam=False,available=[A.CANCEL])
    commands=setup.run()
    assert len(commands)==1 and commands[0].ability in {A.MOVE,A.MOVE_MOVE}


def test_queued_beam_behind_current_move_does_not_cancel(monkeypatch):
    setup=scene(monkeypatch,available=[A.CANCEL])
    proto=raw_pb2.Unit();proto.CopyFrom(setup.actor._proto)
    proto.ClearField("orders")
    proto.orders.extend([raw_pb2.UnitOrder(ability_id=16),raw_pb2.UnitOrder(ability_id=173,target_unit_tag=2)])
    setup.actor=Unit(proto,setup.bot);setup.bot.units=Units([setup.actor],setup.bot)
    commands=setup.run()
    assert len(commands)==1 and commands[0].ability in {A.MOVE,A.MOVE_MOVE}


@pytest.mark.parametrize("offer",[A.CANCEL_GRAVITONBEAM,A.CANCEL])
def test_cancel_then_wait_for_observed_clear_then_normal_move(monkeypatch,offer):
    setup=scene(monkeypatch,available=[offer])
    first=setup.run()
    assert len(first)==1 and first[0].ability==A.CANCEL_GRAVITONBEAM
    setup.observe(beam=True,available=[])
    assert setup.run()==[]
    setup.observe(beam=False,available=[A.CANCEL])
    last=setup.run()
    assert len(last)==1 and last[0].ability in {A.MOVE,A.MOVE_MOVE}
