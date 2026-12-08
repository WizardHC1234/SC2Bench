"""Observed Phoenix channels through the real registered GCM and BenchBot.do.

Real98745 Unit/UnitOrder fixtures prove dispatch behavior. They do not assert
native cast acceptance or physical channel cancellation from a MOVE proposal.
"""
import pytest

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.buff_id import BuffId as B
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.combat import MoveType
from sc2bench_env.backends.sharpy.combat_actions import NativeChannelNoAction
from sc2bench_env.backends.sharpy.protoss_micro import MicroPhoenixSafe
from tests.unit.test_overseer_execution import scene


def phoenix(monkeypatch, *, observed=True, station=False, retreat=None, formation="roles"):
    setup=scene(monkeypatch,kind=U.PHOENIX,
        orders=[A.GRAVITONBEAM_GRAVITONBEAM] if observed else [],energy=25,
        station=(10,20) if station else None,retreat=retreat)
    enemy=setup.bot.enemy_units.first
    enemy._proto.buff_ids.append(B.GRAVITONBEAM.value)
    if observed:
        setup.actor._proto.orders[0].target_unit_tag=enemy.tag
    setup.micro.pather.find_low_inside_air=lambda *_:Point2((26,20))
    setup.rules.terran_formation=formation
    assert enemy.is_flying and enemy.has_buff(B.GRAVITONBEAM)
    assert setup.actor.distance_to(enemy)==4
    return setup


@pytest.mark.parametrize("formation",["legacy","roles"])
@pytest.mark.parametrize("station",[False,True])
def test_observed_active_beam_survives_registered_solver_and_station(monkeypatch,formation,station):
    setup=phoenix(monkeypatch,formation=formation,station=station)
    assert isinstance(setup.micro,MicroPhoenixSafe)
    result=setup.drive()
    assert isinstance(result,NativeChannelNoAction)
    assert setup.bot.actions==[]


@pytest.mark.parametrize("formation",["legacy","roles"])
def test_unobserved_channel_does_not_disable_existing_air_micro(monkeypatch,formation):
    setup=phoenix(monkeypatch,observed=False,formation=formation)
    setup.drive()
    assert len(setup.bot.actions)==1 and setup.bot.actions[0].ability in {A.MOVE,A.MOVE_MOVE}
    assert setup.bot.actions[0].target==Point2((26,20))


@pytest.mark.parametrize("formation",["legacy","roles"])
@pytest.mark.parametrize("mode",[MoveType.DefensiveRetreat,MoveType.PanicRetreat])
def test_explicit_retreat_waits_for_cancel_offer_during_observed_beam(monkeypatch,formation,mode):
    setup=phoenix(monkeypatch,formation=formation,retreat=mode)
    result=setup.drive()
    assert isinstance(result,NativeChannelNoAction)
    assert setup.bot.actions==[]


def test_queued_beam_after_current_move_is_not_an_active_channel(monkeypatch):
    setup=scene(monkeypatch,kind=U.PHOENIX,
        orders=[A.MOVE_MOVE,A.GRAVITONBEAM_GRAVITONBEAM],energy=25)
    setup.bot.enemy_units.first._proto.buff_ids.append(B.GRAVITONBEAM.value)
    setup.micro.pather.find_low_inside_air=lambda *_:Point2((26,20))
    setup.drive()
    assert len(setup.bot.actions)==1 and setup.bot.actions[0].ability in {A.MOVE,A.MOVE_MOVE}


def test_existing_new_beam_proposal_still_reaches_dispatch(monkeypatch):
    from sc2.game_data import AbilityData
    from s2clientprotocol import data_pb2
    from tests.unit.test_overseer_execution import ABILITIES

    setup=scene(monkeypatch,kind=U.PHOENIX,energy=75)
    row=ABILITIES[A.GRAVITONBEAM_GRAVITONBEAM.value]
    setup.bot._game_data.abilities[A.GRAVITONBEAM_GRAVITONBEAM.value]=AbilityData(None,data_pb2.AbilityData(
        ability_id=A.GRAVITONBEAM_GRAVITONBEAM.value,
        remaps_to_ability_id=row["remaps_to_ability_id"],target=int(row["target"])))
    setup.micro.print=lambda *_:None
    setup.drive()
    assert len(setup.bot.actions)==1
    assert setup.bot.actions[0].ability==A.GRAVITONBEAM_GRAVITONBEAM
    assert setup.bot.actions[0].target.tag==setup.bot.enemy_units.first.tag
