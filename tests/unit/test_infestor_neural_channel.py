"""Current registered GCM.execute, real Unit/CooldownManager and BenchBot.do.

Only actual observed first orders are protected. Queued and proposed channels
keep the original micro; native cancellation is a separate engine contract.
"""
from types import SimpleNamespace as NS

import pytest

from sc2.data import Alliance, Attribute, CloakState, DisplayType, Race
from sc2.game_data import AbilityData, UnitTypeData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.buff_id import BuffId as B
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import common_pb2, data_pb2, raw_pb2
from sharpy.combat import MoveType
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.general.extended_power import ExtendedPower
from sharpy.managers.core.cooldown_manager import CooldownManager
from sc2bench_env.backends.sharpy.combat_actions import NativeChannelNoAction
from sc2bench_env.backends.sharpy.zerg_micro import MicroInfestorSafe
from tests.unit.test_overseer_execution import ABILITIES, LIFE, META, scene as base_scene


def scene(monkeypatch, *, mode=MoveType.Assault, observed=True, queued=False,
          energy=50, available=(), station=False, formation="roles", enemies=True, enemy_distance=4):
    orders = ([A.MOVE_MOVE, A.NEURALPARASITE_NEURALPARASITE] if queued else
              [A.NEURALPARASITE_NEURALPARASITE] if observed else [])
    setup = base_scene(monkeypatch, kind=U.INFESTOR, orders=orders, energy=energy,
                       station=(10, 20) if station else None, enemies=enemies)
    if enemies:
        setup.bot.enemy_units.first._proto.pos.x = 20 + enemy_distance
    assert isinstance(setup.micro, MicroInfestorSafe)
    for ability in (A.NEURALPARASITE_NEURALPARASITE, A.CANCEL_NEURALPARASITE, A.CANCEL):
        row = ABILITIES[ability.value]
        setup.bot._game_data.abilities[ability.value] = AbilityData(None, data_pb2.AbilityData(
            ability_id=ability.value, remaps_to_ability_id=row["remaps_to_ability_id"], target=int(row["target"])))
    # Controlled target is now an own unit, not an enemy fabricated as still
    # hostile. A separate visible Marine provides real local enemy contact.
    meta, life = META[U.BATTLECRUISER.value], LIFE[str(U.BATTLECRUISER.value)]
    setup.bot._game_data.units[U.BATTLECRUISER.value] = UnitTypeData(None, data_pb2.UnitTypeData(
        unit_id=U.BATTLECRUISER.value, name=meta["name"], movement_speed=meta["movement_speed"],
        sight_range=meta["sight_range"], attributes=[Attribute[a].value for a in meta["attributes"]],
        weapons=[data_pb2.Weapon(type={"Ground": 1, "Air": 2, "Any": 3}[w["targets"]],
            damage=w["damage"], attacks=w["attacks"], range=w["range"], speed=w["speed"]) for w in meta["weapons"]]))
    controlled = Unit(raw_pb2.Unit(tag=3, unit_type=U.BATTLECRUISER.value, owner=1,
        alliance=Alliance.Self.value, display_type=DisplayType.Visible.value, cloak=CloakState.NotCloaked.value,
        health=life["health_max"], health_max=life["health_max"], build_progress=1, radius=1.25,
        pos=common_pb2.Point(x=24, y=20), is_flying=True,
        buff_ids=[B.NEURALPARASITE.value] if observed else []), setup.bot)
    for order in setup.actor._proto.orders:
        if order.ability_id == A.NEURALPARASITE_NEURALPARASITE.value:
            order.target_unit_tag = controlled.tag
    setup.bot.units.append(controlled)
    cooldown = CooldownManager()
    cooldown.knowledge = NS(ai=setup.bot)
    cooldown.available_dict = {} if available is None else {setup.actor.tag: list(available)}
    setup.micro.cd_manager = cooldown
    setup.bot.knowledge.cooldown_manager = cooldown
    setup.micro.pather.find_weak_influence_ground = lambda point, distance: Point2((26, 20))
    setup.micro.pather.find_influence_ground_path = lambda start, goal, *args: goal
    setup.micro.pather.find_path = lambda start, goal, *args: goal
    setup.rules.terran_formation = formation
    values = setup.micro.unit_values
    values.ai, values.knowledge = setup.bot, NS(enemy_race=Race.Terran)
    combat = GroupCombatManager()
    combat.ai, combat.unit_values, combat.pather = setup.bot, values, setup.micro.pather
    combat.knowledge = NS(unit_values=values, unit_cache=setup.micro.cache, debug=False)
    combat.cache = NS(by_tag=lambda tag: setup.bot.units.find_by_tag(tag))
    combat._tags, combat._debug = [], False
    def run():
        setup.bot.actions.clear()
        setup.bot.unit_tags_received_action.clear()
        combat.enemy_groups = combat.group_enemy_units()
        combat.all_enemy_power = ExtendedPower(values)
        for group in combat.enemy_groups:
            combat.all_enemy_power.add_units(group.units)
        combat.add_unit(setup.actor)
        combat.execute(Point2((10, 20)), mode, setup.rules)
        assert combat._tags == []
        return list(setup.bot.actions)
    def observe(*, active, offers):
        setup.bot.state.game_loop += 10
        actor = raw_pb2.Unit(); actor.CopyFrom(setup.actor._proto)
        if not active:
            actor.ClearField("orders")
        setup.actor = Unit(actor, setup.bot)
        setup.bot.units = Units([setup.actor, controlled], setup.bot)
        cooldown.available_dict = {setup.actor.tag: list(offers)}
    setup.run, setup.observe, setup.cooldown = run, observe, cooldown
    return setup


@pytest.mark.parametrize("energy", [0, 50, 100])
@pytest.mark.parametrize("station", [False, True])
def test_active_neural_survives_low_energy_safety_and_station(monkeypatch, energy, station):
    setup = scene(monkeypatch, energy=energy, station=station, enemy_distance=12 if station else 4)
    assert setup.actor.orders[0].ability.exact_id == A.NEURALPARASITE_NEURALPARASITE
    assert setup.cooldown.is_ready(setup.actor.tag, A.NEURALPARASITE_NEURALPARASITE) is False
    assert setup.run() == []


def test_active_neural_survives_no_remaining_hostile_contact(monkeypatch):
    setup = scene(monkeypatch, enemies=False)
    assert setup.run() == []


@pytest.mark.parametrize("offer", [A.CANCEL_NEURALPARASITE, A.CANCEL])
def test_ordinary_assault_does_not_cancel_an_active_channel(monkeypatch, offer):
    setup = scene(monkeypatch, available=[offer])
    assert setup.run() == []


def test_unobserved_neural_proposal_still_reaches_real_dispatch(monkeypatch):
    setup = scene(monkeypatch, observed=False, energy=100, available=[A.NEURALPARASITE_NEURALPARASITE])
    target = raw_pb2.Unit(); target.CopyFrom(setup.bot.units.find_by_tag(3)._proto)
    target.owner, target.alliance = 2, Alliance.Enemy.value
    target.ClearField("buff_ids")
    target = Unit(target, setup.bot)
    setup.bot.units = Units([setup.actor], setup.bot)
    setup.bot.enemy_units.append(target)
    setup.bot.all_enemy_units = setup.bot.enemy_units
    assert setup.micro.unit_values.power(target) > 1
    commands = setup.run()
    assert len(commands) == 1 and commands[0].ability == A.NEURALPARASITE_NEURALPARASITE
    assert commands[0].target.tag == target.tag


@pytest.mark.parametrize("mode", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
@pytest.mark.parametrize("offer", [A.CANCEL_NEURALPARASITE, A.CANCEL])
def test_explicit_retreat_uses_only_offered_specific_neural_cancel(monkeypatch, mode, offer):
    setup = scene(monkeypatch, mode=mode, available=[offer])
    assert setup.bot._game_data.abilities[250].id == A.CANCEL
    commands = setup.run()
    assert len(commands) == 1 and commands[0].ability == A.CANCEL_NEURALPARASITE
    assert commands[0].target is None


@pytest.mark.parametrize("mode", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
@pytest.mark.parametrize("available", [None, []])
def test_active_neural_no_cancel_offer_does_not_assume_move_cancels(monkeypatch, mode, available):
    setup = scene(monkeypatch, mode=mode, available=available)
    assert setup.run() == []


@pytest.mark.parametrize("observed,queued", [(False, False), (True, True)])
def test_unobserved_or_queued_neural_keeps_ordinary_safety(monkeypatch, observed, queued):
    setup = scene(monkeypatch, observed=observed, queued=queued)
    commands = setup.run()
    assert len(commands) == 1 and commands[0].ability in {A.MOVE, A.MOVE_MOVE}
    assert commands[0].target == Point2((26, 20))


@pytest.mark.parametrize("mode", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
@pytest.mark.parametrize("queued", [False, True])
def test_nonactive_channel_does_not_cancel_with_stale_offer(monkeypatch, mode, queued):
    setup = scene(monkeypatch, mode=mode, observed=False, queued=queued, available=[A.CANCEL])
    commands = setup.run()
    assert len(commands) == 1 and commands[0].ability in {A.MOVE, A.MOVE_MOVE}
    assert commands[0].target == Point2((10, 20))


def test_cancel_wait_for_observed_clear_then_move(monkeypatch):
    setup = scene(monkeypatch, mode=MoveType.DefensiveRetreat, available=[A.CANCEL])
    first = setup.run()
    assert len(first) == 1 and first[0].ability == A.CANCEL_NEURALPARASITE
    setup.observe(active=True, offers=[])
    assert setup.run() == []
    setup.observe(active=False, offers=[A.CANCEL])
    last = setup.run()
    assert len(last) == 1 and last[0].ability in {A.MOVE, A.MOVE_MOVE}
