"""Real98745 producer/UnitOrder -> PlanHomeGather -> BenchDo, offline only."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[2]
from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
_ensure_runtime_paths()
from sc2.data import Alliance, Attribute, CloakState, DisplayType
from sc2.game_data import AbilityData, UnitTypeData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import common_pb2, data_pb2, raw_pb2
from sharpy.knowledges import KnowledgeBot
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy import gather as gather_module
from sc2bench_env.backends.sharpy.races.protoss import ProtossAdapter
from sc2bench_env.backends.sharpy.races.protoss_warp import _issue_raw_ability

SNAPSHOT = ROOT / "data/sc2/snapshots/5.0.17.98745_7360F2797C4A59583C27507DFCCC48C6"
META = {row["unit_id"]: row for row in json.loads((SNAPSHOT / "buildings.json").read_text())["buildings"]}
ABILITIES = {row["ability_id"]: row for row in json.loads((SNAPSHOT / "abilities.json").read_text())["abilities"]}
LIFE = json.loads((SNAPSHOT / "runtime_stats.json").read_text())["units"]


def setup(monkeypatch, *, orders=(), available=None, kind=U.GATEWAY):
    bot = object.__new__(BenchBot)
    bot.actions, bot.unit_tags_received_action, bot.bench_combat_tags = [], set(), set()
    bot.state = NS(game_loop=100, upgrades=set())
    bot._game_data = NS(units={}, unit_types={}, abilities={})
    bot.unit_command_uses_self_do = False
    for ability in set(orders) | {A.RALLY_BUILDING, A.RALLY_UNITS, A.MORPH_WARPGATE, A.MORPH_GATEWAY}:
        ability_id = getattr(ability, "value", ability)
        row = ABILITIES[ability_id]
        if ability_id == 4115:
            # Native case09 records this raw morph; the installed library has
            # no enum/AbilityData for it. Keep its real raw UnitOrder intact.
            assert row["link_name"] == "MorphBuildingGatewayWarpGateFree"
            assert ability_id not in A._value2member_map_
            continue
        bot._game_data.abilities[ability_id] = AbilityData(None, data_pb2.AbilityData(
            ability_id=ability_id, remaps_to_ability_id=row["remaps_to_ability_id"], target=int(row["target"])))
    row = META[kind.value]
    bot._game_data.units[kind.value] = UnitTypeData(None, data_pb2.UnitTypeData(
        unit_id=kind.value, name=row["name"], attributes=[Attribute[name].value for name in row["attributes"]]))
    gate = Unit(raw_pb2.Unit(tag=17, unit_type=kind.value, owner=1, alliance=Alliance.Self.value,
        display_type=DisplayType.Visible.value, cloak=CloakState.NotCloaked.value,
        health=LIFE[str(kind.value)]["health_max"], health_max=LIFE[str(kind.value)]["health_max"],
        build_progress=1, is_powered=True, pos=common_pb2.Point(x=20, y=20),
        orders=[raw_pb2.UnitOrder(ability_id=getattr(ability, "value", ability)) for ability in orders]), bot)
    bot.units, bot.structures = Units([], bot), Units([gate], bot)
    bot.knowledge = NS(cooldown_manager=NS(available_dict={} if available is None else {gate.tag: list(available)}))
    def queue(ai, action, **kwargs):
        ai.actions.append(action)
        ai.unit_tags_received_action.add(action.unit.tag)
        return True
    monkeypatch.setattr(KnowledgeBot, "do", queue)
    act = gather_module.PlanHomeGather(ProtossAdapter())
    act.ai = bot
    act.home_point, act.home_zone = lambda: Point2((25, 25)), lambda: None
    act.roles = NS(is_in_role=lambda *_: False)
    return bot, gate, act


@pytest.mark.parametrize("order", [A.MORPH_WARPGATE, A.MORPH_GATEWAY, 4115])
def test_observed_gateway_transition_defers_rally_without_marking_done(monkeypatch, order):
    bot, gate, act = setup(monkeypatch, orders=[order])
    assert gate._proto.orders[0].ability_id == getattr(order, "value", order)
    if order != 4115:
        assert gate.orders[0].ability.exact_id == order
    asyncio.run(act.execute())
    assert bot.actions == [] and gate.tag not in act._rallied_tags


def test_same_frame_raw_free_conversion_is_not_followed_by_rally(monkeypatch):
    bot, gate, act = setup(monkeypatch)
    sent = []
    async def execute(**kwargs):
        sent.append(kwargs)
    bot._client = NS(_execute=execute)
    # Real committed metadata and the actual conversion helper;4115 has no
    # installed AbilityId member, so do not invent one or assert native success.
    assert ABILITIES[4115]["link_name"] == "MorphBuildingGatewayWarpGateFree"
    asyncio.run(_issue_raw_ability(bot, gate, 4115))
    assert sent and gate.tag in bot.unit_tags_received_action
    asyncio.run(act.execute())
    assert bot.actions == [] and gate.tag not in act._rallied_tags


def test_known_native_without_rally_offer_waits_then_retries(monkeypatch):
    bot, gate, act = setup(monkeypatch, available=[A.MORPH_WARPGATE])
    asyncio.run(act.execute())
    assert bot.actions == [] and gate.tag not in act._rallied_tags
    bot.knowledge.cooldown_manager.available_dict[gate.tag] = [A.RALLY_UNITS]
    asyncio.run(act.execute())
    assert [command.ability for command in bot.actions] == [A.RALLY_BUILDING]
    assert gate.tag in act._rallied_tags


def test_explicit_queue_rejection_does_not_consume_rally_retry(monkeypatch):
    bot, gate, act = setup(monkeypatch, available=[A.RALLY_UNITS])
    monkeypatch.setattr(KnowledgeBot, "do", lambda *_args, **_kwargs: False)
    asyncio.run(act.execute())
    assert bot.actions == [] and gate.tag not in act._rallied_tags
    def queue(ai, command, **kwargs):
        ai.actions.append(command)
        return True
    monkeypatch.setattr(KnowledgeBot, "do", queue)
    asyncio.run(act.execute())
    assert [command.ability for command in bot.actions] == [A.RALLY_BUILDING]
    assert gate.tag in act._rallied_tags


@pytest.mark.parametrize("available", [None, [A.RALLY_UNITS], [A.RALLY_BUILDING]])
def test_normal_gateway_rallies_once_with_generic_exact_or_unknown_query(monkeypatch, available):
    bot, gate, act = setup(monkeypatch, available=available)
    asyncio.run(act.execute())
    asyncio.run(act.execute())
    assert [command.ability for command in bot.actions] == [A.RALLY_BUILDING]


def test_training_is_not_mistaken_for_a_gateway_transform(monkeypatch):
    bot, _, act = setup(monkeypatch, orders=[A.GATEWAYTRAIN_ZEALOT], available=[A.RALLY_UNITS])
    asyncio.run(act.execute())
    assert [command.ability for command in bot.actions] == [A.RALLY_BUILDING]


@pytest.mark.parametrize("kind", [U.BARRACKS, U.FACTORY, U.STARPORT])
def test_stale_native_rally_retries_until_confirmed_without_overriding_production(monkeypatch, kind):
    from sc2bench_env.backends.sharpy.races.terran import TerranAdapter

    bot, building, act = setup(monkeypatch, kind=kind)
    act.adapter = TerranAdapter()
    asyncio.run(act.execute())
    target = building._proto.rally_targets.add().point
    target.x, target.y = act.home_point()
    bot.unit_tags_received_action.clear()
    act.home_point = lambda: Point2((50.5, 111.5))
    asyncio.run(act.execute())
    assert [a.target for a in bot.actions] == [Point2((25, 25)), act.home_point()]
    bot.unit_tags_received_action.clear()
    bot.state.game_loop += 1
    asyncio.run(act.execute())
    assert len(bot.actions) == 2
    bot.state.game_loop += gather_module.RALLY_RETRY_LOOPS
    bot.unit_tags_received_action.add(building.tag)
    asyncio.run(act.execute())
    assert len(bot.actions) == 2
    bot.unit_tags_received_action.clear()
    asyncio.run(act.execute())
    assert len(bot.actions) == 3 and bot.actions[-1].target == act.home_point()
    bot.unit_tags_received_action.clear()
    bot.state.game_loop += gather_module.RALLY_RETRY_LOOPS
    target.x, target.y = act.home_point()
    asyncio.run(act.execute())
    assert len(bot.actions) == 3
    building._proto.ClearField("rally_targets")
    asyncio.run(act.execute())
    assert len(bot.actions) == 4


def test_finished_warpgate_is_not_a_home_rally_producer(monkeypatch):
    bot, _, act = setup(monkeypatch, kind=U.WARPGATE)
    asyncio.run(act.execute())
    assert bot.actions == []
