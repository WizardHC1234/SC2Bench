"""Offline real Unit -> registered micro -> Mission/GCM -> BenchBot.do contract.

No native/client/API is started. Snapshot98745 metadata and observed UnitOrders
are used; offered abilities are proposals, never asserted engine successes.
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
_ensure_runtime_paths()
from sc2.data import Alliance, Attribute, CloakState, DisplayType, Race
from sc2.game_data import AbilityData, UnitTypeData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import common_pb2, data_pb2, raw_pb2
from sharpy.combat import Action, MoveType, NoAction
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.general.extended_power import ExtendedPower
from sharpy.knowledges import KnowledgeBot
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.backends.sharpy import micro as micro_module, zerg_micro, gather as gather_module
from sc2bench_env.backends.sharpy.acts import ActCombatMission
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.races.zerg import ZergAdapter

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "data/sc2/snapshots/5.0.17.98745_7360F2797C4A59583C27507DFCCC48C6"
META = {row["unit_id"]: row for filename, key in [("units.json", "units"), ("buildings.json", "buildings")]
        for row in json.loads((SNAPSHOT / filename).read_text())[key]}
LIFE = json.loads((SNAPSHOT / "runtime_stats.json").read_text())["units"]
ABILITIES = {row["ability_id"]: row for row in json.loads((SNAPSHOT / "abilities.json").read_text())["abilities"]}


def scene(monkeypatch, *, kind=U.OVERSEERSIEGEMODE, orders=(), ready=(), enemies=True, energy=10,
          retreat=None, station=None, structure=False):
    bot = object.__new__(BenchBot)
    bot.unit_command_uses_self_do = False  # Real Unit methods call actual BenchBot.do.
    bot.actions, bot.unit_tags_received_action = [], set()
    bot._game_data = NS(units={}, unit_types={}, abilities={})
    bot._client = NS(game_step=10)
    bot.state = NS(game_loop=224, upgrades=set(), visibility=NS(data_numpy=np.full((64, 64), 2, dtype=np.uint8)))
    bot.realtime, bot._macro_tasks, bot.bench_combat_tags = False, [], set()
    bot._distance_squared_unit_to_unit = lambda a, b: a.position.distance_to(b.position) ** 2
    bot._distance_units_to_pos = lambda units, point: [unit.distance_to(point) for unit in units]
    for ability in set(orders) | {A.MOVE, A.MOVE_MOVE, A.ATTACK, A.ATTACK_ATTACK, A.HOLDPOSITION_HOLD,
                                 A.MORPH_OVERSIGHTMODE, A.MORPH_OVERSEERMODE,
                                 A.SPAWNCHANGELING_SPAWNCHANGELING, A.CONTAMINATE_CONTAMINATE}:
        row = ABILITIES[ability.value]
        bot._game_data.abilities[ability.value] = AbilityData(None, data_pb2.AbilityData(
            ability_id=ability.value, remaps_to_ability_id=row["remaps_to_ability_id"], target=int(row["target"])))

    def native(tag, kind, point, owner=1, energy=0, orders=()):
        row = META[kind.value]
        bot._game_data.units[kind.value] = UnitTypeData(None, data_pb2.UnitTypeData(
            unit_id=kind.value, name=row["name"], movement_speed=row["movement_speed"],
            sight_range=row["sight_range"], attributes=[Attribute[attr].value for attr in row["attributes"]],
            weapons=[data_pb2.Weapon(type={"Ground": 1, "Air": 2, "Any": 3}[weapon["targets"]],
                damage=weapon["damage"], attacks=weapon["attacks"], range=weapon["range"], speed=weapon["speed"])
                for weapon in row["weapons"]]))
        stats = LIFE[str(kind.value)]
        return Unit(raw_pb2.Unit(tag=tag, unit_type=kind.value, owner=owner,
            alliance=(Alliance.Self if owner == 1 else Alliance.Enemy).value,
            display_type=DisplayType.Visible.value, cloak=CloakState.NotCloaked.value,
            health=stats["health_max"], health_max=stats["health_max"], energy=energy,
            pos=common_pb2.Point(x=point[0], y=point[1]), radius=.5, build_progress=1,
            is_flying=stats["is_flying"],
            orders=[raw_pb2.UnitOrder(ability_id=ability.value) for ability in orders]), bot)

    actor, enemy = native(1, kind, (20, 20), energy=energy, orders=orders), native(2, U.MARINE, (24, 20), owner=2)
    bot.units, bot.enemy_units = Units([actor], bot), Units([enemy] if enemies else [], bot)
    bot.structures = Units([], bot)
    bot.enemy_structures = Units([native(3, U.BARRACKS, (21, 20), owner=2)] if structure else [], bot)
    bot.all_enemy_units = bot.enemy_units + bot.enemy_structures
    values = UnitValue()
    rules = micro_module.build_combat_micro_rules(terran_formation="roles")
    rules.ai, rules.unit_values = bot, values
    if station is not None:
        rules.return_point = Point2(station)
        rules.boundary = lambda point: Point2(point).distance_to(rules.return_point) <= 5
        rules.hold_position = True
    micro = rules.unit_micros.get(kind, rules.generic_micro)
    cache = NS(enemy_in_range=lambda point, reach: bot.all_enemy_units.closer_than(reach, point))
    cooldown = NS(is_ready=lambda tag, ability: ability in ready, used_ability=lambda *_: None, available_dict={})
    bot.knowledge = NS(cooldown_manager=cooldown)
    micro.ai, micro.client, micro.unit_values = bot, bot.client, values
    micro.cache, micro.cd_manager = cache, cooldown
    micro.knowledge = NS(unit_cache=cache, enemy_race=Race.Terran)
    micro.engaged_power = ExtendedPower(values)
    micro.pather = NS(find_path=lambda start, goal, distance: Point2((26, 20)),
                      find_weak_influence_air=lambda point, distance: point)
    captured = []
    original = micro.unit_solve_combat
    def wrapped(unit, command):
        result = rules.solve_unit_action(micro, unit, command, original)
        captured.append(result)
        return result
    micro.unit_solve_combat = wrapped
    def send(ai, command, **kwargs):
        ai.actions.append(command)
        return True
    monkeypatch.setattr(KnowledgeBot, "do", send)
    group = NS(units=bot.units, ground_units=Units([], bot), center=actor.position,
               power=ExtendedPower(values), closest_target_group=lambda _: None)
    combat = object.__new__(GroupCombatManager)
    combat.ai, combat.unit_values, combat.pather = bot, values, micro.pather
    combat.rules, combat.enemy_groups, combat._debug = rules, [], False
    def drive():
        combat.action_to(group, Point2((10, 20)) if retreat is not None else Point2((50, 20)),
                         retreat or MoveType.Assault, retreat is None)
        assert len(captured) == 1
        return captured[0]
    return NS(bot=bot, actor=actor, micro=micro, rules=rules, drive=drive, group=group)


def test_registered_oversight_with_contact_never_dispatches_parent_move(monkeypatch):
    setup = scene(monkeypatch)
    assert setup.actor.type_id == U.OVERSEERSIEGEMODE and setup.actor.movement_speed == 0
    result = setup.drive()
    assert isinstance(result, NoAction)
    assert setup.bot.actions == []


@pytest.mark.parametrize("ability", [A.CONTAMINATE_CONTAMINATE, A.SPAWNCHANGELING_SPAWNCHANGELING])
def test_oversight_keeps_legal_spell_proposal_through_registered_dispatch(monkeypatch, ability):
    setup = scene(monkeypatch, ready=[ability], structure=ability == A.CONTAMINATE_CONTAMINATE,
                  energy=125 if ability == A.CONTAMINATE_CONTAMINATE else 50)
    setup.drive()
    assert [command.ability for command in setup.bot.actions] == [ability]


@pytest.mark.parametrize("mode", [None, MoveType.DefensiveRetreat, MoveType.PanicRetreat])
@pytest.mark.parametrize("available", [False, True])
def test_release_on_no_contact_or_explicit_retreat_precedes_movement(monkeypatch, mode, available):
    setup = scene(monkeypatch, enemies=mode is not None, retreat=mode,
                  ready=[A.MORPH_OVERSEERMODE] if available else [])
    result = setup.drive()
    if available:
        assert [command.ability for command in setup.bot.actions] == [A.MORPH_OVERSEERMODE]
    else:
        assert isinstance(result, NoAction) and setup.bot.actions == []


@pytest.mark.parametrize("kind,ability", [(U.OVERSEER, A.MORPH_OVERSIGHTMODE),
                                        (U.OVERSEERSIEGEMODE, A.MORPH_OVERSEERMODE)])
@pytest.mark.parametrize("path", ["gcm", "direct_do", "march"])
def test_actual_pending_overseer_form_order_blocks_every_new_command(monkeypatch, kind, ability, path):
    setup = scene(monkeypatch, kind=kind, orders=[ability], ready=[A.MORPH_OVERSIGHTMODE])
    assert setup.actor.orders[0].ability.exact_id == ability
    if path == "gcm":
        assert isinstance(setup.drive(), NoAction)
    elif path == "direct_do":
        setup.actor.move(Point2((10, 20)))
    else:
        act = ActCombatMission("attack", "zone_0", {"overseer": 1})
        act.ai = setup.bot
        act._move_mobile(setup.actor, Point2((10, 20)))
    assert setup.bot.actions == []


def test_direct_mission_march_releases_settled_oversight_before_moving(monkeypatch):
    setup = scene(monkeypatch)
    act = ActCombatMission("attack", "zone_0", {"overseer": 1})
    act.ai = setup.bot
    act._move_mobile(setup.actor, Point2((10, 20)))
    assert [command.ability for command in setup.bot.actions] == [A.MORPH_OVERSEERMODE]


def test_home_gather_does_not_own_or_directly_move_excluded_overseer(monkeypatch):
    setup = scene(monkeypatch, enemies=False)
    act = gather_module.PlanHomeGather(ZergAdapter())
    act.ai = setup.bot
    act.home_point = lambda: Point2((10, 20))
    act.home_zone = lambda: None
    act.roles = NS(is_in_role=lambda *_: False)
    assert not act.eligible(setup.actor)
    assert asyncio.run(act.execute())
    assert setup.bot.actions == []


@pytest.mark.parametrize("station,expected", [((20, 20), None), ((10, 20), A.MORPH_OVERSEERMODE)])
def test_station_guard_of_existing_noaction_is_already_safe_inside_and_outside(monkeypatch, station, expected):
    setup = scene(monkeypatch, enemies=False, station=station)
    setup.drive()
    assert [command.ability for command in setup.bot.actions] == ([] if expected is None else [expected])


def test_mobile_overseer_can_enter_oversight_and_can_move_without_contact(monkeypatch):
    setup = scene(monkeypatch, kind=U.OVERSEER, ready=[A.MORPH_OVERSIGHTMODE])
    setup.drive()
    assert [command.ability for command in setup.bot.actions] == [A.MORPH_OVERSIGHTMODE]
    setup = scene(monkeypatch, kind=U.OVERSEER, enemies=False)
    setup.drive()
    assert len(setup.bot.actions) == 1 and setup.bot.actions[0].ability == A.MOVE_MOVE
