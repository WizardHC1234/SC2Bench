"""Real GCM.execute/handle_groups routing with a registered active Phoenix beam.

No grouping or final route is mocked: real Unit, CombatUnits, clustering,
current PhoenixSafe and BenchBot.do are used. No policy monkeypatch is used.
"""
from types import SimpleNamespace as NS

import pytest

from sc2.data import Alliance, CloakState, DisplayType, Race
from sc2.game_data import AbilityData, UnitTypeData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import common_pb2, data_pb2, raw_pb2
from sharpy.combat import MoveType
from sharpy.combat.default_micro_methods import DefaultMicroMethods
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.general.extended_power import ExtendedPower
from sharpy.managers.core.cooldown_manager import CooldownManager
from tests.unit.test_overseer_execution import ABILITIES, LIFE, META
from tests.unit.test_phoenix_channel_retention import phoenix


def extra_air_enemy(bot):
    kind=U.VIKINGFIGHTER
    meta=META[kind.value]
    bot._game_data.units[kind.value]=UnitTypeData(None,data_pb2.UnitTypeData(
        unit_id=kind.value,name=meta["name"],movement_speed=meta["movement_speed"],sight_range=meta["sight_range"],
        weapons=[data_pb2.Weapon(type={"Ground":1,"Air":2,"Any":3}[w["targets"]],damage=w["damage"],
                    attacks=w["attacks"],range=w["range"],speed=w["speed"]) for w in meta["weapons"]]))
    hp=LIFE[str(kind.value)]["health_max"]
    return Unit(raw_pb2.Unit(tag=3,unit_type=kind.value,owner=2,alliance=Alliance.Enemy.value,
        display_type=DisplayType.Visible.value,cloak=CloakState.NotCloaked.value,health=hp,health_max=hp,
        pos=common_pb2.Point(x=26,y=20),radius=.5,is_flying=True,build_progress=1),bot)


def execute_scene(monkeypatch,branch,mode,available=()):
    setup=phoenix(monkeypatch)
    for ability in (A.CANCEL_GRAVITONBEAM,A.CANCEL):
        row=ABILITIES[ability.value]
        setup.bot._game_data.abilities[ability.value]=AbilityData(None,data_pb2.AbilityData(
            ability_id=ability.value,remaps_to_ability_id=row["remaps_to_ability_id"],target=int(row["target"])))
    cooldown=CooldownManager()
    cooldown.knowledge=NS(ai=setup.bot)
    cooldown.available_dict={setup.actor.tag:list(available)}
    setup.micro.cd_manager=cooldown
    setup.bot.knowledge.cooldown_manager=cooldown
    rules=setup.rules
    if branch=="regroup_off":
        rules.regroup=False
    elif branch=="threshold_zero":
        rules.regroup_percentage=0
    if branch=="local_enemy":
        setup.bot.enemy_units.append(extra_air_enemy(setup.bot))
        setup.bot.all_enemy_units=setup.bot.enemy_units
    values=setup.micro.unit_values
    values.ai=setup.bot
    values.knowledge=NS(enemy_race=Race.Terran)
    combat=GroupCombatManager()
    combat.ai,combat.unit_values,combat.pather=setup.bot,values,setup.micro.pather
    combat.knowledge=NS(unit_values=values,unit_cache=setup.micro.cache,debug=False)
    combat.cache=NS(by_tag=setup.bot.units.find_by_tag)
    combat._tags,combat._debug=[],False
    combat.enemy_groups=combat.group_enemy_units()
    combat.all_enemy_power=ExtendedPower(values)
    for group in combat.enemy_groups:
        combat.all_enemy_power.add_units(group.units)
    routes=[]
    original_move,original_attack=combat.move_to,combat.attack_to
    def move(*args):
        routes.append("move_to")
        return original_move(*args)
    def attack(*args):
        routes.append("attack_to")
        return original_attack(*args)
    combat.move_to,combat.attack_to=move,attack
    combat.add_unit(setup.actor)
    combat.execute(Point2((10,20)),mode,rules)
    assert combat._tags==[]
    assert len(combat.own_groups)==1
    own=combat.own_groups[0]
    local=DefaultMicroMethods.local_enemy_groups(own,combat.enemy_groups,values)
    closest=own.closest_target_group(local)
    assert (closest is not None) is (branch=="local_enemy")
    assert setup.actor.orders[0].ability.exact_id==A.GRAVITONBEAM_GRAVITONBEAM
    return setup,routes


@pytest.mark.parametrize("branch",["regroup_off","threshold_zero","no_closest"])
def test_defensive_retreat_uses_real_move_route_with_observed_beam(monkeypatch,branch):
    setup,routes=execute_scene(monkeypatch,branch,MoveType.DefensiveRetreat)
    assert routes==["move_to"],(branch,routes)
    assert setup.bot.actions==[]


@pytest.mark.parametrize("branch",["regroup_off","threshold_zero","no_closest"])
def test_normal_assault_keeps_attack_route_and_observed_channel(monkeypatch,branch):
    setup,routes=execute_scene(monkeypatch,branch,MoveType.Assault)
    assert routes==["attack_to"]
    assert setup.bot.actions==[]


@pytest.mark.parametrize("branch",["regroup_off","threshold_zero","no_closest"])
def test_panic_retreat_already_uses_move_route(monkeypatch,branch):
    setup,routes=execute_scene(monkeypatch,branch,MoveType.PanicRetreat,available=[A.CANCEL])
    assert routes==["move_to"]
    assert len(setup.bot.actions)==1 and setup.bot.actions[0].ability==A.CANCEL_GRAVITONBEAM


@pytest.mark.parametrize("mode",[MoveType.DefensiveRetreat,MoveType.PanicRetreat,MoveType.Assault])
def test_existing_actual_local_enemy_branch_keeps_its_routes(monkeypatch,mode):
    setup,routes=execute_scene(monkeypatch,"local_enemy",mode,available=[A.CANCEL_GRAVITONBEAM])
    if mode==MoveType.Assault:
        assert routes==["attack_to"] and setup.bot.actions==[]
    else:
        assert routes==["move_to"]
        assert len(setup.bot.actions)==1 and setup.bot.actions[0].ability==A.CANCEL_GRAVITONBEAM
