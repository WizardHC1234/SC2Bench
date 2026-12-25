"""Local weapon, escort and mission feedback contracts shared by the three races."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from tests.unit.test_combat_execution import UnitStub
from tests.unit.test_ready_shot_priority import actor, setup
from tests.unit.test_zerg_micro import configure
from sc2.data import Race
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sharpy.combat import Action, GenericMicro, MoveType
from sharpy.combat.default_micro_methods import DefaultMicroMethods as Methods
from sharpy.combat.generic_micro import CombatModel
from sharpy.managers.core.unit_value import UnitValue
from sc2bench_env.adapters.llm.tool_results import render_tool_result
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.combat_actions import escort_route
from sc2bench_env.backends.sharpy.micro import _form_change_pending, build_combat_micro_rules
from sc2bench_env.interface.observation_text import group_position_lines
from sc2bench_env.runtime.observation_builder import combat_summary


@pytest.mark.parametrize("melee", [True, False])
def test_in_reach_guard_before_depot_but_keep_a_shot_over_a_chase(melee):
    own, wall, enemy = actor(), actor(tag=2, point=(1, 0)), actor(tag=3, point=(2, 0))
    wall.type_id, wall.is_structure, wall.build_progress = U.SUPPLYDEPOT, True, 1.
    wall.can_attack, wall.ground_range, wall.air_range = False, 0, 0
    own.orders = [NS(target=wall.tag)]
    if melee:
        own.ground_range = 1.5
    micro = setup(own, [wall, enemy])
    micro.knowledge = NS(enemy_race=Race.Terran)
    method = Methods.melee_focus_fire if melee else Methods.focus_fire
    command = Action(Point2((40, 0)), True)
    assert method(micro, own, command, None).target is enemy
    assert micro.focus_fired == {enemy.tag: 6}
    enemy.position = Point2((own.ground_range + 2, 0))
    assert method(micro, own, command, None).target is wall
    enemy.position = Point2((2, 0))
    wall.type_id = U.BUNKER
    assert method(micro, own, command, None).target is wall


def test_projected_damage_counts_shields_and_excludes_pursuit_and_reload():
    own, first, second = actor(), actor(tag=2, point=(3, 0)), actor(tag=3, point=(4, 0))
    first.health, first.shield = 1, 5
    micro = setup(own, [first, second])
    command = Action(Point2((40, 0)), True)
    micro.focus_fired[first.tag] = 5
    own.weapon_cooldown = 16
    assert micro.focus_fire(own, command, None).target is first
    assert micro.focus_fired == {first.tag: 5}
    micro.focus_fired[first.tag] = 6
    assert micro.focus_fire(own, command, None).target is second
    own.weapon_cooldown = 0
    first.position, second.position = Point2((7, 0)), Point2((7, 1))
    micro.focus_fire(own, command, None)
    assert micro.focus_fired == {first.tag: 6}


@pytest.mark.parametrize("cooldown,claim", [(0, True), (5, True), (10, True), (11, False)])
def test_time_to_fire_uses_the_micro_update_window(cooldown, claim):
    own, enemy = actor(), actor(tag=2, point=(3, 0))
    micro = setup(own, [enemy])
    micro.client = NS(game_step=10)
    own.weapon_cooldown = cooldown
    micro.focus_fire(own, Action(Point2((15, 0)), True), None)
    assert bool(micro.focus_fired) == claim


def test_reload_movement_uses_enemy_fighter_instead_of_a_harmless_structure():
    own, wall, enemy = actor(), actor(tag=2, point=(2, 0)), actor(tag=3, point=(5, 0))
    wall.type_id, wall.is_structure, wall.ground_range = U.SUPPLYDEPOT, True, 0
    micro = setup(own, [wall, enemy], CombatModel.StalkerToStalker)
    micro.ready_to_shoot = lambda _: False
    micro.pather = NS(find_low_inside_ground=lambda origin, target, radius: target)
    own.weapon_cooldown = 15
    command = Action(Point2((20, 0)), True)
    assert micro.unit_solve_combat(own, command).target == enemy.position
    assert command.target == Point2((20, 0))


@pytest.mark.parametrize("kind,upgrade,bonus", [
    (U.HYDRALISK, UpgradeId.EVOLVEGROOVEDSPINES, 1),
    (U.PHOENIX, UpgradeId.PHOENIXRANGEUPGRADE, 2),
])
def test_weapon_upgrade_only_changes_the_owners_active_weapons(kind, upgrade, bonus):
    values = UnitValue()
    values.ai = NS(state=NS(upgrades={upgrade}))
    own = UnitStub(1, kind, is_mine=True, air_range=5, ground_range=0 if kind == U.PHOENIX else 5)
    assert values.air_range(own) == 5 + bonus
    assert values.ground_range(own) == (0 if kind == U.PHOENIX else 6)
    own.is_mine = False
    assert values.air_range(own) == 5


@pytest.mark.parametrize("kind", [U.RAVEN, U.OBSERVER, U.WARPPRISM, U.OVERSEER])
def test_escort_stays_with_local_armed_peers_without_capturing_other_orders(kind):
    support = UnitStub(40, kind, (10, 0), flying=True)
    near, far = actor(tag=1, point=(8, 0)), actor(tag=2, point=(60, 0))
    rules = NS(mission_units=(support, near, far), hold_position=False)
    micro = NS(rules=rules, move_type=MoveType.Assault, enemies_near_by=[])
    assert escort_route(micro, support) == (near.position, False)
    for retreat in (MoveType.PanicRetreat, MoveType.DefensiveRetreat):
        micro.move_type = retreat
        assert escort_route(micro, support) == (None, False)
    micro.move_type = MoveType.Assault
    support.cargo_used = 1
    assert escort_route(micro, support) == (None, False)
    support.cargo_used, rules.hold_position = 0, True
    assert escort_route(micro, support) == (None, False)
    rules.hold_position, rules.mission_units = False, (support,)
    assert escort_route(micro, support) == (None, False)


@pytest.mark.parametrize("kind,morph", [
    (U.RAVEN, None), (U.OBSERVER, A.MORPH_SURVEILLANCEMODE),
    (U.WARPPRISM, A.MORPH_WARPPRISMPHASINGMODE), (U.OVERSEER, A.MORPH_OVERSIGHTMODE),
])
def test_lost_escort_avoids_fire_rejoins_replacements_and_yields_to_new_orders(kind, morph):
    from tests.unit.test_protoss_micro import configure as setup_support

    rules = build_combat_micro_rules()
    support = UnitStub(40, kind, (20, 0), flying=True, sight_range=11, detect_range=11, energy=0)
    foe = UnitStub(2, U.MARINE, (24, 0), can_attack_air=True)
    micro = setup_support(rules.unit_micros[kind], [foe], [morph])
    micro.rules = rules
    rules.escorting_attack = True
    rules.mission_units = (support,)
    safe = Point2((14, 0))
    micro.pather = NS(find_weak_influence_air=lambda point, radius: safe)
    order = Action(Point2((100, 0)), True)
    action = micro.unit_solve_combat(support, order)
    assert action.ability is None and action.position == safe
    micro.enemies_near_by = []
    assert micro.unit_solve_combat(support, order).position == support.position
    ally = actor(tag=3, point=(16, 0))
    rules.mission_units = (support, ally)
    assert micro.unit_solve_combat(support, order).position == ally.position
    rules.mission_units = (support,)
    micro.move_type = MoveType.PanicRetreat
    assert micro.unit_solve_combat(support, order).position == order.position
    micro.move_type = MoveType.Assault
    rules.escorting_attack = False
    assert micro.unit_solve_combat(support, order).position == order.position


@pytest.mark.parametrize("kind", [U.ZERGLING, U.HYDRALISK, U.ULTRALISK])
def test_escape_burrow_needs_coverable_danger_and_releases_after_contact(monkeypatch, kind):
    micro = build_combat_micro_rules().unit_micros[kind]
    command = Action(Point2((40, 0)), True)
    monkeypatch.setattr(GenericMicro, "unit_solve_combat", lambda self, unit, order: order)
    unit = UnitStub(1, kind, health_percentage=.2)
    ready = [micro.down_ability, micro.up_ability]
    detector = UnitStub(3, U.RAVEN, (4, 0), flying=True, is_detector=True, detect_range=11)
    threat = UnitStub(2, position=(3, 0))
    for enemies in ([], [UnitStub(2, can_attack_ground=False)], [threat, detector]):
        configure(micro, enemies, ready)
        assert micro.unit_solve_combat(unit, command) is command
    configure(micro, [threat], ready)
    assert micro.unit_solve_combat(unit, command).ability == micro.down_ability
    unit.type_id = micro.burrowed_type
    configure(micro, [], ready)
    assert micro.unit_solve_combat(unit, command).ability == micro.up_ability


@pytest.mark.parametrize("kind", [U.WARPPRISM, U.WARPPRISMPHASING])
def test_warp_prism_finishes_both_directions_of_transform(kind):
    for ability in [A.MORPH_WARPPRISMPHASINGMODE, A.MORPH_WARPPRISMTRANSPORTMODE]:
        unit = UnitStub(1, kind, orders=[NS(ability=NS(exact_id=ability))])
        assert _form_change_pending(unit)


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_current_motion_and_fire_have_separate_owners_in_group_feedback(kind):
    name = kind.name.lower()
    act = NS(_tags=[1, 2, 3], _bound=True, phase="fight")
    demand = NS(action="combat", demand_id="a", group="group_1", units={name: 3},
                style="attack", target="zone_2")
    bot = NS(_macro_tasks=[dict(action="combat", task_id="a", _act=act,
             target=demand.target, style=demand.style, units=demand.units)],
             units=[UnitStub(i, kind, weapon_cooldown=0 if i == 3 else 5) for i in range(1, 5)],
             bench_emergency_defense_tags={2}, adapter=NS(normalize_unit_name=str.lower),
             enemy_units=[], enemy_structures=[], zone_registry=None)
    progress = BenchBot._collect_combat_progress(bot, {name: [1, 2, 3, 4]})
    snapshot = NS(game_time_seconds=60, units={name: 4}, info={"combat_progress": progress})
    row = combat_summary(snapshot, NS(active_demands=lambda: [demand]))["group_1"]
    assert row["weapon_cooldown_active_count"] == 2
    assert row["weapon_cooldowns"] == {"members": {name: 1}, "auto_defense": {name: 1}}
    brief = "\n".join(group_position_lines(row, brief=True))
    detail = render_tool_result("query_army_state", {"groups": {"group_1": row}})
    assert "cooldown" not in brief and "in weapon range" not in brief
    assert detail.count("Active weapon cooldowns") == 2
    assert "automatic defenders" in detail
    for unit in bot.units:
        unit.weapon_cooldown = 0
    assert "weapon_cooldowns" not in BenchBot._collect_combat_progress(bot, {name: [1, 2, 3, 4]})["a"]


def test_waiting_for_cover_is_visible_until_reinforcement_or_retask():
    from sc2bench_env.interface.observation_text import brief_combat_lines, combat_lines

    rules = build_combat_micro_rules()
    rules.escorting_attack = True
    rules.waiting_escorts.add(1)
    act = NS(_tags=[1], _bound=True, phase="fight", _micro_rules=rules)
    demand = NS(action="combat", demand_id="a", group="group_1", units={"raven": 1, "marine": 2},
                style="attack", target="zone_2")
    bot = NS(_macro_tasks=[dict(action="combat", task_id="a", _act=act, target=demand.target,
                               style=demand.style, units=demand.units)],
             units=[UnitStub(1, U.RAVEN, flying=True, weapon_cooldown=-1)], bench_emergency_defense_tags=set(),
             adapter=NS(normalize_unit_name=str.lower), enemy_units=[], enemy_structures=[], zone_registry=None)

    def check(waiting):
        live = {u.type_id.name.lower(): [u.tag] for u in bot.units}
        progress = BenchBot._collect_combat_progress(bot, live)
        snapshot = NS(game_time_seconds=60, units=dict.fromkeys(live, 1), info={"combat_progress": progress})
        groups = combat_summary(snapshot, NS(active_demands=lambda: [demand]))
        for text in ("\n".join(brief_combat_lines(groups)), "\n".join(combat_lines(groups)),
                     render_tool_result("query_army_state", {"groups": groups})):
            assert text.count("paused for lack of armed support") == int(waiting)
            if waiting:
                assert "No basic attacks" not in text

    check(True)
    rules.escorting_attack = False
    check(False)
    rules.escorting_attack = True
    bot.bench_emergency_defense_tags.add(1)
    check(False)
    bot.bench_emergency_defense_tags.clear()
    act._tags.append(2)
    bot.units.append(UnitStub(2, U.MARINE, weapon_cooldown=0))
    check(False)


@pytest.mark.parametrize("position,blocked", [
    ((1.5, 0), False), ((1.3, 0), True), ((1.2, 1.2), True), ((1.4, 1.4), False),
])
def test_turret_space_accounts_for_square_footprint(position, blocked):
    from sc2bench_env.backends.sharpy.terran_micro import MicroRavenSupport

    marine = NS(position=Point2(position), radius=.375)
    assert MicroRavenSupport._blocks_turret(Point2((0, 0)), marine) is blocked


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.STALKER, U.HYDRALISK])
def test_defense_prepares_skills_for_dispatched_members_before_combat(kind):
    from tests.unit.test_home_emergency_defense import scene, run

    act, _, _, _, _, calls = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=3)
    prepared = []

    async def prepare(units, ai):
        assert not calls
        prepared.append(units.tags)

    act.combat.default_rules = NS(prepare_combat=prepare)
    run(act)
    assert calls and prepared == [set(tags) for tags, _, _ in calls]


def test_only_selected_ravens_query_for_turret_placement():
    rules = build_combat_micro_rules()
    raven = UnitStub(1, U.RAVEN, energy=50, flying=True)
    group = [UnitStub(2, U.STALKER), UnitStub(3, U.HYDRALISK), UnitStub(4, U.MARINE)]
    queries = []

    async def prepare(units, ai):
        queries.append(units)

    rules.unit_micros[U.RAVEN].prepare = prepare
    asyncio.run(rules.prepare_combat(group, NS()))
    asyncio.run(rules.prepare_combat(group + [raven], NS()))
    assert queries == [[raven]]


def test_two_ravens_do_not_double_cast_into_one_packed_group():
    from tests.unit.test_terran_micro import enemy, configure as configure_raven

    missile = A.EFFECT_ANTIARMORMISSILE
    group = [enemy(i, position=(6, .2 * i)) for i in range(3, 9)]
    micro = build_combat_micro_rules().unit_micros[U.RAVEN]
    configure_raven(micro, group, [missile])
    attack = Action(Point2((20, 0)), False)
    raven, other = (UnitStub(i, U.RAVEN, energy=140, flying=True) for i in (1, 2))
    assert micro.unit_solve_combat(raven, attack).ability == missile
    assert micro.unit_solve_combat(other, attack).ability is None
    micro.ai.time += 4
    assert micro.unit_solve_combat(other, attack).ability == missile


@pytest.mark.parametrize("buff,landed", [(279, False), (300, True)])
def test_raven_effect_on_verified_patch(buff, landed):
    from sc2bench_env.backends.sharpy.compat import has_antiarmor_debuff

    foe = NS(_proto=NS(buff_ids=[buff]), has_buff=lambda ability: ability.value == buff)
    assert has_antiarmor_debuff(foe, "5.0.17.98745") is landed
    assert not has_antiarmor_debuff(foe, "unknown")


def test_ghost_snipe_waits_for_a_break_in_incoming_damage(monkeypatch):
    from tests.unit.test_terran_micro import enemy, configure as configure_terran

    micro = build_combat_micro_rules().unit_micros[U.GHOST]
    target = enemy()
    target.is_biological = True
    configure_terran(micro, [target], [A.EFFECT_GHOSTSNIPE])
    ghost = UnitStub(1, U.GHOST, health=90, energy=50, orders=[], is_cloaked=False)
    micro.ai._units_previous_map = {1: NS(health=105)}
    order = Action(Point2((9, 0)), True)
    monkeypatch.setattr(GenericMicro, "unit_solve_combat", lambda self, unit, command: command)
    assert micro.unit_solve_combat(ghost, order) is order
    micro.ai._units_previous_map[1].health = 90
    assert micro.unit_solve_combat(ghost, order).ability == A.EFFECT_GHOSTSNIPE


@pytest.mark.parametrize("pair", [(U.MARINE, U.MARAUDER), (U.STALKER, U.IMMORTAL), (U.ROACH, U.HYDRALISK)])
@pytest.mark.parametrize("shared_handler", [True, False])
def test_mixed_volley_shares_claims_only_within_one_group_update(pair, shared_handler):
    from sharpy.combat.group_combat_manager import GroupCombatManager

    a, b = actor(), actor(tag=2)
    a.type_id, b.type_id = pair
    hurt, other = actor(tag=3, point=(2, 0)), actor(tag=4, point=(4, 0))
    hurt.health, hurt.shield_health_percentage = 6, .1
    for u in [a, b]:
        u.orders = [NS(target=hurt.tag)]
        u.attack = lambda target, u=u: u.commands.append(target.tag)

    def handler():
        h = setup(a, [hurt, other])
        h.engaged_power = NS(clear=lambda: None)
        h.group_solve_combat = lambda units, command: command
        h.unit_solve_combat = lambda unit, command: h.focus_fire(unit, command, {U.MARINE: 10})
        return h

    first = handler()
    second = first if shared_handler else handler()
    manager = object.__new__(GroupCombatManager)
    manager.ai, manager.unit_values, manager._debug = first.ai, first.unit_values, False
    manager.pather = NS(find_path=lambda start, target, _: target)
    manager.rules = NS(unit_micros={pair[0]: first, pair[1]: second}, generic_micro=first,
                       init_group_func=lambda *_: None, focus_fire_func=Methods.focus_fire)
    manager.enemy_groups = []
    group = NS(units=[a, b], ground_units=[a, b], center=a.position, power=None)
    for _ in range(2):
        manager.attack_to(group, Point2((40, 0)), MoveType.Assault)
    assert a.commands == [hurt.tag, hurt.tag]
    assert b.commands == [other.tag, other.tag]
    # No alternative in reach. Native attacks must still finish a survivor.
    other.position = Point2((20, 0))
    manager.attack_to(group, Point2((40, 0)), MoveType.Assault)
    assert b.commands[-1] == hurt.tag
