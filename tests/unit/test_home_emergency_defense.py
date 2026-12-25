"""Free home troops must answer raids on any owned base, without two owners."""
import asyncio
from math import hypot
from types import SimpleNamespace as NS

import pytest
import numpy as np

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.data import Race
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.unit import Unit
from sc2.units import Units
from s2clientprotocol import common_pb2, raw_pb2
from sharpy.managers.core.roles import UnitTask as R, UnitsInRole
from sharpy.managers.core.unit_role_manager import UnitRoleManager
from sharpy.managers.core.unit_value import UnitValue
from sharpy.plans.tactics.zone_defense import PlanZoneDefense
from sharpy.combat.move_type import MoveType
from sc2bench_env.backends.sharpy.defense import PlanZoneDefenseSafe
from sc2bench_env.backends.sharpy.gather import PlanHomeGather
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from sc2bench_env.backends.sharpy.races.terran import TerranAdapter


def scene(*, own_kind=U.MARINE, enemy_kind=U.LIBERATORAG, count=8, parked=0):
    ai = NS(time=1000., state=NS(game_loop=22400, visibility=NS(data_numpy=np.full((200, 200), 2))),
            start_location=Point2((100, 100)),
            bench_group0_tags=set(), bench_combat_tags=set(), bench_bunker_tags=set(),
            unit_tags_received_action=set(), supply_used=60, structures=[],
            get_terrain_height=lambda _: 0, _macro_tasks=[])
    ai.distance_math_hypot = lambda a, b: hypot(a[0] - b[0], a[1] - b[1])
    ai._distance_squared_unit_to_unit = lambda a, b: a.position.distance_to(b.position) ** 2
    ai._distance_units_to_pos = lambda units, point: [u.distance_to(point) for u in units]
    ai._game_data = NS(unit_types={}, units={}, abilities={})

    def native(tag, kind, position, *, enemy=False):
        flying = kind in {U.LIBERATORAG, U.VIKINGFIGHTER, U.CORRUPTOR, U.MUTALISK, U.PHOENIX}
        ground_range = 7 if kind == U.SIEGETANK else 5
        air_range = 0 if kind in {U.SIEGETANK, U.SIEGETANKSIEGED, U.ZEALOT, U.ZERGLING} else 5
        weapons = [NS(type=1, range=ground_range)]
        if air_range:
            weapons.append(NS(type=2, range=air_range))
        ai._game_data.units[kind.value] = NS(
            attributes=[], _proto=NS(weapons=weapons, sight_range=9, movement_speed=2.25))
        return Unit(raw_pb2.Unit(
            tag=tag, unit_type=kind.value, pos=common_pb2.Point(x=position[0], y=position[1]),
            health=100, health_max=100, shield=0, shield_max=0, radius=.5,
            is_flying=flying, build_progress=1, alliance=4 if enemy else 1, display_type=1, cloak=3,
        ), ai)

    own = [native(tag, own_kind, ((106 if parked else 116) + tag / 10, 100)) for tag in range(1, count + 1)]
    own.extend(native(50 + i, U.SIEGETANKSIEGED, (118 + i, 100)) for i in range(parked))
    enemy = native(100, enemy_kind, (91 if parked else 103, 100), enemy=True)
    ai.units, ai.workers = Units(own, ai), Units([], ai)
    ai.all_enemy_units = Units([enemy], ai)
    values = UnitValue()
    values.ai = ai
    cache = NS(by_tag=lambda tag: next((u for u in ai.units if u.tag == tag), None))
    roles = UnitRoleManager()
    roles.ai, roles.cache, roles.unit_values = ai, cache, values
    roles.knowledge, roles.peace_unit_types = NS(unit_values=values, my_race=Race.Terran), []
    roles.roles = [UnitsInRole(i, cache, ai) for i in range(roles.role_count)]
    ai.bench_group0_tags.update(u.tag for u in own)
    roles.set_tasks(R.Reserved, ai.units)

    def zone(center, enemies):
        return NS(center_location=Point2(center), gather_point=Point2((center[0] + 8, center[1])),
                  known_enemy_units=Units(enemies, ai), assaulting_enemies=Units(enemies, ai),
                  is_ours=True, radius=15., last_scouted_center=ai.time,
                  our_workers=ai.workers, our_units=Units([], ai), our_wall=lambda: False,
                  go_mine=lambda _: None)

    main, natural = zone((100, 100), [enemy]), zone((140, 100), [])
    manager = NS(expansion_zones=[main, natural], own_main_zone=main, own_natural=natural)
    calls, queued = [], []

    def dispatch(target, *args):
        calls.append((tuple(queued), target, args))
        queued.clear()

    combat = NS(tags=queued, add_unit=lambda u: queued.append(u.tag), execute=dispatch)
    act = PlanZoneDefenseSafe()
    act.ai, act.roles, act.unit_values, act.zone_manager, act.combat = ai, roles, values, manager, combat
    act.knowledge = NS(ai=ai, my_race=Race.Terran, enemy_race=Race.Terran)
    act.worker_type = U.SCV
    act.defender_tags, act.zone_seen_enemy = {0: [], 1: []}, {0: -10, 1: -10}

    gather = PlanHomeGather(TerranAdapter())
    gather.ai, gather.roles, gather.zone_manager, gather.combat = ai, roles, manager, combat
    gather._micro_started, gather._micro_rules = True, MissionMicroRules()
    gather.home_point = lambda: Point2((136, 100))
    gather.home_zone = lambda: natural
    return act, gather, own, enemy, main, calls


def run(act):
    assert asyncio.run(act.execute()) is True


@pytest.mark.parametrize("enemy_kind", [None, U.SCV])
@pytest.mark.parametrize("offset,mission,pack", [(0, False, False), (9, False, True), (0, True, True)])
def test_release_keeps_only_stationed_home_tanks_deployed(monkeypatch, enemy_kind, offset, mission, pack):
    # The two closer Marines pursue any remaining worker scout.
    act, gather, troops, _, main, _ = scene(
        own_kind=U.MARINE, enemy_kind=enemy_kind or U.MARINE, count=2, parked=1)
    tank = troops[-1]
    ai = act.ai
    ai.race = Race.Terran
    ai.bench_home_gather = gather
    gather.home_point = lambda: tank.position + Point2((offset, 0))
    ai.bench_group0_tags.clear()
    ai.bench_emergency_defense_tags = ai.units.tags
    if mission:
        ai.bench_combat_tags.add(tank.tag)
    if enemy_kind is None:
        main.known_enemy_units = main.assaulting_enemies = ai.all_enemy_units = Units([], ai)
    act.defender_tags[0] = [unit.tag for unit in troops]
    act.roles.set_tasks(R.Defending, ai.units)
    orders = []
    monkeypatch.setattr(Unit, "__call__", lambda u, ability: orders.append((u.tag, ability)))
    run(act)
    assert orders == ([(tank.tag, A.UNSIEGE_UNSIEGE)] if pack else [])
    assert tank.tag not in act.defender_tags[0] and tank.tag not in ai.bench_emergency_defense_tags
    assert (tank.tag in ai.bench_group0_tags) == (not mission)


@pytest.mark.parametrize("kind,order,offset,prior,keep", [
    (U.SIEGETANKSIEGED, "defend", 1, None, True),
    (U.SIEGETANKSIEGED, "defend", 1, 2, True),
    (U.SIEGETANKSIEGED, "defend", 1, 1, False),
    (U.SIEGETANKSIEGED, "defend", 1, .5, False),
    (U.SIEGETANKSIEGED, "defend", 6, 7, False),
    (U.SIEGETANKSIEGED, "attack", 1, 2, False),
    (U.SIEGETANK, "defend", 1, 2, False),
    (U.STALKER, "defend", 1, 2, False),
    (U.HYDRALISK, "defend", 1, 2, False),
])
def test_approach_to_station_does_not_preempt_deployed_guns(kind, order, offset, prior, keep):
    act, _, (unit,), enemy, _, _ = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=1)
    ai = act.ai
    ai.client = NS(game_step=10)
    ai.bench_group0_tags.clear()
    ai.bench_combat_tags.add(unit.tag)
    ai._macro_tasks = [{"_act": NS(style=order, _tags=[unit.tag])}]
    ai._enemy_units_previous_map = {}
    if kind == U.SIEGETANKSIEGED:
        ai._game_data.units[kind.value]._proto.weapons[0].range = 13
    enemy._proto.cloak = 3  # NotCloaked
    reach = act.unit_values.real_range(unit, enemy)
    enemy._proto.pos.x = unit.position.x - reach - offset
    enemy.cache.clear()
    if prior is not None:
        ai._enemy_units_previous_map[enemy.tag] = NS(position=unit.position.offset((-reach - prior, 0)))
    offered, _ = act._offer_emergency_defenders()
    assert (unit.tag not in offered) == keep


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.STALKER, U.HYDRALISK])
def test_only_nearby_troops_join_defense_away_from_rally(kind):
    act, _, own, enemy, main, calls = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=3)
    remote, near, home = own
    act.ai.bench_combat_tags.update((remote.tag, near.tag))
    act.ai.bench_group0_tags.difference_update(act.ai.bench_combat_tags)
    for u in (remote, home):
        u._proto.pos.x = 136
        u.cache.clear()
    run(act)
    assert act.ai.bench_emergency_defense_tags == {near.tag}
    assert all(remote.tag not in tags and home.tag not in tags for tags, _, _ in calls)
    assert home.tag in act.ai.bench_group0_tags


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.STALKER, U.HYDRALISK])
def test_lost_expansion_releases_units_except_actual_weapon_contact(kind):
    act, _, (unit,), enemy, zone, calls = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=1)
    act.zone_manager.own_main_zone = act.zone_manager.own_natural
    act.ai.bench_combat_tags.add(unit.tag)
    act.ai.bench_group0_tags.clear()
    run(act)
    assert act.ai.bench_emergency_defense_tags == {unit.tag}
    zone.is_ours = False
    enemy._proto.pos.x, enemy._proto.cloak = 112, 3
    enemy.cache.clear()
    calls.clear()
    run(act)
    assert calls and calls[-1] == ((unit.tag,), unit.position, (MoveType.Assault,))
    assert act.ai.bench_emergency_defense_tags == {unit.tag}
    enemy._proto.pos.x = 102
    enemy.cache.clear()
    calls.clear()
    run(act)
    assert not act.ai.bench_emergency_defense_tags and not act.defender_tags[0]
    assert not any(tags for tags, _, _ in calls)
    assert unit.tag in act.ai.bench_combat_tags


def test_ground_raid_borrows_nearby_support_and_paces_only_until_it_catches_up():
    act, _, own, _, _, calls = scene(enemy_kind=U.MARAUDER, parked=4)
    tanks = own[-4:]
    run(act)
    selected = set(act.defender_tags[0])
    infantry = selected & act.ai.units(U.MARINE).tags
    assert infantry and selected - infantry == {tanks[0].tag}
    assert set(calls[-1][0]) == {tanks[0].tag}
    assert infantry <= act.ai.bench_emergency_defense_tags
    asyncio.run(act.roles.update())
    tanks[0]._proto.pos.x = 110
    tanks[0].cache.clear()
    run(act)
    assert set(calls[-1][0]) == selected
    assert set(act.defender_tags[0]) == selected
    assert not act._wait_since


@pytest.mark.parametrize("front, support", [
    (U.MARINE, U.SIEGETANK), (U.STALKER, U.IMMORTAL), (U.ROACH, U.HYDRALISK),
    (U.ZEALOT, U.IMMORTAL), (U.ZERGLING, U.HYDRALISK),
])
def test_mixed_defense_waits_only_for_missing_support(front, support):
    act, _, troops, enemy, main, calls = scene(own_kind=front, enemy_kind=U.MARAUDER, count=1, parked=2)
    for unit in troops[1:]:
        unit._proto.unit_type = support.value
        unit.cache.clear()
    act.ai._game_data.units[support.value] = act.ai._game_data.units[U.SIEGETANKSIEGED.value]
    def dispatch():
        act.combat.tags.extend(u.tag for u in troops)
        act._dispatch_defenders(main, [u.tag for u in troops], enemy.position)
        return calls[-1][0]
    assert (troops[0].tag in dispatch()) == (front in {U.STALKER, U.ZEALOT, U.ZERGLING})
    troops[1]._proto.pos.x = 108
    troops[1].cache.clear()
    assert troops[0].tag in dispatch()
    troops[1]._proto.pos.x = 118
    troops[1].cache.clear()
    enemy._proto.pos.x = 102
    enemy.cache.clear()
    assert troops[0].tag in dispatch()


def test_blocked_support_cannot_freeze_defense():
    act, _, own, _, _, calls = scene(enemy_kind=U.MARAUDER, parked=1)
    run(act)
    assert set(calls[-1][0]) == {own[-1].tag}
    for _ in range(2):
        act.ai.time += 4
        run(act)
        assert set(calls[-1][0]) == set(act.defender_tags[0])
        assert own[0].tag in calls[-1][0]


@pytest.mark.parametrize("front,rear", [
    (U.MARINE, U.SIEGETANK), (U.ADEPT, U.IMMORTAL), (U.ROACH, U.HYDRALISK),
])
def test_air_only_contact_releases_ground_formation(front, rear):
    act, _, troops, enemy, main, calls = scene(own_kind=front, enemy_kind=U.MARAUDER, count=1, parked=2)
    act.ai._game_data.units[rear.value] = act.ai._game_data.units[U.SIEGETANKSIEGED.value]
    for u in troops[1:]:
        u._proto.unit_type = rear.value
        u.cache.clear()
    tags = [u.tag for u in troops]
    for flying in (False, True):
        enemy._proto.is_flying = flying
        enemy.cache.clear()
        act.combat.tags.extend(tags)
        act._dispatch_defenders(main, tags, enemy.position)
        assert (troops[0].tag in calls[-1][0]) == flying


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.IMMORTAL, U.ROACH])
@pytest.mark.parametrize("busy", [True, False])
def test_ground_screen_returns_after_air_transition_unless_fighting(kind, busy):
    act, _, troops, enemy, main, calls = scene(own_kind=kind, enemy_kind=U.MUTALISK, count=2)
    ai = act.ai
    ai._game_data.units[kind.value]._proto.weapons = [NS(type=1, range=5)]
    ai.bench_group0_tags.clear()
    ai.bench_emergency_defense_tags = ai.units.tags
    act.roles.set_tasks(R.Defending, ai.units)
    act.defender_tags[0] = list(ai.units.tags)
    for u in troops:
        u._proto.weapon_cooldown = 5 if busy else 0
        u.cache.clear()
    run(act)
    assert set(act.defender_tags[0]) == (ai.units.tags if busy else set())
    assert ai.bench_group0_tags == (set() if busy else ai.units.tags)


@pytest.mark.parametrize("stationed,withdrawing", [(True, False), (False, False), (True, True)])
def test_released_tank_already_at_its_defend_post_does_not_pack(monkeypatch, stationed, withdrawing):
    act, _, troops, _, _, _ = scene(parked=1)
    tank = troops[-1]
    rules = MissionMicroRules()
    rules.hold_position = True
    rules.return_point = tank.position if stationed else tank.position.offset((20, 0))
    rules.boundary = lambda p: True
    act.ai.bench_combat_tags = {tank.tag}
    mission = NS(style="defend", _tags=[tank.tag], _micro_rules=rules)
    act.ai._macro_tasks = [dict(_act=mission, withdrawing=withdrawing)]
    orders = []
    monkeypatch.setattr(Unit, "__call__", lambda u, ability: orders.append(ability))
    act._release_sieged_tank(tank)
    assert orders == ([] if stationed and not withdrawing else [A.UNSIEGE_UNSIEGE])


def test_firing_support_can_cover_the_raid_from_another_side_of_the_base():
    act, _, troops, enemy, main, calls = scene(enemy_kind=U.MARAUDER, count=1, parked=2)
    enemy._proto.pos.x = 121
    enemy.cache.clear()
    for u in troops[1:]:
        u._proto.weapon_cooldown = 25
        u.cache.clear()
    tags = [u.tag for u in troops]
    act.combat.tags.extend(tags)
    act._dispatch_defenders(main, tags, enemy.position)
    assert set(calls[-1][0]) == set(tags)


def test_spacing_changes_at_the_same_position_share_the_wait_limit():
    act, _, troops, _, main, calls = scene(enemy_kind=U.MARAUDER, parked=1)
    def waiting(time, x):
        act.ai.time = 1000 + time
        troops[-1]._proto.pos.x = x
        troops[-1].cache.clear()
        run(act)
        return troops[0].tag not in calls[-1][0]
    assert waiting(0, 118)
    assert not waiting(2, 110)
    assert waiting(5, 118)  # Three seconds marching did not use the last second.
    assert not waiting(6, 118)
    assert not waiting(7, 110)
    assert not waiting(8, 118)
    troops[-1]._proto.unit_type = U.SIEGETANK.value
    troops[-1].cache.clear()
    main.known_enemy_units = main.assaulting_enemies = act.ai.all_enemy_units = Units([], act.ai)
    run(act)
    assert not act._waited


@pytest.mark.parametrize("front_move,rear_move,wait_again", [
    (2, 0, False), (0, 2, False), (.25, .25, False), (2, 2, True),
])
def test_only_a_moving_column_can_regroup_again(front_move, rear_move, wait_again):
    act, _, troops, _, _, calls = scene(enemy_kind=U.MARAUDER, count=2, parked=1)
    run(act)
    assert troops[0].tag not in calls[-1][0]
    act.ai.time += 4
    run(act)
    assert troops[0].tag in calls[-1][0]
    for unit in troops:
        unit._proto.pos.x -= rear_move if unit is troops[-1] else front_move
        unit.cache.clear()
    act.ai.time += 1
    run(act)
    assert (troops[0].tag not in calls[-1][0]) == wait_again


def test_moving_front_rank_holds_only_until_support_catches_up(monkeypatch):
    act, _, own, _, _, calls = scene(enemy_kind=U.MARAUDER, parked=1)
    held = []
    monkeypatch.setattr(Unit, "hold_position", lambda u: held.append(u.tag))
    act.ai._game_data.abilities[A.ATTACK.value] = NS(id=A.ATTACK)
    own[0]._proto.orders.add(ability_id=A.ATTACK.value)
    run(act)
    assert held == [own[0].tag]
    assert own[0].tag not in calls[-1][0]
    own[-1]._proto.pos.x = 110
    own[-1].cache.clear()
    run(act)
    assert own[0].tag in calls[-1][0]
    assert held == [own[0].tag]


def test_loss_of_ground_vision_does_not_split_an_existing_response():
    act, _, own, _, main, calls = scene(enemy_kind=U.MARAUDER, parked=2)
    run(act)
    assert set(calls[-1][0]) == {own[-2].tag}
    main.assaulting_enemies = Units([], act.ai)
    act.ai.time += 0.5
    run(act)
    assert set(calls[-1][0]) == {own[-2].tag}
    assert own[-1].tag in act.ai.bench_group0_tags


def test_infantry_stops_waiting_on_contact_even_if_tank_is_still_behind():
    act, _, own, enemy, _, calls = scene(enemy_kind=U.MARAUDER, parked=1)
    run(act)
    assert set(calls[-1][0]) == {own[-1].tag}
    enemy._proto.pos.x = 102
    enemy.cache.clear()
    run(act)
    assert set(calls[-1][0]) == set(act.defender_tags[0])
    assert own[0].tag in calls[-1][0]
    assert not act._wait_since


def test_support_returns_to_the_home_pool_after_the_raid():
    act, _, own, _, main, _ = scene(enemy_kind=U.MARAUDER, parked=1)
    run(act)
    assert own[-1].tag in act.ai.bench_emergency_defense_tags
    # The moving tank has finished transforming by the time the raid clears.
    own[-1]._proto.unit_type = U.SIEGETANK.value
    own[-1].cache.clear()
    main.known_enemy_units = main.assaulting_enemies = act.ai.all_enemy_units = Units([], act.ai)
    run(act)
    assert not act._wait_since and not act.ai.bench_emergency_defense_tags
    assert act.ai.bench_group0_tags == {u.tag for u in own}


@pytest.mark.parametrize("condition", ["air", "distant", "busy", "mission", "local_contact"])
def test_home_support_is_not_pulled_from_unrelated_tasks(condition):
    kind = U.LIBERATORAG if condition == "air" else U.MARAUDER
    act, _, own, _, _, calls = scene(enemy_kind=kind, parked=1)
    tank = own[-1]
    if condition == "distant":
        tank._proto.pos.x = 178
        tank.cache.clear()
    if condition == "busy":
        act.ai.unit_tags_received_action.add(tank.tag)
    if condition == "mission":
        act.ai.bench_combat_tags.add(tank.tag)
        act.ai.bench_group0_tags.remove(tank.tag)
    if condition == "local_contact":
        enemy = act.ai.all_enemy_units.first
        proto = raw_pb2.Unit()
        proto.CopyFrom(enemy._proto)
        proto.tag, proto.pos.x = 101, 120
        act.ai.all_enemy_units.append(Unit(proto, act.ai))
    run(act)
    assert calls[-1][0] and tank.tag not in act.defender_tags[0]


@pytest.mark.parametrize("origin", ["home", "mission"])
@pytest.mark.parametrize("own_kind, enemy_kind", [
    (U.MARINE, U.LIBERATORAG),
    (U.VIKINGFIGHTER, U.LIBERATORAG),
    (U.STALKER, U.LIBERATORAG),
    (U.HYDRALISK, U.LIBERATORAG),
    (U.CORRUPTOR, U.LIBERATORAG),
    (U.ZEALOT, U.MARINE),
    (U.ZERGLING, U.MARINE),
])
def test_home_pool_answers_main_raid_and_gather_does_not_take_defenders_back(own_kind, enemy_kind, origin):
    act, gather, own, enemy, main, calls = scene(own_kind=own_kind, enemy_kind=enemy_kind)
    if origin == "mission":
        act.ai.bench_combat_tags.update(act.ai.bench_group0_tags)
        act.ai.bench_group0_tags.clear()
        act.ai.unit_tags_received_action.update(u.tag for u in own)
    run(act)
    deployed = set(act.defender_tags[0])
    assert deployed, "Home Reserved troops were invisible to automatic base defense"
    assert all(act.roles.unit_role(u) == R.Defending for u in own if u.tag in deployed)
    assert not deployed & act.ai.bench_group0_tags
    assert act.ai.bench_emergency_defense_tags == deployed
    if origin == "mission":
        assert act.ai.bench_combat_tags == {u.tag for u in own}
    assert any(tags and target == enemy.position for tags, target, _ in calls)
    assert {u.tag for u in gather.pool_units()}.isdisjoint(deployed)
    run(gather)
    assert all(act.roles.unit_role(u) == R.Defending for u in own if u.tag in deployed)
    # The defense ownership survives the next role-manager observation update.
    asyncio.run(act.roles.update())
    run(act)
    assert set(act.defender_tags[0]) == deployed


def test_unneeded_home_troops_stay_reserved_and_ground_only_tanks_do_not_answer_air_raid():
    act, gather, own, enemy, main, calls = scene()
    run(act)
    deployed = set(act.defender_tags[0])
    assert deployed
    unused = [u for u in own if u.tag not in deployed]
    assert unused and all(act.roles.unit_role(u) == R.Reserved for u in unused)
    assert {u.tag for u in unused} <= act.ai.bench_group0_tags

    ground_act, _, tanks, _, _, _ = scene(own_kind=U.SIEGETANK)
    run(ground_act)
    assert not ground_act.defender_tags[0]
    assert all(ground_act.roles.unit_role(u) == R.Reserved for u in tanks)
    assert ground_act.ai.bench_group0_tags == {u.tag for u in tanks}


@pytest.mark.parametrize("protection", ["bunker", "scout", "morph", "economy", "used", "cargo"])
def test_emergency_borrow_preserves_other_owners_and_native_orders(protection):
    act, _, own, _, _, _ = scene()
    protected = own[0]
    if protection == "bunker":
        act.ai.bench_bunker_tags.add(protected.tag)
    elif protection == "scout":
        act.roles.set_task(R.Scouting, protected)
    elif protection in {"morph", "economy"}:
        ability = A.MORPH_LURKER if protection == "morph" else A.EFFECT_INJECTLARVA
        act.ai._game_data.abilities[ability.value] = NS(id=ability)
        protected._proto.orders.add(ability_id=ability.value)
    elif protection == "used":
        act.ai.unit_tags_received_action.add(protected.tag)
    elif protection == "cargo":
        protected._proto.cargo_space_taken = 1
    old_role = act.roles.unit_role(protected)
    run(act)
    assert protected.tag not in act.defender_tags[0]
    assert act.roles.unit_role(protected) == old_role
    assert protected.tag in act.ai.bench_group0_tags
    assert act.defender_tags[0], "The remaining free troops should still defend"


def test_cleared_borrowed_defenders_return_home_even_with_stale_attack_orders():
    act, gather, own, _, main, _ = scene()
    run(act)
    deployed = set(act.defender_tags[0])
    assert deployed
    for unit in own:
        if unit.tag in deployed:
            act.ai._game_data.abilities[A.ATTACK.value] = NS(id=A.ATTACK)
            unit._proto.orders.add(ability_id=A.ATTACK.value, target_unit_tag=100)
    main.known_enemy_units = main.assaulting_enemies = Units([], act.ai)
    act.ai.all_enemy_units = Units([], act.ai)
    run(act)
    assert not act.defender_tags[0]
    assert deployed <= act.ai.bench_group0_tags
    assert deployed <= {u.tag for u in gather.pool_units()}
    assert all(act.roles.unit_role(u) == R.Reserved for u in own)


@pytest.mark.parametrize("new_owner", ["mission", "bunker", "scout"])
def test_return_does_not_reclaim_a_borrowed_unit_taken_by_another_owner(new_owner):
    act, _, own, _, main, _ = scene()
    run(act)
    deployed = set(act.defender_tags[0])
    assert deployed
    transferred = next(u for u in own if u.tag in deployed)
    if new_owner == "mission":
        act.ai.bench_combat_tags.add(transferred.tag)
    elif new_owner == "bunker":
        act.ai.bench_bunker_tags.add(transferred.tag)
        act.roles.set_task(R.Reserved, transferred)
    else:
        act.roles.set_task(R.Scouting, transferred)
    main.known_enemy_units = main.assaulting_enemies = Units([], act.ai)
    act.ai.all_enemy_units = Units([], act.ai)
    run(act)
    assert transferred.tag not in act.ai.bench_group0_tags
    expected = {"mission": R.Idle, "scout": R.Scouting, "bunker": R.Reserved}[new_owner]
    assert act.roles.unit_role(transferred) == expected
    assert transferred.tag not in act.ai.bench_emergency_defense_tags


@pytest.mark.parametrize("cancelled", [False, True])
def test_mission_borrow_release_uses_current_ownership(cancelled):
    act, _, own, _, main, _ = scene()
    act.ai.bench_combat_tags.update(act.ai.bench_group0_tags)
    act.ai.bench_group0_tags.clear()
    run(act)
    deployed = set(act.defender_tags[0])
    assert deployed and deployed <= act.ai.bench_emergency_defense_tags
    if cancelled:
        act.ai.bench_combat_tags.difference_update(deployed)
    main.known_enemy_units = main.assaulting_enemies = Units([], act.ai)
    act.ai.all_enemy_units = Units([], act.ai)
    run(act)
    assert not act.ai.bench_emergency_defense_tags
    assert all(act.roles.unit_role(u) == (R.Reserved if cancelled else R.Idle)
               for u in own if u.tag in deployed)
    assert (deployed <= act.ai.bench_group0_tags) is cancelled


def test_home_pool_answers_an_owned_third_base_raid():
    act, _, own, enemy, main, calls = scene()
    main.known_enemy_units = main.assaulting_enemies = Units([], act.ai)
    third = NS(**vars(main))
    third.center_location = Point2((180, 100))
    third.gather_point = Point2((172, 100))
    own[0]._proto.pos.x = 167
    own[0].cache.clear()
    enemy._proto.pos.x = 183
    enemy.cache.clear()
    third.known_enemy_units = third.assaulting_enemies = Units([enemy], act.ai)
    act.zone_manager.expansion_zones.append(third)
    act.defender_tags[2], act.zone_seen_enemy[2] = [], -10
    run(act)
    assert act.defender_tags[2]
    assert any(tags and target == enemy.position for tags, target, _ in calls)


def test_emergency_defense_keeps_the_existing_zone_target_leash():
    act, _, own, enemy, main, calls = scene()
    enemy._proto.pos.x = 125
    enemy.cache.clear()
    assert enemy.distance_to(main.center_location) > main.radius * 1.25
    run(act)
    assert act.defender_tags[0]
    assert any(tags and target == main.gather_point for tags, target, _ in calls)
    assert all(target != enemy.position for tags, target, _ in calls)


@pytest.mark.parametrize("phase", ["load", "transit", "unload", "recall_cast", "recall_pending"])
@pytest.mark.parametrize("role", [R.Reserved, R.Fighting])
def test_active_transport_and_cast_recall_are_protected_but_pending_recall_can_defend(phase, role):
    act, _, own, _, _, _ = scene()
    protected = own[0]
    act.ai.bench_combat_tags.add(protected.tag)
    act.ai.bench_group0_tags.discard(protected.tag)
    act.roles.set_task(role, protected)
    task = NS(phase=phase, _tags=[protected.tag], _recalled_tags=set())
    if phase == "recall_cast":
        task._recalled_tags.add(protected.tag)
    if phase == "recall_pending":
        task.recall_status = "pending"
    act.ai._macro_tasks = [{"_act": task}]
    run(act)
    if phase == "recall_pending":
        assert protected.tag in act.defender_tags[0]
        assert protected.tag in act.ai.bench_emergency_defense_tags
    else:
        assert protected.tag not in act.defender_tags[0]
        assert act.roles.unit_role(protected) == role
    assert act.defender_tags[0]


@pytest.mark.parametrize("threat", ["none", "worker", "unowned", "memory"])
def test_peace_worker_scouts_unowned_zones_and_memory_do_not_borrow_home_pool(threat):
    act, _, own, enemy, main, _ = scene()
    if threat == "none":
        main.known_enemy_units = main.assaulting_enemies = Units([], act.ai)
    elif threat == "worker":
        enemy._proto.unit_type = U.SCV.value
        enemy.cache.clear()
    elif threat == "unowned":
        main.is_ours = False
        act.zone_manager.own_main_zone = act.zone_manager.own_natural
    elif threat == "memory":
        enemy.game_loop -= 10
    run(act)
    assert not act.defender_tags[0]
    assert act.ai.bench_group0_tags == {u.tag for u in own}
    assert all(act.roles.unit_role(u) == R.Reserved for u in own)


def test_temporary_offers_are_restored_when_zone_defense_raises(monkeypatch):
    act, _, own, _, _, _ = scene()

    async def fail(_):
        assert all(act.roles.unit_role(u) == R.Idle for u in own)
        raise RuntimeError("defense failed before selection")

    monkeypatch.setattr(PlanZoneDefense, "execute", fail)
    with pytest.raises(RuntimeError, match="defense failed"):
        asyncio.run(act.execute())
    assert all(act.roles.unit_role(u) == R.Reserved for u in own)
    assert act.ai.bench_group0_tags == {u.tag for u in own}


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
@pytest.mark.parametrize("home_under_attack", [False, True])
def test_home_reserves_answer_other_bases_only_when_free(kind, home_under_attack):
    act, gather, (reserve, outbound), _, _, calls = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=2)
    ai = act.ai
    ai.bench_home_gather = gather
    ai.bench_group0_tags.remove(outbound.tag)
    ai.bench_combat_tags.add(outbound.tag)
    for u in (outbound, reserve):
        u._proto.pos.x = 136
        u.cache.clear()
    if home_under_attack:
        local = scene(enemy_kind=U.MARAUDER)[3]
        local._proto.tag, local._proto.pos.x = 101, 141
        local.cache.clear()
        natural = act.zone_manager.own_natural
        natural.known_enemy_units = natural.assaulting_enemies = Units([local], ai)
        ai.all_enemy_units.append(local)
    run(act)
    assert (reserve.tag in act.defender_tags[0]) is (not home_under_attack)
    assert (reserve.tag in act.defender_tags[1]) is home_under_attack
    assert outbound.tag not in act.defender_tags[0]
    assert set(act.defender_tags[0]).isdisjoint(act.defender_tags[1])
    assert sum(reserve.tag in tags for tags, _, _ in calls) == 1
