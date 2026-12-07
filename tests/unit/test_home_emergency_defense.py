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
from sc2bench_env.backends.sharpy.defense import PlanZoneDefenseSafe
from sc2bench_env.backends.sharpy.gather import PlanHomeGather
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from sc2bench_env.backends.sharpy.races.terran import TerranAdapter


def scene(*, own_kind=U.MARINE, enemy_kind=U.LIBERATORAG, count=8):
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
        air_range = 0 if kind in {U.SIEGETANK, U.ZEALOT, U.ZERGLING} else 5
        weapons = [NS(type=1, range=ground_range)]
        if air_range:
            weapons.append(NS(type=2, range=air_range))
        ai._game_data.units[kind.value] = NS(
            attributes=[], _proto=NS(weapons=weapons, sight_range=9, movement_speed=2.25))
        return Unit(raw_pb2.Unit(
            tag=tag, unit_type=kind.value, pos=common_pb2.Point(x=position[0], y=position[1]),
            health=100, health_max=100, shield=0, shield_max=0, radius=.5,
            is_flying=flying, build_progress=1, alliance=4 if enemy else 1, display_type=1,
        ), ai)

    own = [native(tag, own_kind, (136 + tag / 10, 100)) for tag in range(1, count + 1)]
    enemy = native(100, enemy_kind, (103, 100), enemy=True)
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
