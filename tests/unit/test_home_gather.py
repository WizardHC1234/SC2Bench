"""Gathering must never reserve free units or commandeer another task."""
import asyncio
from types import SimpleNamespace

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
_ensure_runtime_paths()
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sharpy.managers.core.roles import UnitTask
from sc2bench_env.backends.sharpy.gather import PlanHomeGather, MOBILE_FORM_ABILITIES
from sc2bench_env.backends.sharpy.races.protoss import ProtossAdapter
from sc2bench_env.backends.sharpy.races.terran import TerranAdapter
from sc2bench_env.backends.sharpy.races.zerg import ZergAdapter


def unit(tag, type_id=UnitTypeId.MARINE, position=(130, 100), **attrs):
    u = SimpleNamespace(tag=tag, type_id=type_id, position=Point2(position),
                        is_ready=True, is_flying=False, is_structure=False,
                        is_hallucination=False, is_idle=True, cargo_used=0, commands=[])
    u.__dict__.update(attrs)
    u.distance_to = lambda p: u.position.distance_to(p)
    u.move = lambda p: u.commands.append(("move", p))
    u.attack = lambda p: u.commands.append(("attack", p))
    # Special methods must live on the class, not the instance.
    class CallableUnit(SimpleNamespace):
        def __call__(self, ability, target=None):
            self.commands.append((ability, target))
    return CallableUnit(**u.__dict__)


def gather(units=(), structures=(), roles=None, adapter=None):
    act = PlanHomeGather(adapter or TerranAdapter())
    act.ai = SimpleNamespace(time=0, start_location=Point2((100, 100)),
                             game_info=SimpleNamespace(map_center=Point2((120, 100))),
                             units=list(units), structures=list(structures), bench_combat_tags=set(),
                             in_pathing_grid=lambda p: True)
    act.zone_manager = SimpleNamespace(own_main_zone=SimpleNamespace(ramp=None))
    act.roles = SimpleNamespace(is_in_role=lambda r, u: (roles or {}).get(u.tag) == r)
    return act


def run(act):
    assert asyncio.run(act.execute()) is True


def test_free_new_soldier_moves_home_without_reservation_or_mission():
    marine = unit(1)
    act = gather([marine])
    run(act)
    assert marine.commands == [("attack", act.home_point())]
    assert act.ai.bench_combat_tags == set()
    assert act.eligible(marine)  # Binding availability has not been consumed.


def test_home_tank_below_cliff_returns_by_main_ramp_only_while_quiet():
    from sc2bench_env.backends.sharpy.micro import MissionMicroRules

    act = gather()
    main = act.zone_manager.own_main_zone
    main.ramp = SimpleNamespace(top_center=Point2((106, 100)))
    rules = act._micro_rules = MissionMicroRules()
    rules.boundary = lambda p: p.y >= 100
    point = Point2((110, 100))
    low = unit(1, UnitTypeId.SIEGETANK, (112, 96))
    others = [unit(2, UnitTypeId.SIEGETANK, (109, 101)),
              unit(3, UnitTypeId.SIEGETANKSIEGED, (112, 96)),
              unit(4, UnitTypeId.MARINE, (112, 96)),
              unit(5, UnitTypeId.SIEGETANK, (111, 80))]
    act._pack_home_reserves([low, *others], point, False)
    assert rules.ramp_returns == {1: Point2((102, 100))}
    # The ramp detour can take the tank farther away than the rally edge.
    low.position = Point2((105, 89))
    act.ai.in_pathing_grid = lambda p: p != Point2((102, 100))
    act._pack_home_reserves([low], point, False)
    assert rules.ramp_returns == {1: Point2((103, 100))}
    act._pack_home_reserves([low], point, True)
    assert not rules.ramp_returns
    act.ai.in_pathing_grid = lambda p: False
    act._pack_home_reserves([low], point, False)
    assert not rules.ramp_returns
    act.ai.in_pathing_grid = lambda p: True
    act.zone_manager.own_natural = SimpleNamespace(our_townhall=SimpleNamespace(is_ready=True))
    act._pack_home_reserves([low], point, False)
    assert not rules.ramp_returns


@pytest.mark.parametrize("role", [UnitTask.Reserved, UnitTask.Attacking,
                                  UnitTask.Defending, UnitTask.Fighting, UnitTask.Scouting])
def test_other_tasks_are_not_pulled_home(role):
    marine = unit(1)
    act = gather([marine], roles={1: role})
    run(act)
    assert not marine.commands


def test_tags_workers_transport_and_existing_orders_are_excluded():
    units = [unit(1), unit(2, UnitTypeId.SCV), unit(3, UnitTypeId.MEDIVAC, cargo_used=1),
             unit(4, is_idle=False), unit(5, is_hallucination=True), unit(6, is_ready=False)]
    act = gather(units)
    act.ai.bench_combat_tags.add(1)
    run(act)
    assert all(not u.commands for u in units)


@pytest.mark.parametrize("type_id", [UnitTypeId.MEDIVAC, UnitTypeId.RAVEN])
def test_support_units_also_gather(type_id):
    support = unit(1, type_id, is_flying=True, can_attack=False)
    act = gather([support])
    run(act)
    assert support.commands == [("move", act.home_point())]


def test_new_mothership_inheriting_a_mineral_rally_moves_to_army_home():
    ship=unit(1,UnitTypeId.MOTHERSHIP,is_flying=True,can_attack=False,is_idle=False,
              orders=[SimpleNamespace(ability=SimpleNamespace(id=AbilityId.MOVE_MOVE),target=99)])
    act=gather([ship],adapter=ProtossAdapter())
    act.ai.mineral_field=[SimpleNamespace(tag=99)]
    run(act)
    assert ship.commands==[('move',act.home_point())]


def test_mineral_rally_does_not_override_a_scout_assignment():
    ship=unit(1,UnitTypeId.MOTHERSHIP,is_flying=True,is_idle=False,
              orders=[SimpleNamespace(ability=SimpleNamespace(id=AbilityId.MOVE_MOVE),target=99)])
    act=gather([ship],roles={1:UnitTask.Scouting},adapter=ProtossAdapter())
    act.ai.mineral_field=[SimpleNamespace(tag=99)]
    run(act)
    assert not ship.commands


_DEPLOYED_FORMS = (
    (UnitTypeId.SIEGETANKSIEGED, AbilityId.UNSIEGE_UNSIEGE, TerranAdapter()),
    (UnitTypeId.WIDOWMINEBURROWED, AbilityId.BURROWUP_WIDOWMINE, TerranAdapter()),
    (UnitTypeId.LIBERATORAG, AbilityId.MORPH_LIBERATORAAMODE, TerranAdapter()),
    (UnitTypeId.OBSERVERSIEGEMODE, AbilityId.MORPH_OBSERVERMODE, ProtossAdapter()),
    (UnitTypeId.WARPPRISMPHASING, AbilityId.MORPH_WARPPRISMTRANSPORTMODE, ProtossAdapter()),
    (UnitTypeId.HYDRALISKBURROWED, AbilityId.BURROWUP_HYDRALISK, ZergAdapter()),
    (UnitTypeId.LURKERMPBURROWED, AbilityId.BURROWUP_LURKER, ZergAdapter()),
    (UnitTypeId.INFESTORBURROWED, AbilityId.BURROWUP_INFESTOR, ZergAdapter()),
    (UnitTypeId.RAVAGERBURROWED, AbilityId.BURROWUP_RAVAGER, ZergAdapter()),
    (UnitTypeId.ROACHBURROWED, AbilityId.BURROWUP_ROACH, ZergAdapter()),
    (UnitTypeId.BANELINGBURROWED, AbilityId.BURROWUP_BANELING, ZergAdapter()),
    (UnitTypeId.SWARMHOSTBURROWEDMP, AbilityId.BURROWUP_SWARMHOST, ZergAdapter()),
    (UnitTypeId.ULTRALISKBURROWED, AbilityId.BURROWUP_ULTRALISK, ZergAdapter()),
    (UnitTypeId.ZERGLINGBURROWED, AbilityId.BURROWUP_ZERGLING, ZergAdapter()),
)


@pytest.mark.parametrize("type_id,ability,adapter", _DEPLOYED_FORMS)
def test_unassigned_deployed_forms_become_mobile_before_gathering(type_id, ability, adapter):
    deployed = unit(1, type_id)
    act = gather([deployed], adapter=adapter)
    run(act)
    assert deployed.commands == [(ability, None)]


def test_every_home_gather_mobile_form_has_a_race_case():
    # ActCombatMission also shares this release table for direct marches.
    # Overseers remain excluded from normal home gathering; their real-unit
    # exclusion and direct mission march are covered in test_overseer_execution.
    act_only = {(UnitTypeId.OVERSEERSIEGEMODE, AbilityId.MORPH_OVERSEERMODE)}
    assert {(type_id, ability) for type_id, ability, _adapter in _DEPLOYED_FORMS} | act_only == set(
        MOBILE_FORM_ABILITIES.items()
    )


def test_arrived_units_are_left_alone():
    marine = unit(1, position=(108, 100))
    run(gather([marine]))
    assert not marine.commands


def test_rally_edge_is_not_a_permanent_tank_parking_spot():
    from sc2bench_env.backends.sharpy.gather import HOME_APPROACH_SECONDS
    from sc2bench_env.backends.sharpy.micro import MissionMicroRules

    tank = unit(1, UnitTypeId.SIEGETANK, position=(116, 100))
    act = gather([tank])
    rules = act._micro_rules = MissionMicroRules()
    rules.compact_station = True
    rules.return_point = act.home_point()
    rules._station_origin = rules.return_point
    rules._settled_at[tank.tag] = tank.position
    act.ai.time = 10
    act._pack_home_reserves([tank], rules.return_point, False)
    assert not rules.at_station(tank)
    act._pack_home_reserves([tank], rules.return_point, True)
    assert rules.at_station(tank)
    # A full station must not cause an endless approach.
    act.ai.time += HOME_APPROACH_SECONDS
    act._pack_home_reserves([tank], rules.return_point, False)
    assert rules.at_station(tank)


def test_natural_tank_approach_yields_to_contact_and_times_out():
    from sc2bench_env.backends.sharpy.gather import HOME_APPROACH_SECONDS

    troops = [unit(1, UnitTypeId.SIEGETANK, (103, 100)),
              unit(2, UnitTypeId.SIEGETANKSIEGED, (105, 101)),
              unit(3, UnitTypeId.MARINE, (104, 100)),
              unit(4, UnitTypeId.SIEGETANK, (102, 100))]
    act = gather(troops)
    rules = act._micro_rules = SimpleNamespace()
    point = Point2((100, 100))
    act._pack_home_reserves(troops, point, False)
    assert not rules.approaching_home
    act.zone_manager.own_natural = SimpleNamespace(our_townhall=SimpleNamespace(is_ready=True))
    act._pack_home_reserves(troops, point, False)
    assert rules.approaching_home == {1}
    act._pack_home_reserves(troops, point, True)
    assert not rules.approaching_home
    act.ai.time += HOME_APPROACH_SECONDS
    act._pack_home_reserves(troops, point, False)
    assert not rules.approaching_home


def test_vacant_center_uses_one_home_infantryman_without_moving_sieged_tanks():
    troops = [unit(1, position=(111, 100)), unit(2, position=(112, 100)),
              unit(3, UnitTypeId.SIEGETANKSIEGED, position=(112, 101))]
    act = gather(troops)
    act._micro_rules = SimpleNamespace()
    act.ai.time = 5
    act._pack_home_reserves(troops, act.home_point(), False)
    assert act._micro_rules.approaching_home == {1}
    act._pack_home_reserves(troops, act.home_point(), True)
    assert not act._micro_rules.approaching_home
    troops.append(unit(4, position=(108, 100)))
    act._pack_home_reserves(troops, act.home_point(), False)
    assert not act._micro_rules.approaching_home


def test_remote_defender_contact_does_not_redirect_home_army():
    home = unit(1, position=(108, 100))
    detached = unit(2, position=(160, 100))
    enemy = unit(3, position=(165, 100), is_visible=True)
    act = gather([home, detached])
    act.ai.bench_group0_tags = {1, 2}
    act.ai.all_enemy_units = [enemy]
    act.roles.set_tasks = lambda *_: None
    act._micro_started = True
    act._micro_rules = SimpleNamespace(boundary=None)
    calls = []
    act.combat = SimpleNamespace(add_unit=lambda u: None,
                                execute=lambda point, *_: calls.append(point))
    run(act)
    assert calls == [act.home_point()]
    assert act.ai.bench_group0_engaged  # Detached unit still receives combat micro.


def test_group0_defends_locally_but_remains_dispatchable():
    from sc2bench_env.backends.sharpy.combat_styles import available_for_mission
    marine = unit(1, position=(108, 100))
    enemy = unit(2, position=(115, 100), is_visible=True)
    distant = unit(3, position=(180, 100), is_visible=True)
    act = gather([marine])
    act.ai.all_enemy_units = [enemy, distant]
    act.roles.ai = act.ai
    act.roles.set_tasks = lambda role, units: None
    act._micro_started = True
    act._micro_rules = SimpleNamespace(boundary=None)
    calls = []
    act.combat = SimpleNamespace(add_unit=lambda u: calls.append(u.tag),
                                execute=lambda point, mode, rules: calls.append(point))
    run(act)
    assert act.ai.bench_group0_tags == {1}
    assert act.ai.bench_group0_engaged
    assert calls == [1, enemy.position]
    act.roles.is_in_role = lambda role, u: role == UnitTask.Reserved
    assert available_for_mission(marine, act.roles, set())
    assert act._micro_rules.boundary(enemy.position)
    assert not act._micro_rules.boundary(distant.position)
    act.ai.all_enemy_units = [distant]
    run(act)
    assert calls[-1] == act.home_point() and not act.ai.bench_group0_engaged


def test_transport_overlord_peace_role_still_allows_explicit_dispatch():
    from sc2bench_env.backends.sharpy.combat_styles import available_for_mission
    transport=unit(1,UnitTypeId.OVERLORDTRANSPORT,is_flying=True)
    act=gather([transport],roles={1:UnitTask.Reserved},adapter=ZergAdapter())
    assert not act.eligible(transport)  # Agent-owned transport stays where it is.
    assert available_for_mission(transport,act.roles,set())
    assert not available_for_mission(transport,act.roles,{1})


@pytest.mark.parametrize('role',[UnitTask.Scouting,UnitTask.Attacking,UnitTask.Defending,UnitTask.Fighting])
def test_busy_transport_overlord_is_not_available_for_another_mission(role):
    from sc2bench_env.backends.sharpy.combat_styles import available_for_mission
    transport=unit(1,UnitTypeId.OVERLORDTRANSPORT,is_flying=True)
    act=gather([transport],roles={1:role},adapter=ZergAdapter())
    assert not available_for_mission(transport,act.roles,set())


def test_passing_home_does_not_merge_an_outbound_group():
    marine = unit(1, position=(108, 100))
    act = gather([marine])
    act.ai.bench_combat_tags = {1}
    run(act)
    assert act.ai.bench_group0_tags == set()


@pytest.mark.parametrize("kind,adapter", [
    (UnitTypeId.MARINE, TerranAdapter()),
    (UnitTypeId.STALKER, ProtossAdapter()),
    (UnitTypeId.ROACH, ZergAdapter()),
])
def test_recruits_can_join_the_edge_of_a_full_rally(kind, adapter):
    from sc2bench_env.backends.sharpy.micro import MissionMicroRules

    guard = unit(1, kind, position=(114, 100))
    recruit = unit(2, kind, position=(115, 100))
    outside = unit(3, kind, position=(114.9, 99.2))
    approaching = unit(4, kind, position=(108, 108))
    outbound = unit(5, kind, position=(114.9, 100.8))
    act = gather([guard, recruit, outside, approaching, outbound], adapter=adapter)
    act.ai.bench_group0_tags = {1}
    act.ai.bench_combat_tags = {5}
    rules = act._micro_rules = MissionMicroRules()
    rules.compact_station = True
    rules.return_point = rules._station_origin = act.home_point()
    rules.boundary = lambda p: p.y >= 100
    rules._settled_at[guard.tag] = guard.position

    run(act)

    assert act.ai.bench_group0_tags == {1, 2}
    assert not guard.commands and not recruit.commands and not outbound.commands
    # Even a continuous column should not settle all the way up the ramp.
    for tag in (6, 7):
        act.ai.units.append(unit(tag, kind, position=(110 + tag, 100)))
        run(act)
        assert tag in act.ai.bench_group0_tags
    follower = unit(8, kind, position=(118, 100))
    act.ai.units.append(follower)
    run(act)
    assert act.ai.bench_group0_tags == {1, 2, 6, 7}
    assert follower.commands == [("attack", act.home_point())]


@pytest.mark.parametrize('kind,adapter',[
    (UnitTypeId.MARINE,TerranAdapter()),(UnitTypeId.STALKER,ProtossAdapter()),
    (UnitTypeId.ROACH,ZergAdapter())])
@pytest.mark.parametrize('moving',[False,True])
def test_rallying_troops_enter_micro_as_soon_as_they_see_an_enemy(kind,adapter,moving):
    troop=unit(1,kind,position=(130,100),is_idle=not moving,sight_range=10)
    act=gather([troop],adapter=adapter)
    point=act.home_point()
    if moving:
        troop.orders=[SimpleNamespace(ability=SimpleNamespace(id=AbilityId.MOVE_MOVE),target=point)]
    enemy=unit(2,position=(138,100),is_visible=True)
    act.ai.all_enemy_units=[enemy]
    act.roles.set_tasks=lambda *_:None
    act._micro_started=True
    act._micro_rules=SimpleNamespace()
    calls=[]
    act.combat=SimpleNamespace(add_unit=lambda u:calls.append(u.tag),
                               execute=lambda target,*_:calls.append(target))
    run(act)
    assert act.ai.bench_group0_tags=={1}
    assert calls==[1,point]  # Local fighting is handled by the admitted unit's micro.
    assert not troop.commands


def test_enemy_does_not_pull_a_scout_or_explicit_order_into_home_micro():
    troop=unit(1,position=(130,100),is_idle=False,
               orders=[SimpleNamespace(ability=SimpleNamespace(id=AbilityId.MOVE_MOVE),target=Point2((190,100)))])
    act=gather([troop])
    assert not act.eligible(troop,rally_point=act.home_point())


@pytest.mark.parametrize("contact", [False, True])
@pytest.mark.parametrize("delayed", [False, True])
def test_recruit_inherits_old_rally_when_natural_falls(contact, delayed):
    factory = unit(10, UnitTypeId.FACTORY, is_structure=True)
    act = gather(structures=[factory])
    old = Point2((110.5, 56.5))
    act.home_point = lambda: old
    run(act)
    assert factory.commands == [(AbilityId.RALLY_BUILDING, old)]
    new = Point2((106.5, 41.5))
    act.home_point = lambda: new
    if delayed:
        run(act)
    act.ai._units_previous_map = {} if delayed else {1: None}
    move = SimpleNamespace(ability=SimpleNamespace(id=AbilityId.MOVE_MOVE), target=old)
    tank = unit(1, UnitTypeId.SIEGETANK, (122, 37), orders=[move], is_idle=False, sight_range=11)
    act.ai.units = [tank]
    calls = []
    act.roles.set_tasks = lambda *_: None
    act._micro_started = True
    act._micro_rules = SimpleNamespace()
    act.combat = SimpleNamespace(add_unit=lambda u: calls.append(u.tag), execute=lambda *_: None)
    act.ai.all_enemy_units = [unit(2, position=(125, 37), is_visible=True)] if contact else []
    run(act)
    if contact:
        assert calls == [tank.tag]
        assert not tank.commands
    else:
        assert not calls
        assert tank.commands == [("attack", new)]


def test_retired_rally_never_overwrites_missions_or_unrelated_orders():
    act = gather(structures=[unit(10, UnitTypeId.BARRACKS, is_structure=True)],
                 roles={2: UnitTask.Scouting})
    old = act.home_point()
    run(act)
    act.home_point = lambda: Point2((105, 70))
    move = SimpleNamespace(ability=SimpleNamespace(id=AbilityId.MOVE_MOVE), target=old)
    attack = SimpleNamespace(ability=SimpleNamespace(id=AbilityId.ATTACK_ATTACK), target=old)
    other = SimpleNamespace(ability=move.ability, target=Point2((100, 90)))
    act.ai.units = [unit(i, is_idle=False, orders=orders) for i, orders in enumerate(
        ([move], [move], [attack], [other], [move, other], [move], [move]), 1)]
    act.ai.bench_combat_tags = {1}
    act.ai.bench_emergency_defense_tags = {6}
    act.ai.unit_tags_received_action = {7}
    run(act)
    assert not act.ai.bench_group0_tags
    assert all(not u.commands for u in act.ai.units)


def test_all_ready_landed_producers_rally_once_and_landing_reapplies():
    buildings = [unit(i, t, is_structure=True) for i, t in enumerate(
        [UnitTypeId.BARRACKS, UnitTypeId.FACTORY, UnitTypeId.STARPORT], 1)]
    unfinished = unit(4, UnitTypeId.BARRACKS, is_structure=True, is_ready=False)
    townhall = unit(5, UnitTypeId.COMMANDCENTER, is_structure=True)
    act = gather(structures=buildings + [unfinished, townhall])
    run(act)
    run(act)
    assert all(b.commands == [(AbilityId.RALLY_BUILDING, act.home_point())] for b in buildings)
    assert not unfinished.commands and not townhall.commands
    buildings[0].is_flying = True
    run(act)
    buildings[0].is_flying = False
    run(act)
    assert len(buildings[0].commands) == 2


def test_ramp_point_stays_main_side_and_ignores_frontier_gather_solver():
    act = gather()
    act.zone_manager.own_main_zone.ramp = SimpleNamespace(
        top_center=Point2((100, 110)), bottom_center=Point2((100, 120)))
    act.zone_manager.gather_point = Point2((500, 500))
    assert 103<=act.home_point().y<=108.5
    assert 2<=abs(act.home_point().x-100)<=8
    station=act.home_point()
    act.ai.in_pathing_grid = lambda p: False
    assert act.home_point() == station


def test_completed_natural_becomes_home_point_with_main_fallback():
    act = gather()
    townhall = SimpleNamespace(is_ready=True, is_flying=False, position=Point2((120, 100)))
    natural = SimpleNamespace(
        our_townhall=townhall,
        center_location=Point2((120, 100)),
        gather_point=Point2((116, 100)),
    )
    act.zone_manager.own_natural = natural
    assert act.home_point() == Point2((116, 100))
    townhall.is_ready = False
    assert act.home_point() == Point2((108, 100))


@pytest.mark.parametrize("direction", [-1, 1])
def test_natural_gather_and_defend_use_local_ramp_even_with_forward_route(direction):
    from sharpy.general.path import Path
    from sc2bench_env.backends.sharpy.acts import ActCombatMission
    from sc2bench_env.backends.sharpy.combat_styles import defend_leash_radius
    from sc2bench_env.backends.sharpy.holding import stable_ramp_station

    act = gather()
    center = Point2((100, 88))
    enemy = Point2((100 + 50*direction, 140))
    def ramp(x):
        return SimpleNamespace(top_center=Point2((x, 100)), bottom_center=Point2((x, 106)),
                               points={(x, y) for y in range(100, 107)})
    side, front = ramp(100), ramp(100 + 23*direction)
    act.ai.game_info.map_ramps = [side, front]
    act.ai.enemy_start_locations = [enemy]
    act.ai.get_terrain_height = lambda p: 20 if p.y <= 100 else 4
    natural = SimpleNamespace(
        center_location=center, ramp=side, our_townhall=SimpleNamespace(is_ready=True),
        paths={2: Path(([(100, 88), (100, 102), (100, 116)], 28)),
               7: Path(([(100, 88), (front.top_center.x, 102), tuple(enemy)], 80))})
    act.zone_manager.own_natural = natural
    ordinary = stable_ramp_station(act.ai, natural, center)
    point = act.home_point()
    assert point == ordinary
    assert point.distance_to(side.top_center) < 8
    assert point.distance_to(center) <= defend_leash_radius(15)
    mission = ActCombatMission("defend", "zone_1", {"marine": 2})
    mission.ai, mission.zone_manager = act.ai, act.zone_manager
    mission._micro_rules = SimpleNamespace()
    mission._configure_micro_boundary(natural)
    assert mission._defend_station(natural, center) == point
    assert mission._micro_rules.return_point == point
    assert mission._micro_rules.boundary(point)
    assert mission._micro_rules.boundary(center)
    assert not mission._micro_rules.boundary(front.top_center)
    assert not mission._micro_rules.boundary(front.bottom_center)
    assert not mission._micro_rules.boundary(center.offset((-22 * direction, 0)))
    act.ai.structures = [SimpleNamespace(position=point, radius=1)]
    assert act.home_point().distance_to(point) >= 3
    assert mission._defend_station(natural, center) == act.home_point()


def test_natural_without_route_keeps_the_ordinary_station():
    from sc2bench_env.backends.sharpy.holding import stable_ramp_station

    act = gather()
    act.ai.enemy_start_locations = [Point2((120, 160))]
    natural = SimpleNamespace(center_location=Point2((100, 100)),
                              our_townhall=SimpleNamespace(is_ready=True), paths={},
                              ramp=SimpleNamespace(top_center=Point2((100, 110)),
                                                   bottom_center=Point2((100, 116))))
    act.zone_manager.own_natural = natural
    assert act.home_point() == stable_ramp_station(act.ai, natural, natural.center_location)


def test_terran_tactics_really_registers_home_gather():
    tactics = TerranAdapter().create_tactics()
    assert any(isinstance(act, PlanHomeGather) for act in tactics.orders)
