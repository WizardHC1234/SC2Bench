"""Unit targeting, temporary rejection recovery and model-facing feedback."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
import pytest
from sc2.position import Point2
from sc2.ids.unit_typeid import UnitTypeId as U
from sharpy.combat import Action, NoAction
from sharpy.combat.group_combat_manager import GroupCombatManager
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.backend import SharpyBackend, _Bridge


@pytest.mark.parametrize('kind',[U.MARINE,U.STALKER,U.HYDRALISK])
def test_interceptor_focus_uses_native_position_attack_without_changing_normal_targets(kind):
    combat=GroupCombatManager();combat.ai=NS(time=0)
    combat.unit_values=NS(can_shoot_air=lambda _:True)
    unit=NS(type_id=kind)
    target=NS(type_id=U.INTERCEPTOR,position=Point2((4,4)))
    result=combat.legal_attack_action(unit,Action(target,True),Point2((20,20)))
    assert result.is_attack and result.target==target.position and result.ability is None
    result=combat.legal_attack_action(unit,Action(target,True),Point2((20,20)),attack_move=False)
    assert not result.is_attack and result.target==Point2((20,20))
    target.type_id=U.CARRIER
    normal=Action(target,True)
    assert combat.legal_attack_action(unit,normal,Point2((20,20))) is normal


@pytest.mark.parametrize('kind,rejected,air,blocked',[
    (U.VIKINGFIGHTER,0,False,True),
    (U.VIKINGASSAULT,12,False,True),
    (U.VIKINGASSAULT,9,False,False),
    (U.VIKINGASSAULT,0,False,False),
    (U.VIKINGFIGHTER,12,True,False),
])
def test_ground_only_target_validation_keeps_legal_ground_and_air_shots(kind,rejected,air,blocked):
    combat=GroupCombatManager()
    combat.ai=NS(time=10,_bench_ground_attack_rejections={2:rejected})
    combat.unit_values=NS(can_shoot_air=lambda _:air)
    target=NS(tag=2,type_id=kind,is_flying=False,position=Point2((5,5)))
    unit=NS(type_id=U.ROACH,position=Point2((0,0)))
    action=Action(target,True)
    result=combat.legal_attack_action(unit,action,Point2((20,20)))
    if blocked:
        assert result.is_attack and result.target==Point2((20,20))
    else:
        assert result is action


def test_deployed_tank_does_not_receive_an_invalid_attack_move_for_an_air_target():
    combat=GroupCombatManager()
    combat.ai=NS(time=10)
    combat.unit_values=NS(can_shoot_air=lambda _:False)
    target=NS(tag=2,type_id=U.VIKINGFIGHTER)
    tank=NS(type_id=U.SIEGETANKSIEGED,position=Point2((0,0)))
    assert isinstance(combat.legal_attack_action(tank,Action(target,True),Point2((20,20))),NoAction)


def test_invalid_target_does_not_change_a_retreat_into_an_attack_move():
    combat=GroupCombatManager();combat.ai=NS(time=10)
    combat.unit_values=NS(can_shoot_air=lambda _:False)
    unit=NS(type_id=U.ROACH,position=Point2((0,0)))
    result=combat.legal_attack_action(unit,Action(NS(tag=2,type_id=U.VIKINGFIGHTER),True),
                                      Point2((20,20)),attack_move=False)
    assert not result.is_attack


def test_ground_weapon_also_rejects_an_ordinary_air_target():
    combat=GroupCombatManager();combat.ai=NS(time=10)
    combat.unit_values=NS(can_shoot_air=lambda _:False)
    unit=NS(type_id=U.ROACH,position=Point2((0,0)))
    target=NS(tag=2,type_id=U.MEDIVAC,is_flying=True)
    result=combat.legal_attack_action(unit,Action(target,True),Point2((20,20)))
    assert result.target==Point2((20,20))


@pytest.mark.parametrize('melee',[False,True])
@pytest.mark.parametrize('kind,until,expected',[(U.VIKINGFIGHTER,0,3),(U.VIKINGASSAULT,12,3),
                                               (U.VIKINGASSAULT,9,2)])
def test_focus_fire_selects_a_legal_ground_enemy_before_command_submission(melee,kind,until,expected):
    from sc2.data import Race
    from sc2.units import Units
    from sharpy.combat import MoveType
    from sharpy.combat.default_micro_methods import DefaultMicroMethods as Methods
    def enemy(tag,type_id,x):
        return NS(tag=tag,type_id=type_id,is_flying=False,position=Point2((x,0)),
                  shield_health_percentage=.5,health=100,is_structure=False)
    enemies=[enemy(2,kind,1),enemy(3,U.MARINE,2)]
    unit=NS(position=Point2((0,0)),is_structure=False,calculate_damage_vs_target=lambda _:(6,0,0))
    unit.distance_to=lambda other:unit.position.distance_to(getattr(other,'position',other))
    step=NS(ai=NS(time=10,_bench_ground_attack_rejections={2:until}),
        unit_values=NS(ground_range=lambda _:1,real_range=lambda *_:2,
                       can_shoot_air=lambda _:False,can_shoot_ground=lambda _:True),
        min_range=lambda _:6,cache=NS(enemy_in_range=lambda *_:Units(enemies,None)),
        last_targeted=lambda _:None,knowledge=NS(enemy_race=Race.Terran),
        move_type=MoveType.Assault,focus_fired={},is_target=lambda _:True)
    method=Methods.melee_focus_fire if melee else Methods.focus_fire
    result=method(step,unit,Action(Point2((20,20)),True),{kind:100,U.MARINE:1})
    assert result.target.tag==expected


def test_observed_viking_landing_blocks_first_ground_focus_only_temporarily():
    def viking(tag, form, visible=True):
        return NS(tag=tag, type_id=form, is_visible=visible, is_flying=False)

    bot = object.__new__(BenchBot)
    bot.state = NS(game_loop=224)
    bot._enemy_units_previous_map = {
        1: viking(1, U.VIKINGFIGHTER), 2: viking(2, U.VIKINGASSAULT),
        3: viking(3, U.VIKINGFIGHTER, False), 4: viking(4, U.VIKINGFIGHTER),
    }
    bot.enemy_units = [viking(i, U.VIKINGASSAULT, i != 4) for i in range(1, 6)]
    bot._guard_landing_vikings()
    assert bot._bench_ground_attack_rejections == {1: 11.5}
    combat = GroupCombatManager()
    combat.ai = bot
    tank = NS(type_id=U.SIEGETANK, position=Point2((0, 0)))
    combat.unit_values = NS(can_shoot_air=lambda _: False)
    attack = Action(bot.enemy_units[0], True)
    point = Point2((20, 20))
    assert combat.legal_attack_action(tank, attack, point).target == point
    combat.unit_values = NS(can_shoot_air=lambda _: True)
    assert combat.legal_attack_action(NS(type_id=U.MARINE), attack, point) is attack
    bot._enemy_units_previous_map = {u.tag: u for u in bot.enemy_units}
    bot.state = NS(game_loop=264)
    bot._guard_landing_vikings()
    assert not bot._bench_ground_attack_rejections
    combat.unit_values = NS(can_shoot_air=lambda _: False)
    assert combat.legal_attack_action(tank, attack, point) is attack


def test_native_ground_target_rejection_marks_only_the_actual_target():
    from s2clientprotocol import sc2api_pb2 as api,raw_pb2 as raw
    bot=object.__new__(BenchBot)
    bot.state=NS(game_loop=224)
    command=raw.ActionRawUnitCommand(ability_id=3674,unit_tags=[11],target_unit_tag=22)
    request=api.RequestAction(actions=[api.Action(action_raw=raw.ActionRaw(unit_command=command))])
    bot._client=NS(_execute=AsyncMock(return_value=NS(action=NS(result=[113]))))
    bot._capture_action_results()
    asyncio.run(bot.client._execute(action=request))
    assert bot._bench_ground_attack_rejections=={22:11.5}
    assert bot._pending_submission_errors[0].result==113


@pytest.mark.parametrize('kind',[U.MARINE,U.STALKER,U.HYDRALISK,U.SCV])
def test_native_unsupported_tag_target_uses_position_for_only_that_type_and_target(kind):
    from sc2.units import Units
    from s2clientprotocol import sc2api_pb2 as api,raw_pb2 as raw
    bot=object.__new__(BenchBot);bot.state=NS(game_loop=224)
    actor=NS(tag=11,type_id=kind)
    bot.units=Units([actor],bot);bot.structures=Units([],bot)
    command=raw.ActionRawUnitCommand(ability_id=3674,unit_tags=[11],target_unit_tag=22)
    request=api.RequestAction(actions=[api.Action(action_raw=raw.ActionRaw(unit_command=command))])
    bot._client=NS(_execute=AsyncMock(return_value=NS(action=NS(result=[2]))))
    bot._capture_action_results();asyncio.run(bot.client._execute(action=request))
    assert bot._bench_unit_attack_rejections=={(kind.value,22): 11.5}
    combat=GroupCombatManager();combat.ai=bot
    combat.unit_values=NS(can_shoot_air=lambda _:True)
    target=NS(tag=22,type_id=U.LOCUSTMP,position=Point2((4,4)))
    result=combat.legal_attack_action(actor,Action(target,True),Point2((20,20)))
    assert result.is_attack and result.target==target.position
    retreat=combat.legal_attack_action(actor,Action(target,True),Point2((20,20)),attack_move=False)
    assert not retreat.is_attack and retreat.target==Point2((20,20))
    normal=Action(target,True)
    other=U.STALKER if kind!=U.STALKER else U.MARINE
    assert combat.legal_attack_action(NS(type_id=other),normal,Point2((20,20))) is normal
    target.tag=23
    assert combat.legal_attack_action(actor,normal,Point2((20,20))) is normal


@pytest.mark.parametrize('kind',[U.SIEGETANKSIEGED,U.LURKERMPBURROWED,U.PHOTONCANNON])
def test_deployed_unit_keeps_native_fire_after_its_tag_target_is_rejected(kind):
    combat=GroupCombatManager();combat.ai=NS(time=10, _bench_unit_attack_rejections={(kind.value,22): 11.5})
    tank=NS(type_id=kind,is_structure=kind==U.PHOTONCANNON)
    target=NS(tag=22,type_id=U.LOCUSTMP,position=Point2((4,4)))
    assert isinstance(combat.legal_attack_action(tank,Action(target,True),Point2((20,20))),NoAction)


@pytest.mark.parametrize("kind", [U.MARAUDER, U.ZEALOT, U.ROACH])
@pytest.mark.parametrize("form", [U.VIKINGASSAULT, U.LOCUSTMP])
def test_first_sighting_needs_confirmation_for_ground_only_units(kind, form):
    combat = GroupCombatManager()
    combat.ai = NS(_enemy_units_previous_map={})
    combat.unit_values = NS(can_shoot_air=lambda _: False)
    unit = NS(type_id=kind, position=Point2((1, 1)))
    target = NS(tag=22, type_id=form, is_visible=True, position=Point2((3, 3)))
    order = Action(target, True)
    goal = Point2((10, 10))
    assert combat.legal_attack_action(unit, order, goal).target == goal
    combat.ai._enemy_units_previous_map[22] = target
    assert combat.legal_attack_action(unit, order, goal) is order


@pytest.mark.parametrize("flags", [{"is_memory": True}, {"is_snapshot": True},
                                    {"is_visible": False}, {"can_be_attacked": False}, {}])
def test_stale_target_retains_area_objective_and_retreat(flags):
    combat = GroupCombatManager()
    combat.ai = NS(state=NS(dead_units=set() if flags else {22}))
    unit = NS(type_id=U.MARINE, position=Point2((1, 1)))
    target = NS(tag=22, type_id=U.SPINECRAWLER, position=Point2((3, 3)), **flags)
    for attack in (True, False):
        goal = Point2((10, 10))
        action = combat.legal_attack_action(unit, Action(target, True), goal, attack_move=attack)
        assert action.target == goal and action.is_attack == attack


@pytest.fixture
def native_step(monkeypatch):
    from sharpy.knowledges import KnowledgeBot
    from s2clientprotocol import sc2api_pb2 as api, raw_pb2 as raw

    monkeypatch.setattr(KnowledgeBot, "_prepare_step", lambda bot, state, _: setattr(bot, "state", state))
    bot = object.__new__(BenchBot)
    backend = object.__new__(SharpyBackend)
    bot.bridge = backend._bridge = _Bridge()
    bot.state = NS(game_loop=224)
    bot.structures = []
    bot.enemy_units = []
    bot.units = [NS(tag=11, type_id=U.ROACH), NS(tag=12, type_id=U.HYDRALISK)]
    client = AsyncMock()
    bot._client = NS(_execute=client)
    bot._capture_action_results()

    def step(loop, result=None, *, actor=11, ability=3674, target=22, dead=(), errors=()):
        if result is not None:
            command = raw.ActionRawUnitCommand(ability_id=ability, unit_tags=[actor])
            if target:
                command.target_unit_tag = target
            else:
                command.target_world_space_pos.x = 10
            request = api.RequestAction(actions=[api.Action(action_raw=raw.ActionRaw(unit_command=command))])
            client.return_value = NS(action=NS(result=[result]))
            asyncio.run(bot.client._execute(action=request))
        state = NS(game_loop=loop, action_errors=list(errors), dead_units=set(dead))
        bot._prepare_step(state, None)
        return backend.collect_execution_events()

    return bot, step


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
@pytest.mark.parametrize("result", [2, 113])
def test_recovered_tag_attack_is_logged_but_not_shown(native_step, kind, result, caplog):
    bot, step = native_step
    bot.units[0].type_id = kind
    assert not step(234, result)
    assert "Native command rejected" in caplog.text
    assert bot.state.action_errors[0].result == result
    assert not step(244, 1, target=None)
    assert not step(320)
    assert not bot._attack_failures
    assert not getattr(bot, "_bench_unit_attack_rejections", {})
    assert not getattr(bot, "_bench_ground_attack_rejections", {})


def test_visible_form_change_releases_tag_retry_before_timeout(native_step):
    bot, step = native_step
    bot._enemy_units_previous_map = {22: NS(type_id=U.LOCUSTMP, is_visible=True)}
    assert not step(234, 2)
    assert (U.ROACH.value, 22) in bot._bench_unit_attack_rejections
    bot.enemy_units = [NS(tag=22, type_id=U.LOCUSTMPFLYING, is_visible=True)]
    assert not step(244)
    assert not bot._bench_unit_attack_rejections
    assert not step(254, 1, target=23)


@pytest.mark.parametrize("dead_now", [True, False])
def test_target_death_resolves_only_its_own_failure(native_step, dead_now):
    bot, step = native_step
    assert not step(234, 2, dead=[22] if dead_now else [])
    assert not step(244, 2, actor=12, target=23, dead=[] if dead_now else [22])
    events = step(320)
    assert [(e["unit_type"], e["reason"]) for e in events] == [("hydralisk", "NotSupported")]
    assert not step(330)


@pytest.mark.parametrize("actor,ability", [(12, 3674), (11, 16)])
def test_move_or_other_actor_success_cannot_mask_unresolved_rejection(native_step, actor, ability):
    bot, step = native_step
    assert not step(234, 2)
    assert not step(244, 1, actor=actor, ability=ability, target=None)
    assert step(310)[0]["reason"] == "NotSupported"
    assert not step(320)


def test_repeated_rejection_and_late_errors_are_reported(native_step):
    bot, step = native_step
    assert not step(234, 2)
    assert step(274, 2)[0]["reason"] == "NotSupported"
    delayed = NS(unit_tag=11, ability_id=3674, result=113)
    events = step(284, 1, target=None, errors=[delayed])
    assert {e["reason"] for e in events} == {"NotSupported", "MustTargetGroundUnits"}
    assert not step(400)


def test_one_attacker_against_two_short_lived_targets_is_not_a_repeat(native_step):
    bot, step = native_step
    assert not step(234, 2, target=22)
    assert not step(254, 2, target=23)
    assert not step(284, dead=[22])
    assert set(bot._attack_failures) == {(11, 23)}
    assert not step(294, dead=[23])
    assert not step(400)


@pytest.mark.parametrize("kind", [U.SIEGETANKSIEGED, U.PHOTONCANNON, U.LURKERMPBURROWED])
def test_native_fire_can_recover_without_a_submitted_attack(native_step, kind):
    bot, step = native_step
    firing = NS(type_id=kind, tag=11, weapon_cooldown=0)
    bot.units = [firing]
    assert not step(234, 2)
    bot._units_previous_map = {11: NS(type_id=kind, weapon_cooldown=0)}
    firing.weapon_cooldown = 12
    assert not step(244)
    assert not bot._attack_failures
    assert not step(330)


def test_point_attacks_other_errors_and_non_attack_actions_remain_visible(native_step):
    _, step = native_step
    assert step(234, 2, target=None)[0]["reason"] == "NotSupported"
    assert step(244, 2, ability=16)[0]["command"] == "MOVE_MOVE"
    assert step(254, 88)[0]["reason"] == "YouCantIssueCommandsToThatUnit"


def sighting(tag, kind, x=3, *, health=50, visible=True):
    return NS(tag=tag, type_id=kind, is_visible=visible, position=Point2((x, 0)),
              is_flying=kind in (U.LOCUSTMPFLYING, U.VIKINGFIGHTER), health=health, health_max=50)


def observe(bot, loop, *enemies, dead=()):
    bot.state = NS(game_loop=loop, dead_units=set(dead))
    bot._enemy_units_previous_map = {u.tag: u for u in getattr(bot, "enemy_units", [])}
    bot.enemy_units = list(enemies)
    bot._refresh_attack_targets(set(dead))


def can_focus(bot, kind, target):
    combat = GroupCombatManager()
    combat.ai = bot
    combat.unit_values = NS(can_shoot_air=lambda _: kind in (U.MARINE, U.STALKER, U.HYDRALISK))
    actor = NS(type_id=kind, position=Point2((0, 0)))
    action = Action(target, True)
    return combat.legal_attack_action(actor, action, Point2((10, 10))) is action


@pytest.mark.parametrize("ground,dual", [
    (U.MARAUDER, U.MARINE), (U.ZEALOT, U.STALKER), (U.ROACH, U.HYDRALISK),
])
def test_viking_landing_across_one_missing_observation(ground, dual):
    bot = object.__new__(BenchBot)
    landing = sighting(22, U.VIKINGASSAULT)
    observe(bot, 15780, sighting(22, U.VIKINGFIGHTER))
    observe(bot, 15790)
    for loop in (15800, 15810):
        observe(bot, loop, landing)
        assert not can_focus(bot, ground, landing)
        assert can_focus(bot, dual, landing)
    observe(bot, 15820, landing)
    assert can_focus(bot, ground, landing)


@pytest.mark.parametrize("ground,dual", [
    (U.MARAUDER, U.MARINE), (U.ZEALOT, U.STALKER), (U.ROACH, U.HYDRALISK),
])
def test_locust_pair_launch_flight_and_landing(ground, dual):
    bot = object.__new__(BenchBot)
    pair = sighting(22, U.LOCUSTMP), sighting(23, U.LOCUSTMP, 5.12)
    for loop in (22070, 22080, 22090):
        observe(bot, loop, *pair)
        for target in pair:
            assert not can_focus(bot, ground, target)
            assert not can_focus(bot, dual, target)
    flying = sighting(22, U.LOCUSTMPFLYING)
    observe(bot, 22100, flying, dead=[23])
    assert not can_focus(bot, ground, flying)
    assert can_focus(bot, dual, flying)
    assert not bot._bench_spawning_locusts
    assert 23 not in bot._bench_recent_locusts
    observe(bot, 22110)
    observe(bot, 22180, pair[0], sighting(30, U.SWARMHOSTMP))
    assert can_focus(bot, dual, pair[0])
    observe(bot, 22190, pair[0])
    assert can_focus(bot, ground, pair[0])


@pytest.mark.parametrize("ground,dual", [
    (U.SIEGETANK, U.MARINE), (U.MARAUDER, U.MARINE),
    (U.ZEALOT, U.STALKER), (U.ROACH, U.HYDRALISK),
])
def test_first_sighting_during_viking_descent(ground, dual):
    bot = object.__new__(BenchBot)
    for tick, x, z, ready in [
        (31210, 101.68, 13.668, False), (31220, 101.63, 12.604, False),
        (31230, 101.63, 10.627, False), (31240, 101.63, 9.996, False),
        (31250, 101.87, 10.010, True), (31260, 102.9, 9.4, True),
    ]:
        target = sighting(22, U.VIKINGASSAULT, x)
        target.position3d = NS(z=z)
        bot._enemy_units_previous_map = {u.tag: u for u in getattr(bot, "enemy_units", [])}
        observe(bot, tick, target)
        assert can_focus(bot, ground, target) == ready
        assert can_focus(bot, dual, target)


@pytest.mark.parametrize("first,other,drift", [
    ((112.547, 27.937), (114.097, 25.594), (0, 0)),
    ((53.480, 108.694), (54.745, 109.365), (0.110, -0.036)),
])
def test_locust_launch_with_separated_pair_or_small_displacement(first, other, drift):
    bot = object.__new__(BenchBot)
    left, right = sighting(22, U.LOCUSTMP), sighting(23, U.LOCUSTMP)
    left.position, right.position = Point2(first), Point2(other)
    observe(bot, 100, left, right)
    observe(bot, 110, left, right)
    shifted = sighting(22, U.LOCUSTMP)
    shifted.position = left.position + Point2(drift)
    observe(bot, 120, shifted, right)
    for kind in (U.MARAUDER, U.ZEALOT, U.ROACH):
        assert not can_focus(bot, kind, shifted)
        assert not can_focus(bot, kind, right)
    flying = sighting(22, U.LOCUSTMPFLYING)
    observe(bot, 140, flying)
    assert can_focus(bot, U.HYDRALISK, flying)
    assert not can_focus(bot, U.ROACH, flying)


def test_lone_locust_and_hidden_host_do_not_imply_spawn():
    bot = object.__new__(BenchBot)
    locust = sighting(22, U.LOCUSTMP)
    observe(bot, 100, locust, sighting(31, U.SWARMHOSTMP, visible=False),
            sighting(23, U.LOCUSTMP, 10))
    assert can_focus(bot, U.STALKER, locust)
    observe(bot, 110, locust)
    assert can_focus(bot, U.ROACH, locust)


@pytest.mark.parametrize("loop,x,health", [(110, 4, 50), (110, 3, 45), (150, 3, 50)])
def test_locust_near_host_released_on_motion_damage_or_timeout(loop, x, health):
    bot = object.__new__(BenchBot)
    host = sighting(31, U.SWARMHOSTMP, 4.5)
    locust = sighting(22, U.LOCUSTMP)
    observe(bot, 100, locust, host)
    assert not can_focus(bot, U.MARINE, locust)
    assert can_focus(bot, U.MARINE, host)
    locust = sighting(22, U.LOCUSTMP, x, health=health)
    observe(bot, loop, locust, host)
    assert can_focus(bot, U.MARINE, locust)
    observe(bot, loop + 10, locust, host)
    assert can_focus(bot, U.ROACH, locust)
