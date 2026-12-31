"""The player, the observation and the combat controller share the same objective."""
from types import SimpleNamespace as NS

import pytest

from tests.unit.test_combat_execution import UnitStub, mission
from tests.unit.test_home_emergency_defense import scene, run
from tests.unit.test_zone_contents import Adapter, entity
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.combat.action import Action
from sc2bench_env.backends.sharpy.combat_observation import member_zones, observe_group_activity
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from sc2bench_env.backends.sharpy.zone_contents import ZoneEnemyTracker
from sc2bench_env.backends.sharpy.zones import ZoneRegistry
from sc2bench_env.interface.observation_text import content, group_position_lines


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_external_adapter_first_turn_uses_the_match_snapshot(race, windows_5016_snapshot):
    from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match
    from sc2bench_env.external.channel import PlayerChannel
    from sc2bench_env.external.runner import _drive
    from sc2bench_env.external.turn import TurnInput

    turn = TurnInput("test", {"game": {"race": race}})
    linux = require_snapshot_match(game_version="4.10.0.75689",
                                   data_version="B89B5D6FA7CBF6452E721311BFBC6CB2", base_build=75689)
    with game_data(linux):
        prompt = _drive(turn.system_prompt, PlayerChannel(), None)
        assert prompt == turn.system_prompt()
        assert "4.10.0.75689" in prompt
    assert "4.10.0.75689" not in turn.system_prompt()


@pytest.mark.parametrize("worker,unit", [("scv", "marine"), ("probe", "stalker"), ("drone", "hydralisk")])
def test_last_zone_is_shared_by_members_losses_and_hidden_gas_workers(worker, unit):
    reg = ZoneRegistry()
    main, natural = reg.sync_from_centers([(0, 0), (30, 0)])
    reg.observe_units({1: worker, 2: unit, 3: worker}, (), {}, own_zones={1: natural, 2: main, 3: main},
                      gas_workers={1})
    # Terrain membership takes precedence over the nearest Euclidean center.
    assert member_zones([UnitStub(2, position=(29, 0))], reg) == {main: 1}
    reg.observe_units({2: unit}, (), {}, hidden_workers=1, own_zones={2: natural})
    assert not reg.army_losses  # A disappearing or morphing worker is not a casualty.
    reg.begin_interval()
    reg.observe_units({}, {1, 2, 3}, {})
    reg.observe_units({}, {1, 2, 3}, {})
    assert reg.losses_by_zone == {natural: {worker: 1, unit: 1}}
    reg.begin_interval()
    assert not reg.losses_by_zone


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_range_and_health_are_current_evidence_not_weapon_cooldowns(kind):
    own = UnitStub(1, kind, shield_health_percentage=0.4, weapon_cooldown=0)
    target = UnitStub(2, position=(4, 0))
    values = NS(real_range=lambda u, e: 5)
    row = observe_group_activity([own], [target], [], unit_values=values)
    assert row["target_in_range"] and row["below_half_health"] == 1
    assert "cooldown" not in " ".join(group_position_lines(row, brief=True))
    target.can_be_attacked = False
    own.shield_health_percentage = .6
    row = observe_group_activity([own], [target], [], unit_values=values)
    assert "target_in_range" not in row and "below_half_health" not in row


@pytest.mark.parametrize("form", [U.SIEGETANKSIEGED, U.LIBERATORAG, U.LURKERMPBURROWED, U.WARPPRISMPHASING])
def test_deployed_is_a_subset_of_visible_enemies_only(form):
    tracker = ZoneEnemyTracker()
    def view(entities):
        return tracker.observe(ai=NS(), adapter=Adapter(), visible_by_zone={"zone_0": entities})["zone_0"]
    row = view([entity(1, form.name), entity(1, form.name), entity(2, form.name, memory=True)])
    current = row["visible_enemy_contents"]
    assert sum(current["units"].values()) == sum(current["deployed"].values()) == 1
    assert "of these" in content(current)
    previous = view([])
    assert "deployed" not in previous["visible_enemy_contents"]
    assert "deployed" not in previous["last_seen_enemy_contents"]


@pytest.mark.parametrize("kind", [U.VIKINGFIGHTER, U.STALKER, U.HYDRALISK])
def test_local_attack_stays_with_mission_and_respects_fog_and_weapon_type(kind):
    member = UnitStub(1, kind, air_weapon=True)
    enemy = UnitStub(2, U.BANSHEE, position=(12, 0), flying=True)
    act = mission(own=[member], enemies=[enemy])
    target = Point2((0, 0))
    def point():
        return act._local_attack_point(act.ai.units, NS(radius=15), target)
    assert point() == enemy.position
    member.weapon_cooldown = 2
    assert point() == target
    member.weapon_cooldown = 0
    for field in ("is_memory", "is_snapshot", "is_hallucination"):
        setattr(enemy, field, True)
        assert point() == target
        setattr(enemy, field, False)
    member.air_weapon = False
    assert point() == target
    member.air_weapon = True
    enemy.position = Point2((19, 0))
    assert point() == target
    enemy.position = Point2((12, 0))
    for style, phase in [("attack", "withdrawing"), ("defend", "fight"), ("clear", "fight")]:
        act.style, act.phase = style, phase
        assert point() == target


@pytest.mark.parametrize("kind", [U.MARINE, U.IMMORTAL, U.ROACH])
def test_only_unengaged_attackers_close_on_visible_buildings_in_the_ordered_zone(kind):
    center = Point2((0, 0))
    rear = UnitStub(1, kind, weapon_cooldown=0)
    front = UnitStub(2, kind, position=(10, 0), weapon_cooldown=3)
    building = UnitStub(3, U.ENGINEERINGBAY, position=(13, 0), is_structure=True, can_attack=False)
    other = UnitStub(4, U.PYLON, position=(-8, 0), is_structure=True, can_attack=False)
    act = mission(own=[front, rear], structures=[building, other])
    rules = MissionMicroRules()
    rules.ai, rules.unit_values = act.ai, act.unit_values
    act.ai.all_enemy_units = [building, other]
    rules.attack_zone = NS(center_location=center, radius=15, known_enemy_units=[building])
    attack = Action(center, True)
    assert rules.guard_action(rear, attack).target == building.position
    assert rules.guard_action(front, attack) is attack
    front.weapon_cooldown = 0
    assert rules.guard_action(front, attack) is attack
    for command in (Action(center, False), Action(building, True), Action(Point2((3, 4)), True)):
        assert rules.guard_action(rear, command) is command
    for field in ("is_snapshot", "is_memory", "is_hallucination", "is_flying"):
        setattr(building, field, True)
        assert rules.guard_action(rear, attack) is attack
        setattr(building, field, False)
    rear.position = Point2((-40, 0))
    assert rules.guard_action(rear, attack) is attack
    rear.position = center
    act.ai.all_enemy_units.append(UnitStub(5, U.MARINE, position=(2, 0)))
    assert rules.guard_action(rear, attack) is attack
    act.ai.all_enemy_units.pop()
    rules.attack_zone = None
    assert rules.guard_action(rear, attack) is attack


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_zone_retreat_enters_base_before_taking_ramp_station(kind):
    unit = UnitStub(1, kind)
    act = mission(own=[unit])
    center, station = Point2((0, 0)), Point2((14, -14))
    act.style, act.phase, act.retreat_method = "defend", "withdrawing", "zone"
    act._resolve_zone = lambda: (None, NS(center_location=center))
    act._defend_station = lambda *_: station
    act.ai.zone_registry = NS(own_zones={unit.tag: act.zone_id})
    assert act._resolve_target() == center
    act._run_withdraw([unit], act._resolve_target())
    assert act.phase == "fight" and act._resolve_target() == station


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_withdrawal_does_not_finish_on_the_wrong_side_of_the_ramp(kind):
    unit = UnitStub(1, kind)
    act = mission(own=[unit])
    act.phase = "withdrawing"
    act.ai.zone_registry = NS(own_zones={1: "zone_1"})
    act.combat = NS(add_unit=lambda unit: None, execute=lambda *args: None)
    target = Point2((6, 0))
    act._run_withdraw([unit], target)
    assert act.phase == "withdrawing" and act.withdraw_arrival is None
    act.ai.zone_registry.own_zones[1] = act.zone_id
    act._run_withdraw([unit], target)
    assert act.phase == "fight" and act.withdraw_arrival == act._command_revision


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_withdrawal_guards_only_its_destination_after_arrival(kind):
    defense, _, (unit,), enemy, zone, calls = scene(own_kind=kind, enemy_kind=U.MARAUDER, count=1)
    ai = defense.ai
    ai.bench_combat_tags = {unit.tag}
    ai.bench_group0_tags.clear()
    ai.zone_registry = ZoneRegistry()
    destination = ai.zone_registry.sync_from_centers([zone.center_location])[0]
    group = NS(style="defend", zone_id=destination, _tags=[unit.tag], phase="withdrawing",
               retreat_active=True, withdraw_arrival=None)
    ai._macro_tasks = [{"_act": group}]
    run(defense)
    assert unit.tag not in ai.bench_emergency_defense_tags
    group.phase, group.retreat_active, group.withdraw_arrival = "fight", False, 1
    run(defense)
    assert unit.tag in ai.bench_emergency_defense_tags
    assert any(unit.tag in tags for tags, _, _ in calls)
    overlapping = NS(center_location=Point2((115, 100)), radius=15)
    assert not defense._can_support(unit, overlapping)


@pytest.mark.parametrize("name", ["barracks", "gateway", "hatchery"])
def test_destroyed_building_is_attributed_without_inflating_army_losses(name):
    reg = ZoneRegistry()
    reg.observe_units({}, (), {}, own_zones={1: "zone_1", 2: "zone_1"},
                      completed_buildings={1: name})
    reg.observe_units({}, [1, 1, 2], {})
    assert reg.losses_by_zone == {"zone_1": {name: 1}}
    assert not reg.army_losses
    reg.reset()
    assert not reg.own_zones and not reg.losses_by_zone


def edge_retreat(kind):
    rear = UnitStub(1, kind, position=(10.32, 0), radius=0.75)
    front = UnitStub(2, U.MARINE, position=(3, 0))
    act = mission(own=[rear, front])
    act.ai.zone_registry = NS(own_zones={1: act.zone_id, 2: act.zone_id})
    act.ai.bridge = NS(companions=[object()])
    act.update_order("defend", act.zone_id, True, 1, retreat_method="zone")
    act.combat = NS(add_unit=lambda unit: None, execute=lambda *args: None)
    return act, rear, front


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.IMMORTAL, U.ROACH])
def test_versus_stalled_ground_member_touching_zone_rejoins_defense(kind):
    act, rear, front = edge_retreat(kind)
    act._tags = [1, 2]
    for now in (0, 2, 5.9, 6.1):
        act.ai.time = now
        act._run_withdraw(act.ai.units, Point2((0, 0)))
        assert act.phase == ("fight" if now > 6 else "withdrawing")
    assert act.withdraw_arrival == 1 and act._tags == [1, 2]
    assert act.end_reason is None and act.transport_activity == "support"


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.IMMORTAL, U.ROACH])
@pytest.mark.parametrize("case", ["builtin", "far", "zone", "missing", "air", "solo", "two",
                                  "contact", "cargo", "recalled", "burrowed", "sieged", "moving", "order", "gap"])
def test_no_early_arrival_during_zone_withdrawal(kind, case):
    act, rear, front = edge_retreat(kind)
    home = Point2((0, 0))
    if case == "builtin":
        act.ai.bridge.companions.clear()
    elif case == "far":
        rear.position = Point2((10.8, 0))
    elif case == "zone":
        act.ai.zone_registry.own_zones[1] = "zone_1"
    elif case == "missing":
        del act.ai.zone_registry.own_zones[1]
    elif case == "air":
        rear.is_flying = True
    elif case == "solo":
        act.ai.units.pop()
    elif case == "two":
        front.radius, front.position = .5, Point2((10.2, 0))
    elif case == "contact":
        act.ai.enemy_units.append(UnitStub(9, position=(12, 1)))
    elif case == "cargo":
        front.cargo_used = 1
    elif case == "recalled":
        act._recalled_tags.add(2)
    elif case == "burrowed":
        rear.is_burrowed = True
    elif case == "sieged":
        rear.type_id = U.SIEGETANKSIEGED
    for now in (0, 4, 7):
        if now == 4 and case == "order":
            act.update_order("defend", act.zone_id, True, 2, retreat_method="zone")
        if now == 4 and case == "moving":
            rear.position = Point2((10.32, 1))
        act.ai.time = now
        act._run_withdraw([] if now == 4 and case == "gap" else act.ai.units, home)
        assert act.phase == "withdrawing" and act.withdraw_arrival is None
