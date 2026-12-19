"""Execute the real mission controller; transport is not a high-level style."""
import asyncio
from types import SimpleNamespace as NS

import pytest
from sc2.data import ActionResult
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.units import Units

from tests.unit.test_combat_execution import UnitStub as BaseStub, mission
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.interface.decision_rules import COMBAT_STYLES, decision_json_schema
from sc2bench_env.interface.actions import ActionValidationError, parse_decision
from sc2bench_env.interface.observations import render_observation_text
from agents.llm_agent.tools import tool_schemas


class UnitStub(BaseStub):
    @property
    def _proto(self):
        # python-sc2 Units.center uses protocol coordinates, not Unit.position.
        return NS(pos=NS(x=self.position.x, y=self.position.y))


def test_replay_export_transport_failure_does_not_escape(tmp_path):
    class ClosingClient:
        async def save_replay(self, _path):
            raise ConnectionResetError("Cannot write to closing transport")

    bot = object.__new__(BenchBot)
    bot.bridge = NS(replay_path=tmp_path / "replay.SC2Replay")
    bot._client = ClosingClient()
    bot._replay_saved = False

    asyncio.run(bot._save_replay_once("on game end"))
    assert bot._replay_saved is False


def controller(style='attack', own=(), enemies=(), target=(100, 0)):
    act = mission(style, own=own, enemies=enemies)
    act.units = {}
    for unit in own:
        name = act._platform_name(unit.type_id)
        act.units[name] = act.units.get(name, 0) + 1
    act._bound = True
    act._tags = [unit.tag for unit in own]
    act._resolve_target = lambda: Point2(target)
    act._resolve_zone = lambda: (None, None)
    act.driven = []
    act.combat = NS(add_unit=lambda unit: act.driven.append(unit.tag), execute=lambda *args: None)
    return act


def frame(act, time=0):
    act.ai.time = time
    return asyncio.run(act.execute())


def carrier(tag=1, position=(0, 0), **kwargs):
    return UnitStub(tag, UnitTypeId.MEDIVAC, position=position, flying=True, **kwargs)


def recall_mission(*positions):
    class Nexus(UnitStub):
        def __call__(self, ability, target):
            super().__call__(ability, target)
            return True

    units = [UnitStub(i, UnitTypeId.IMMORTAL, position=(x, 0)) for i, x in enumerate(positions, 1)]
    act = controller(own=units)
    act.ai.structures = Units([Nexus(90, UnitTypeId.NEXUS, energy=100)], act.ai)
    act.update_order("attack", "zone_0", False, 1, "recall", "pending")
    assert not frame(act, 100)
    assert act.recall_status == "cast"
    return act


def test_full_recall_suspends_original_attack_until_arrival():
    act = recall_mission(50, 51)
    assert not act.driven
    assert not frame(act, 103)
    assert not act.driven
    for unit in act.ai.units:
        unit.position = Point2((2, 0))
    assert frame(act, 104.5)
    assert act.end_reason == "recalled"


def test_partial_recall_keeps_moving_outside_units_and_waits_for_locked_members():
    act = recall_mission(44, 50, 56)
    assert act.driven == [1, 3]
    act.driven.clear()
    act.ai.state = NS(action_errors=[NS(unit_tag=1, ability_id=16,
                                     result=ActionResult.YouCantIssueCommandsToThatUnit.value)])
    assert not frame(act, 100.5)
    assert act.driven == [3]
    act.ai.state.action_errors = []
    act.driven.clear()
    assert not frame(act, 104)
    assert act.driven == [3]
    act.driven.clear()
    assert not frame(act, 106)
    assert sorted(act.driven) == [1, 2, 3]


def test_partial_recall_does_not_release_group_when_only_walkers_are_home():
    act = recall_mission(44, 50, 56)
    for unit in act.ai.units:
        if unit.tag != 2:
            unit.position = Point2((2, 0))
    assert not frame(act, 103)
    assert not act.end_reason
    assert 2 in act._tags
    act.ai.units.find_by_tag(2).position = Point2((3, 0))
    assert frame(act, 104.5)
    assert act.end_reason == "withdrawn"


@pytest.mark.parametrize('style', ['attack', 'defend'])
def test_far_safe_travel_loads_without_transport_field(style):
    med, marine = carrier(), UnitStub(2)
    act = controller(style, own=[med, marine])
    assert not frame(act)
    assert act.phase == 'load'
    assert med.commands == [(AbilityId.LOAD_MEDIVAC, marine)]
    assert not act.driven  # combat micro must not overwrite loading


@pytest.mark.parametrize('old', ['harass', 'pressure', 'assault', 'contain', 'retreat'])
def test_old_styles_and_combat_retreat_are_not_public_styles(old):
    assert COMBAT_STYLES == ('attack', 'defend', 'clear')
    batch = [{"name": "dispatch_group", "arguments": {
                 'source': 'group_0', 'order': old,
                 'target': 'zone_1', 'units': {'marine': 1},
             }},
             {"name": "advance", "arguments": {"seconds": 1}}]
    with pytest.raises(ActionValidationError):
        parse_decision(batch)
    combat_schemas = [
        entry["properties"]["arguments"]["properties"]
        for entry in decision_json_schema()["items"]["oneOf"]
        if entry["properties"]["name"]["const"] == "dispatch_group"
    ]
    assert combat_schemas
    assert all(entry["order"]["enum"] == ["attack", "defend"] for entry in combat_schemas)


def test_transport_field_is_not_an_agent_operation():
    batch = [{"name": "dispatch_group", "arguments": {
                 'source': 'group_0', 'order': 'attack',
                 'target': 'zone_1', 'units': {'marine': 1}, 'transport': True,
             }},
             {"name": "advance", "arguments": {"seconds": 1}}]
    with pytest.raises(ActionValidationError):
        parse_decision(batch)
    assert parse_decision([
        {"name": "retreat", "arguments": {"group": "group_1"}},
        {"name": "advance", "arguments": {"seconds": 1}},
    ]).actions[0].action == "retreat"


def test_near_objective_does_not_load_or_prevent_normal_combat():
    med = carrier()
    act = controller(own=[med, UnitStub(2)], target=(10, 0))
    frame(act)
    assert not med.commands and act.phase == 'fight'
    assert act.driven == [1, 2]


def test_visible_weapon_contact_uses_combat_instead_of_loading():
    med = carrier()
    act = controller(own=[med, UnitStub(2)], enemies=[UnitStub(90, position=(10, 0))])
    frame(act)
    assert not med.commands and act.driven == [1, 2]


def test_fog_memory_does_not_invent_contact_and_prevent_transport():
    med = carrier()
    act = controller(own=[med, UnitStub(2)], enemies=[UnitStub(90, is_memory=True)])
    frame(act)
    assert med.commands[0][0] == AbilityId.LOAD_MEDIVAC


def test_contact_during_loading_aborts_and_cannot_reload_loop():
    med = carrier()
    act = controller(own=[med, UnitStub(2)])
    frame(act)
    med.commands.clear()
    act.ai.enemy_units = Units([UnitStub(90, position=(10, 0))], act.ai)
    frame(act, 1)
    assert act.phase == 'fight' and not med.commands
    act.ai.enemy_units = Units([], act.ai)
    frame(act, 2)
    assert act.phase == 'fight' and not med.commands


def loaded_controller(*, position=(0, 0), leftovers=(), target=(100, 0)):
    passenger = UnitStub(2)
    med = carrier(position=position, passengers=[passenger], cargo_used=1)
    act = controller(own=[med, *leftovers], target=target)
    act.units['marine'] = act.units.get('marine', 0) + 1
    act._tags.append(2)
    act.phase = 'transit'
    act._transport_attempted = True
    return act, med, passenger


def test_loaded_carrier_transits_while_ground_leftovers_keep_combat_control():
    act, med, _ = loaded_controller(leftovers=[UnitStub(3), UnitStub(4, UnitTypeId.SIEGETANK)])
    frame(act)
    assert med.commands[0][0] == 'move'
    assert act.driven == [3, 4]
    assert act.loaded_counts == {'marine': 1}
    assert act.alive_counts == {'medivac': 1, 'marine': 2, 'siege_tank': 1}


def test_contact_during_transit_unloads_in_place_instead_of_diving_to_goal():
    act, med, _ = loaded_controller()
    act.ai.enemy_units = Units([UnitStub(90, position=(10, 0), air_weapon=True)], act.ai)
    frame(act)
    assert act.phase == 'unload'
    assert med.commands == [(AbilityId.UNLOADALLAT_MEDIVAC, med.position)]


def test_transport_arrival_unloads_then_fights_without_reloading():
    act, med, passenger = loaded_controller(position=(92, 0))
    frame(act)
    assert act.phase == 'unload'
    frame(act, 1)
    assert med.commands[-1][0] == AbilityId.UNLOADALLAT_MEDIVAC
    med.passengers, med.cargo_used = [], 0
    passenger.position = med.position
    act.ai.units = Units([med, passenger], act.ai)
    frame(act, 2)
    assert act.phase == 'fight' and act.loaded_counts == {}
    assert act.drop_unloaded
    before = len(med.commands)
    frame(act, 3)
    assert len(med.commands) == before
    assert set(act.driven) == {1, 2}


def test_delayed_load_result_cannot_trap_cargo_in_support_branch():
    act, med, _ = loaded_controller()
    act.phase = 'fight'
    frame(act)
    assert act.phase == 'transit'
    assert med.commands[-1][0] == 'move'


def test_failed_loading_falls_back_without_permanent_stall():
    med = carrier()
    act = controller(own=[med, UnitStub(2)])
    frame(act)
    frame(act, 10)
    assert act.phase == 'fight'
    med.commands.clear()
    frame(act, 11)
    assert not med.commands and set(act.driven) == {1, 2}


def test_transport_death_does_not_keep_passengers_alive_or_steal_another_group():
    act, med, _ = loaded_controller()
    frame(act)
    act.ai.bench_combat_tags = {1, 2, 99}
    act.ai.units = Units([carrier(99)], act.ai)
    assert frame(act, 1)
    assert act.end_reason == 'force_destroyed'
    assert act.loaded_counts == {} and act.ai.bench_combat_tags == {99}


def test_cargo_transition_frame_does_not_double_count_or_control_passenger():
    act, med, passenger = loaded_controller()
    act.ai.units = Units([med, passenger], act.ai)
    frame(act)
    assert act.alive_counts['marine'] == 1 and act.loaded_counts['marine'] == 1
    assert passenger.tag not in act.driven
    assert set(act._tags) == {1, 2}


def test_retarget_preserves_cargo_but_changes_transport_destination():
    act, med, _ = loaded_controller()
    frame(act)
    act.update_order('defend', 'zone_2', False, 1)
    act._resolve_target = lambda: Point2((80, 80))
    med.commands.clear()
    frame(act, 1)
    assert med.commands[-1] == ('move', Point2((80, 80)))
    assert set(act._tags) == {1, 2}


def test_loaded_retarget_then_contact_unload_keeps_same_members_and_counts():
    act, med, passenger = loaded_controller(position=(30, 0))
    act.ai.bench_combat_tags = {1, 2, 99}
    frame(act)
    act.update_order('defend', 'zone_2', False, 1)
    act._resolve_target = lambda: Point2((80, 80))
    frame(act, 1)
    assert med.commands[-1] == ('move', Point2((80, 80)))
    assert act.loaded_counts == {'marine': 1}

    act.ai.enemy_units = Units([UnitStub(90, position=(35, 0), air_weapon=True)], act.ai)
    frame(act, 2)
    assert med.commands[-1] == (AbilityId.UNLOADALLAT_MEDIVAC, med.position)
    assert passenger.tag not in act.driven
    assert act.ai.bench_combat_tags == {1, 2, 99}

    # The unload result is observed, not inferred from the issued ability.
    med.passengers, med.cargo_used = [], 0
    passenger.position = med.position
    act.ai.units = Units([med, passenger], act.ai)
    frame(act, 3)
    assert act.phase == 'fight' and act.drop_unloaded
    assert act.loaded_counts == {} and act.alive_counts == {'medivac': 1, 'marine': 1}
    frame(act, 4)
    assert set(act.driven) == {1, 2}
    assert set(act._tags) == {1, 2}


@pytest.mark.parametrize("kind,ability", [
    (UnitTypeId.MEDIVAC, AbilityId.UNLOADALLAT_MEDIVAC),
    (UnitTypeId.WARPPRISM, AbilityId.UNLOADALLAT_WARPPRISM),
    (UnitTypeId.OVERLORDTRANSPORT, AbilityId.UNLOADALLAT_OVERLORD),
])
@pytest.mark.parametrize("withdraw", [True, False])
def test_rejected_unload_moves_to_different_ground_before_retry(kind, ability, withdraw):
    passenger = UnitStub(2)
    ship = UnitStub(1, kind, position=(0, 0), flying=True, passengers=[passenger], cargo_used=1)
    act = controller(own=[ship])
    act.ai.in_pathing_grid = lambda point: True
    act.ai.state = NS(action_errors=[])
    act._unload_here = True
    act.phase = "withdrawing" if withdraw else "unload"
    def step(t):
        act.ai.time = t
        if withdraw:
            assert not act._run_withdraw(act.ai.units)
        else:
            act._run_unload(act.ai.units, Point2((100, 0)))
    step(0)
    original = ship.position
    assert ship.commands[-1] == (ability, original)
    err = NS(unit_tag=7, ability_id=ability.value, result=ActionResult.CantUnloadUnitsThere.value)
    act.ai.state.action_errors = [err]
    step(1)
    assert ship.commands[-1] == (ability, original)
    err.unit_tag = ship.tag
    step(2)
    command, alternative = ship.commands[-1]
    assert command == "move" and alternative.distance_to(original) >= 2.5
    act.ai.state.action_errors = []
    ship.position = alternative
    step(3)
    assert ship.commands[-1] == (ability, alternative)
    assert not act.end_reason and not act.drop_unloaded
    act.ai.time = 16
    assert not act._rejected_unload_sites(ship)


@pytest.mark.parametrize("kind", [UnitTypeId.MEDIVAC, UnitTypeId.WARPPRISM, UnitTypeId.OVERLORDTRANSPORT])
def test_clear_finishes_current_drop_before_following_search_target(kind):
    ships = [UnitStub(i, kind, position=(92, 0), flying=True, cargo_used=1) for i in (1, 2)]
    act = controller(style="clear", own=ships)
    act.ai.in_pathing_grid = lambda point: True
    act.phase = "unload"
    act.ai.time = 1
    act._run_unload(act.ai.units, Point2((100, 0)))
    sites = [ship.commands[-1][1] for ship in ships]
    assert sites[0].distance_to(sites[1]) >= 2.5
    ships[0].cargo_used = 0
    act.ai.time = 2
    act._run_unload(act.ai.units, Point2((60, 0)))
    assert ships[1].commands[-1][1] == sites[1]
    act.update_order("attack", "zone_1", False, 1)
    assert act.phase == "transit"
    act._run_unload(act.ai.units, Point2((60, 0)))
    assert ships[1].commands[-1] == ("move", Point2((52, 0)))


def test_drop_timeout_tracks_progress_without_refreshing_on_oscillation():
    ship = UnitStub(1, UnitTypeId.OVERLORDTRANSPORT, position=(80, 0), flying=True, cargo_used=4)
    act = controller(own=[ship])
    act.phase = "unload"

    def step(t, x):
        act.ai.time = t
        ship.position = Point2((x, 0))
        act._run_unload(act.ai.units, Point2((100, 0)))
        return act.phase

    assert step(0, 80) == "unload"
    assert step(6, 85) == "unload"
    assert step(12, 90) == "unload"
    ship.cargo_used = 2
    assert step(18, 90) == "unload"
    assert step(24, 88) == "unload"
    assert step(29, 90) == "withdrawing"


def test_loaded_return_releases_only_after_unload_and_can_bind_again():
    act, med, passenger = loaded_controller(position=(30, 0))
    act.ai.bench_combat_tags = {1, 2, 99}
    act.ai.bench_group0_tags = set()
    frame(act)
    act.update_order('attack', 'zone_1', True, 1)
    assert not frame(act, 1)
    assert act.loaded_counts == {'marine': 1} and not act.ai.bench_group0_tags

    med.position = Point2((0, 0))
    passenger.position = med.position
    # Even a transitional on-map passenger must not be released while loaded.
    act.ai.units = Units([med, passenger, UnitStub(99)], act.ai)
    assert not frame(act, 2)
    assert med.commands[-1] == (AbilityId.UNLOADALLAT_MEDIVAC, med.position)
    assert act.ai.bench_combat_tags == {1, 2, 99}
    assert not act.ai.bench_group0_tags

    med.passengers, med.cargo_used = [], 0
    assert frame(act, 3)
    assert act.end_reason == 'withdrawn' and act.loaded_counts == {}
    assert act.ai.bench_group0_tags == {1, 2}
    assert act.ai.bench_combat_tags == {99}

    again = controller(own=[med, passenger, UnitStub(99)])
    again.ai = act.ai
    again.units = {'marine': 1, 'medivac': 1}
    again._bound, again._tags = False, []
    assert not frame(again, 4)
    assert set(again._tags) == {1, 2}
    assert again.ai.bench_combat_tags == {1, 2, 99}
    assert again.ai.bench_group0_tags == set()
    assert again.alive_counts == {'marine': 1, 'medivac': 1}


def test_withdraw_local_pickup_is_bounded_and_never_returns_for_distant_troops():
    med = carrier(position=(50, 0))
    near, far = UnitStub(2, position=(51, 0)), UnitStub(3, position=(80, 0))
    act = controller(own=[med, near, far])
    act.phase = 'withdrawing'
    frame(act)
    assert med.commands == [(AbilityId.LOAD_MEDIVAC, near)]
    assert act.driven == [3] and act.transport_activity == 'pickup'
    med.commands.clear()
    frame(act, 3)
    assert med.commands == [(AbilityId.LOAD_MEDIVAC, near)]
    assert 3 in act.driven and 1 not in act.driven


def test_withdraw_carrier_flies_to_a_nearby_passenger():
    med = carrier(position=(50, 0))
    marine = UnitStub(2, position=(60, 0))
    act = controller(own=[med, marine])
    act.phase = 'withdrawing'
    frame(act)
    assert med.commands == [('move', marine.position)]
    assert act.driven == [2]


def test_withdraw_warp_prism_and_overlord_transport_load():
    prism = UnitStub(1, UnitTypeId.WARPPRISM, position=(50, 0), flying=True, cargo_max=8)
    zealot = UnitStub(2, UnitTypeId.ZEALOT, position=(51, 0), cargo_size=2)
    act = controller(own=[prism, zealot])
    act.phase = 'withdrawing'
    frame(act)
    assert prism.commands == [(AbilityId.LOAD_WARPPRISM, zealot)]

    lord = UnitStub(3, UnitTypeId.OVERLORDTRANSPORT, position=(50, 0), flying=True, cargo_max=8)
    roach = UnitStub(4, UnitTypeId.ROACH, position=(51, 0), cargo_size=2)
    act = controller(own=[lord, roach])
    act.phase = 'withdrawing'
    frame(act)
    assert lord.commands == [(AbilityId.LOAD_OVERLORD, roach)]


def test_phased_warp_prism_enters_transport_mode_on_retreat():
    prism = UnitStub(1, UnitTypeId.WARPPRISMPHASING, position=(50, 0), flying=True)
    zealot = UnitStub(2, UnitTypeId.ZEALOT, position=(51, 0), cargo_size=2)
    act = controller(own=[prism, zealot])
    act.phase = 'withdrawing'
    frame(act)
    assert prism.commands == [(AbilityId.MORPH_WARPPRISMTRANSPORTMODE, None)]
    assert 2 in act.driven


def test_withdraw_under_contact_picks_up_the_nearest_wounded_first():
    med = carrier(position=(50, 0))
    wounded = UnitStub(2, position=(51, 0), health_percentage=.2)
    healthy = UnitStub(3, position=(51, 0), health_percentage=1)
    act = controller(own=[med, wounded, healthy], enemies=[UnitStub(90, position=(52, 0))])
    act.phase = 'withdrawing'
    frame(act)
    assert med.commands == [(AbilityId.LOAD_MEDIVAC, wounded)]
    assert act.driven == [3]


def test_progress_and_text_report_current_cargo_and_controller_activity():
    act, med, _ = loaded_controller()
    frame(act)
    bot = NS(_macro_tasks=[{'action': 'combat', 'task_id': 'internal', '_act': act,
                           'style': 'attack', 'target': 'zone_1', 'units': act.units}],
             units=act.ai.units, enemy_units=[], enemy_structures=[], zone_registry=None)
    row = BenchBot._collect_combat_progress(bot)['internal']
    assert row['transport']['loaded_units'] == {'marine': 1}
    assert row['transport']['activity'] == 'transit'
    text = render_observation_text({'combat': {'group_1': row}})
    assert 'currently loaded: marine 1' in text
    assert 'Transport activity: transit' in text
    assert 'internal' not in text
    combat_schema = next(
        row["function"]["parameters"] for row in tool_schemas()
        if row["function"]["name"] == "dispatch_group"
    )
    assert "transport" not in combat_schema.get("properties", {})
    for branch in combat_schema.get("oneOf", []):
        assert "transport" not in branch.get("properties", {})
