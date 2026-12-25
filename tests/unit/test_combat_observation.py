"""Public activity is observed evidence, not tactical success or intent."""
from tests.helpers.drive import drive
from sc2bench_env.interface.observations import observation_lines, render_brief_observation_text
from sc2bench_env.adapters.llm import LLMAdapter
from sc2bench_env.adapters.llm.tool_results import render_tool_result
from types import SimpleNamespace

import pytest

from sc2bench_env import Environment
from sc2bench_env.backends.fake import FakeBackend
from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
from sc2bench_env.backends.sharpy.combat_observation import observe_group_activity
from sc2bench_env.runtime.observation_builder import combat_summary

_ensure_runtime_paths()
from sc2.position import Point2
from sc2bench_env.backends.sharpy.bot import BenchBot


def unit(tag, x=0, y=0, **kwargs):
    result = SimpleNamespace(tag=tag, position=Point2((x, y)), is_visible=True,
                             weapon_cooldown=0, is_snapshot=False, is_memory=False,
                             is_hallucination=False)
    result.distance_to = lambda point: result.position.distance_to(point)
    result.__dict__.update(kwargs)
    return result


def test_no_visible_contact_is_zero_not_fighting():
    assert observe_group_activity([unit(1)], [], []) == {
        "visible_enemy_nearby": {"units": 0, "buildings": 0},
        "weapon_cooldown_active_count": 0,
    }


def test_split_group_reports_occupied_zones_and_incoming_subset():
    registry = SimpleNamespace(zone_ids=["zone_0", "zone_1", "zone_2"],
                               center_for={"zone_0": (0, 0), "zone_1": (40, 0),
                                           "zone_2": (100, 0)}.get)
    act = SimpleNamespace(_tags=[1, 2, 3], _bound=True, phase="fight",
                          alive_counts={"marine": 3}, regrouping_counts={"marine": 1})
    bot = SimpleNamespace(_macro_tasks=[{"action": "combat", "task_id": "task",
                                        "_act": act, "target": "zone_0"}],
                          units=[unit(1), unit(2, 1), unit(3, 100)],
                          enemy_units=[], enemy_structures=[], zone_registry=registry)
    progress = BenchBot._collect_combat_progress(bot)
    assert progress["task"]["nearest_zone"] == "zone_0"
    demand = SimpleNamespace(action="combat", demand_id="task", group="group_1",
                             style="attack", target="zone_0", units={"marine": 3})
    snapshot = SimpleNamespace(game_time_seconds=10, units={"marine": 3},
                               info={"combat_progress": progress})
    groups = combat_summary(snapshot, SimpleNamespace(active_demands=lambda: [demand]))
    assert groups["group_1"]["members_by_zone"] == {"zone_0": 2, "zone_2": 1}
    assert groups["group_1"]["alive"] == {"marine": 3}
    for text in (render_brief_observation_text({"combat": groups}),
                 render_tool_result("query_army_state", {"groups": groups})):
        assert "zone_0 2, zone_2 1" in text
        assert text.count("still regrouping: marine 1") == 1


def test_battlecruiser_recovery_is_live_disjoint_and_visible_in_both_views():
    from sc2.ids.ability_id import AbilityId as A
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env.runtime.query_tools import query_army_state

    def order(ability, target):
        return SimpleNamespace(ability=SimpleNamespace(id=ability), target=target)

    ships = [unit(i, type_id=U.BATTLECRUISER, health_percentage=hp / 550, orders=[])
             for i, hp in enumerate([160, 146, 189, 423, 146, 104, 145, 138, 164, 128, 156, 550])]
    for ship in ships[:2]:
        ship.orders = [order(A.EFFECT_TACTICALJUMP, Point2((0, 0)))]
    workers = [unit(100 + i, type_id=U.SCV, orders=[order(A.EFFECT_REPAIR_SCV, target)])
               for i, target in enumerate([0, 2, 2, 3])]
    workers.append(unit(110, 20, type_id=U.MULE, orders=[order(A.EFFECT_REPAIR_MULE, 4)]))
    act = SimpleNamespace(_tags=list(range(12)), _bound=True, phase="fight",
                          alive_counts={"battlecruiser": 12})
    bot = SimpleNamespace(_macro_tasks=[{"action": "combat", "task_id": "task",
                                        "_act": act, "target": "zone_9"}],
                          units=ships + workers, enemy_units=[], enemy_structures=[])
    progress = BenchBot._collect_combat_progress(bot)
    demand = SimpleNamespace(action="combat", demand_id="task", group="group_1",
                             style="attack", target="zone_9", units=act.alive_counts)
    snapshot = SimpleNamespace(game_time_seconds=1113, units=act.alive_counts,
                               info={"combat_progress": progress})
    groups = combat_summary(snapshot, SimpleNamespace(active_demands=lambda: [demand]))
    row = groups["group_1"]
    assert row["alive"] == {"battlecruiser": 12}
    assert row["battlecruiser_recovery"] == {"jumping": 2, "repair_target": 2, "critical": 7}
    obs = {"combat": groups, "own_forces": {"free": {}}}
    for text in (render_brief_observation_text(obs),
                 render_tool_result("query_army_state", query_army_state(obs))):
        assert text.count("2 using Tactical Jump, 2 targeted for repair, 7 others below 30% HP") == 1
    for ship in ships:
        ship.orders = []
        ship.health_percentage = 0.3
    bot.units = ships
    assert "battlecruiser_recovery" not in BenchBot._collect_combat_progress(bot)["task"]


def test_critical_battlecruisers_without_crew_do_not_report_automatic_recovery():
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.units import Units
    from sc2bench_env.backends.sharpy.combat_observation import battlecruiser_recovery
    from sc2bench_env.runtime.query_tools import query_army_state

    ships = [unit(i, type_id=U.BATTLECRUISER, health_percentage=0.2, orders=[]) for i in range(2)]
    bot = SimpleNamespace(supply_workers=0, already_pending=lambda _: 0,
                          can_afford=lambda kind, check_supply_cost: False)
    bot.units = Units(ships, bot)
    recovery = battlecruiser_recovery(ships, bot)
    assert recovery == {"critical_no_crew": 2}
    row = {"style": "attack", "phase": "executing", "target": "zone_9",
           "alive": {"battlecruiser": 2}, "battlecruiser_recovery": recovery}
    obs = {"combat": {"group_1": row}, "own_forces": {"free": {}}}
    for text in (render_brief_observation_text(obs),
                 render_tool_result("query_army_state", query_army_state(obs))):
        assert "2 below 30% HP, no repair crew" in text
        assert "automatic recovery takes priority" not in text


def test_regrouping_tracks_survivors_cargo_and_first_arrival():
    from sc2bench_env.backends.sharpy.combat_observation import update_regrouping

    joining = {4, 5, 6}
    transport = unit(4, 80, type_id="medivac", passengers=[unit(5, type_id="marine")])
    members = [unit(1), unit(2, 2), unit(3, 81), transport]
    assert update_regrouping(joining, members, {5}, str) == {"marine": 1, "medivac": 1}
    assert joining == {4, 5}
    transport.position = Point2((3, 0))
    assert update_regrouping(joining, members, {5}, str) == {}
    transport.position = Point2((80, 0))
    assert update_regrouping(joining, members, {5}, str) == {}
    assert update_regrouping({4, 5}, [transport], {5}, str) == {}


def test_regrouping_at_edge_of_main_body_counts_as_arrival():
    from sc2bench_env.backends.sharpy.combat_observation import update_regrouping

    joining = {4}
    members = [unit(1, -1), unit(2, 0), unit(3, 9), unit(4, 13, type_id="siege_tank")]
    assert update_regrouping(joining, members, set(), str) == {}
    assert not joining


@pytest.mark.parametrize("flags", [dict(is_visible=False), dict(is_snapshot=True),
                                  dict(is_memory=True), dict(is_hallucination=True)])
def test_fog_and_non_genuine_enemies_do_not_count(flags):
    assert observe_group_activity([unit(1)], [unit(2, **flags)], [])[
        "visible_enemy_nearby"] == {"units": 0, "buildings": 0}


def test_radius_is_per_member_not_centroid_and_enemy_not_double_counted():
    facts = observe_group_activity([unit(1, 0), unit(2, 80), unit(3, 1)],
                                   [unit(4, 15), unit(5, 40), unit(6, 95.01)],
                                   [unit(7, 80, is_ready=False)])
    assert facts["visible_enemy_nearby"] == {"units": 1, "buildings": 1}


def test_weapon_cooldown_is_independent_of_visible_enemies():
    facts = observe_group_activity([unit(1, weapon_cooldown=3), unit(2)], [], [])
    assert facts["weapon_cooldown_active_count"] == 1
    assert facts["visible_enemy_nearby"]["units"] == 0


def test_missing_members_or_cooldown_stays_unknown():
    assert observe_group_activity([], [unit(2)], []) == {
        "visible_enemy_nearby": None, "weapon_cooldown_active_count": None,
    }
    assert observe_group_activity([unit(1, weapon_cooldown=None)], [], [])[
        "weapon_cooldown_active_count"] is None


def test_bot_reports_execution_without_changing_internal_phase_or_orders():
    act = SimpleNamespace(
        _tags=[1], _bound=True, phase="fight", alive_counts={"marine": 1},
        _holding_since=12.5,
    )
    bot = SimpleNamespace(_macro_tasks=[{"action": "combat", "task_id": "task",
                                        "_act": act, "target": "zone_15"}],
                          units=[unit(1), unit(2, weapon_cooldown=5)],
                          enemy_units=[], enemy_structures=[], zone_registry=None)
    row = BenchBot._collect_combat_progress(bot)["task"]
    assert row["phase"] == "executing" and act.phase == "fight"
    assert row["holding_since_game_time"] == 12.5
    assert row["target"] == "zone_15"
    assert row["visible_enemy_nearby"] == {"units": 0, "buildings": 0}
    assert row["weapon_cooldown_active_count"] == 0  # Other groups cannot leak.


def test_completed_attack_is_identified_as_automatic_defend_hold():
    demand = SimpleNamespace(
        action="combat", demand_id="combat_3", group="group_3",
        style="attack", target="zone_14", units={"roach": 5, "zergling": 10},
    )
    manager = SimpleNamespace(active_demands=lambda: [demand])
    snapshot = SimpleNamespace(
        game_time_seconds=180,
        units={"roach": 5, "zergling": 6},
        info={"combat_progress": {"combat_3": {
            "style": "defend", "alive": {"roach": 5, "zergling": 6},
            "assigned": True, "phase": "executing", "nearest_zone": "zone_14",
            "holding_since_game_time": 135,
        }}},
    )

    row = combat_summary(snapshot, manager)["group_3"]

    assert row["style"] == "defend"
    assert row["phase"] == "holding_after_attack"
    assert row["attack_result"] == "target_confirmed_clear"
    assert row["holding_seconds"] == 45
    assert row["order_transition"] == {
        "from": "attack", "to": "defend",
        "reason": "target_confirmed_clear", "automatic": True,
    }
    text = "\n".join(observation_lines(SimpleNamespace(
        to_dict=lambda: {"combat": {"group_3": row}},
    )))
    assert "group_3: roach 5, zergling 6" in text
    assert "Current zone: zone_14" in text
    assert "Follow-up order: defend zone_14" in text
    assert "Defend order age: 45 s" in text
    assert "Previous order: attack zone_14 — completed" in text
    assert "Current order: defend zone_14" not in text

    detail = render_tool_result("query_army_state", {
        "as_of_game_time": 120,
        "groups": {"group_3": row},
    })
    assert "group_3: roach x5, zergling x6" in detail
    assert "Current zone: zone_14" in detail
    assert "Follow-up order: defend zone_14" in detail
    assert "Defend order age: 45 s" in detail
    assert "Previous order: attack zone_14 — completed" in detail
    assert "style=defend" not in detail


def test_fake_public_context_keeps_observations_unknown_and_rules_explicit():
    env = Environment(FakeBackend(), record_trajectory=False)
    try:
        env.reset()
        env.backend.units["marine"] = 2
        obs, _, _, _ = drive(env, [
            {"name": "dispatch_group", "arguments": {
                'source': "group_0", 'order': "attack",
                'target': "zone_15", 'units': {"marine": 2},
            }},
            {"name": "advance", "arguments": {'seconds': 1}},
        ])
        row = obs.combat["group_1"]
        assert row["phase"] == "executing"
        assert row["visible_enemy_nearby"] is None
        assert row["weapon_cooldown_active_count"] is None
        text = "\n".join(observation_lines(obs))
        assert "Current order: attack zone_15 — active" in text
        assert "Current order duration: 1 s" in text
        assert "Outbound groups: 1" in render_brief_observation_text(obs.to_dict())
        assert "Visible enemies within 15 of on-map members: unknown" in text
        prompt = LLMAdapter(race=env.config.race if env.config else "terran").system_prompt()
        assert "objectives rather than search waypoints" not in prompt
        from sc2bench_env.interface.platform_rules import ACTION_RULES
        assert "does not create a group" in ACTION_RULES["attack_group"]
        assert "whether or not the zone is currently visible" in ACTION_RULES["attack_group"]
        from sc2bench_env.interface.platform_rules import COMBAT_STYLE_RULES
        assert "Acceptance is not arrival or success" in COMBAT_STYLE_RULES
    finally:
        env.close()


def test_partial_defense_and_jumping_ship_do_not_claim_movement():
    from sc2bench_env.runtime.query_tools import query_army_state
    groups = {
        "group_1": {"style": "defend", "target": "zone_1", "phase": "executing",
                    "alive": {"marine": 33, "siege_tank": 10},
                    "auto_defense_units": {"marine": 30, "siege_tank": 10}},
        "group_2": {"style": "clear", "target": "zone_15", "phase": "target selected",
                    "alive": {"battlecruiser": 1}, "battlecruiser_recovery": {"jumping": 1}},
    }
    obs = {"combat": groups, "own_forces": {"free": {}}}
    for text in (render_brief_observation_text(obs),
                 render_tool_result("query_army_state", query_army_state(obs))):
        assert "partial automatic defense" in text
        assert "Other members: marine 3" in text
        assert "using Tactical Jump" in text and "approaching target" not in text
