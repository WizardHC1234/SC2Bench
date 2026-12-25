"""Temporary home defense remains visible without changing group ownership."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2

from sc2bench_env.adapters.llm.observation import platform_messages
from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.races.terran import TerranAdapter
from sc2bench_env.interface.observation_text import brief_combat_lines, combat_lines
from sc2bench_env.runtime.observation_builder import (
    combat_summary, compact_observation, own_forces_view,
)
from tests.unit.test_combat_execution import UnitStub


def army_views(row, race="terran"):
    from sc2bench_env.adapters.llm.tool_results import render_tool_result
    from sc2bench_env.interface.observations import render_observation_text
    from sc2bench_env.runtime.query_tools import query_army_state

    data = {"game": {"race": race}, "combat": {"group_1": row}}
    query = query_army_state(data)
    return (platform_messages("contract", data)[1]["content"], render_observation_text(data),
            render_tool_result("query_army_state", query))


@pytest.mark.parametrize("style", ["attack", "clear"])
def test_recovery_priority_only_describes_a_wholly_critical_group(style):
    row = {"style": style, "target": "zone_11", "status": "active", "phase": "executing",
           "nearest_zone": "zone_0", "order_seconds": 134, "alive": {"battlecruiser": 1},
           "battlecruiser_recovery": {"critical": 1}}
    for text in army_views(row):
        assert "automatic recovery takes priority" in text
        assert "order active" not in text
    for change in ({"alive": {"battlecruiser": 2}}, {"phase": "withdrawing"},
                   {"auto_defense_units": {"battlecruiser": 1}}):
        for text in army_views({**row, **change}):
            assert "automatic recovery takes priority" not in text


@pytest.mark.parametrize("race,unit", [("terran", "marine"), ("protoss", "stalker"), ("zerg", "mutalisk")])
@pytest.mark.parametrize("style", ["attack", "defend", "clear"])
def test_whole_group_on_automatic_defense_pauses_order_only_in_text(race, unit, style):
    row = {"style": style, "target": "zone_12", "status": "active", "nearest_zone": "zone_2",
           "phase": "searching" if style == "clear" else "executing", "order_seconds": 30,
           "alive": {unit: 14}, "auto_defense_units": {unit: 14}}
    if style == "clear":
        row["search"] = {"target_kind": "visible_structure", "parties": [{"units": 14, "zone": "zone_11"}]}
    before = deepcopy(row)
    for text in army_views(row, race):
        assert text.count("paused for automatic defense") == 1
        assert ("clear -> zone_12" if style == "clear" else f"{style} zone_12") in text
        assert "zone_2" in text and "executing" not in text and "searching" not in text
        assert "order active" not in text and "— active" not in text
        assert "Search:" not in text and "zone_11" not in text
    assert row == before
    row["auto_defense_units"] = {unit: 13}
    for text in army_views(row, race):
        assert "paused" not in text
        assert f"assigned to automatic defense: {unit} 13" in text
    row.pop("auto_defense_units")
    assert row["phase"] in army_views(row, race)[0]


def test_full_automatic_defense_does_not_override_recall_request():
    row = {"style": "attack", "target": "zone_12", "phase": "recall_pending",
           "alive": {"stalker": 2}, "auto_defense_units": {"stalker": 2},
           "recall": {"status": "pending", "waiting_for": "automatic_defense"}}
    for text in army_views(row, "protoss"):
        assert "Nexus Recall pending" in text and "paused" not in text and "zone_12" not in text


@pytest.mark.parametrize("style", ["attack", "clear", "defend"])
def test_withdrawing_group_does_not_advertise_an_obsolete_destination(style):
    from sc2bench_env.adapters.llm.tool_results import _render_army_state
    groups = {"group_1": {
        "style": style, "phase": "withdrawing", "target": "zone_13", "nearest_zone": "zone_4",
        "order_seconds": 50, "search": {"target_kind": "visible_structure"}, "alive": {"marine": 2},
        "auto_defense_units": {"marine": 2},
    }}
    brief = "\n".join(brief_combat_lines(groups))
    assert "withdrawing to home; near zone_4" in brief
    for text in (brief, "\n".join(combat_lines(groups)), _render_army_state({"groups": groups})):
        assert "withdrawing to home" in text and "paused" not in text
        assert "zone_13" not in text and "Search:" not in text and "50 s" not in text


def backend_progress():
    passenger = UnitStub(5)
    members = [UnitStub(1, U.SIEGETANKSIEGED), UnitStub(2),
               UnitStub(3, U.MEDIVAC, flying=True, passengers=[passenger]), passenger]
    unrelated = UnitStub(4)
    act = NS(_tags=[1, 2, 3, 5, 99], _bound=True, phase="fight", style="attack",
             alive_counts={"marine": 2, "siege_tank": 1, "medivac": 1})
    bot = NS(_macro_tasks=[{"action": "combat", "task_id": "task", "_act": act,
                            "target": "zone_9", "units": dict(act.alive_counts)}],
             units=[*members, unrelated], enemy_units=[], enemy_structures=[],
             adapter=TerranAdapter(), zone_registry=None,
             bench_emergency_defense_tags={1, 2, 4, 5, 99})
    return bot, act


def public_summary(row):
    demand = NS(action="combat", demand_id="task", group="group_1", style="attack",
                target="zone_9", units=dict(row["alive"]))
    manager = NS(race="terran", active_demands=lambda: [demand])
    snapshot = BackendSnapshot(units={"marine": 4, "siege_tank": 1, "medivac": 1},
                               info={"combat_progress": {"task": row}})
    groups = combat_summary(snapshot, manager)
    forces = own_forces_view(snapshot, manager, combat=groups)
    return groups, forces


def test_backend_counts_only_live_on_map_members_and_normalizes_alternate_forms():
    bot, act = backend_progress()
    before = dict(act.alive_counts)
    row = BenchBot._collect_combat_progress(bot)["task"]
    assert row["auto_defense_units"] == {"marine": 1, "siege_tank": 1}
    assert row["alive"] == before and act.alive_counts == before
    assert row["member_tags"] == [1, 2, 3, 5, 99]


def test_clear_selected_remote_target_is_not_enemy_contact():
    bot, act = backend_progress()
    act.style = "clear"
    act.clear_search = NS(phase="engaging", current=NS(zone_id="zone_12"), observation=lambda: {})
    row = BenchBot._collect_combat_progress(bot)["task"]
    assert row["target"] == "zone_12" and row["phase"] == "target selected"
    assert row["visible_enemy_nearby"] == {"units": 0, "buildings": 0}


def test_attack_sees_where_defenders_were_sent_and_which_members_reported_contact():
    bot, _ = backend_progress()
    bot.bench_defense_targets = {1: "zone_0", 2: "zone_1", 4: "zone_8"}
    bot.units[2].position = Point2((80, 0))
    bot.enemy_units = [UnitStub(99)]
    row = BenchBot._collect_combat_progress(bot)["task"]
    groups, forces = public_summary(row)
    compact = compact_observation({"combat": groups, "own_forces": forces.to_dict()})
    group = compact["combat"]["group_1"]
    assert group["auto_defense_targets"] == {"zone_0": 1, "zone_1": 1}
    for text in army_views(group):
        assert text.count("Defense targets: zone_0 (1), zone_1 (1)") == 1
        assert text.count("only near automatic defenders") == 1
    bot.enemy_units.append(UnitStub(100, position=(80, 0)))
    assert "contact_only_near_defenders" not in BenchBot._collect_combat_progress(bot)["task"]


@pytest.mark.parametrize("race,kind,name", [
    ("terran", U.MARINE, "marine"), ("protoss", U.STALKER, "stalker"),
    ("zerg", U.HYDRALISK, "hydralisk"),
])
def test_only_automatic_defenders_have_a_target_in_range(race, kind, name):
    from sc2bench_env.backends.sharpy.races import get_adapter

    bot, act = backend_progress()
    bot.adapter = get_adapter(race)
    act._tags = [1, 2]
    act.alive_counts = {name: 2}
    bot.units = [UnitStub(1, kind), UnitStub(2, kind, position=(14, 0))]
    bot.bench_emergency_defense_tags = {1}
    bot.knowledge = NS(unit_values=NS(real_range=lambda unit, enemy: 5))
    enemy = UnitStub(3, position=(3, 0))
    bot.enemy_units = [enemy]

    def views():
        row = BenchBot._collect_combat_progress(bot)["task"]
        demand = NS(action="combat", demand_id="task", group="group_1", style="attack",
                    target="zone_9", units=act.alive_counts)
        manager = NS(race=race, active_demands=lambda: [demand])
        snapshot = BackendSnapshot(units=act.alive_counts, info={"combat_progress": {"task": row}})
        groups = combat_summary(snapshot, manager)
        compact = compact_observation({"combat": groups})["combat"]["group_1"]
        return (*army_views(groups["group_1"], race), *army_views(compact, race))

    # Both subsets see a nearby enemy, but only the borrowed unit can reach it.
    for text in views():
        assert text.count("Visible enemy in weapon range (automatic defenders only)") == 1
        assert "only near automatic defenders" not in text

    bot.units[1].position = Point2((7, 0))
    for text in views():
        assert "Visible enemy in weapon range" in text
        assert "automatic defenders only" not in text

    enemy.can_be_attacked = False
    for text in views():
        assert "in weapon range" not in text


def test_fighting_at_home_does_not_signal_engagement_at_the_clear_target():
    bot, act = backend_progress()
    act.style = "clear"
    act.clear_search = NS(phase="engaging", current=NS(zone_id="zone_12"), observation=lambda: {})
    bot.units[2].position = Point2((80, 0))
    bot.enemy_units = [UnitStub(99)]
    assert BenchBot._collect_combat_progress(bot)["task"]["phase"] == "target selected"
    bot.enemy_units.append(UnitStub(100, position=(80, 0)))
    assert BenchBot._collect_combat_progress(bot)["task"]["phase"] == "engaging"


@pytest.mark.parametrize("race,unit", [("terran", "marine"), ("protoss", "stalker"), ("zerg", "roach")])
def test_automatic_defense_of_the_ordered_zone_does_not_claim_a_diversion(race, unit):
    row = {"style": "defend", "target": "zone_1", "phase": "executing", "alive": {unit: 3},
           "auto_defense_units": {unit: 3}, "auto_defense_targets": {"zone_1": 3}}
    for text in army_views(row, race):
        assert "defend zone_1; automatic defense of the same zone" in text
        assert "paused" not in text
    for goals in ({"zone_0": 3}, {"zone_1": 2}, {"zone_0": 1, "zone_1": 2}):
        for text in army_views({**row, "auto_defense_targets": goals}, race):
            assert "paused for automatic defense" in text


@pytest.mark.parametrize("name", ["marine", "stalker", "mutalisk"])
def test_current_frame_casualty_is_not_replaced_by_home_unit_of_same_type(name):
    bot, act = backend_progress()
    act._tags = [2, 99]
    act.alive_counts = {name: 2}
    row = BenchBot._collect_combat_progress(bot, {name: [2, 4]})["task"]
    assert row["alive"] == {name: 1}
    assert act.alive_counts == {name: 2}


def test_live_group_counts_include_passengers_once():
    bot, _ = backend_progress()
    ready = {"marine": [2, 4, 5], "siege_tank": [1], "medivac": [3]}
    row = BenchBot._collect_combat_progress(bot, ready)["task"]
    assert row["alive"] == {"marine": 2, "siege_tank": 1, "medivac": 1}
    assert row["transport"]["loaded_units"] == {"marine": 1}


@pytest.mark.parametrize("tags", [set(), {4, 99}])
def test_backend_omits_empty_auto_defense_counts(tags):
    bot, _ = backend_progress()
    bot.bench_emergency_defense_tags = tags
    assert "auto_defense_units" not in BenchBot._collect_combat_progress(bot)["task"]


def test_auto_defense_preserves_living_ownership_and_does_not_duplicate_home_pool():
    bot, act = backend_progress()
    row = BenchBot._collect_combat_progress(bot)["task"]
    groups, forces = public_summary(row)
    assert groups["group_1"]["auto_defense_units"] == {"marine": 1, "siege_tank": 1}
    assert groups["group_1"]["alive"] == act.alive_counts
    assert groups["group_0"]["alive"] == {"marine": 2}
    assert forces.assigned == act.alive_counts
    assert forces.free == {"marine": 2}


@pytest.mark.parametrize("race,unit", [("terran", "marine"), ("protoss", "stalker"), ("zerg", "hydralisk")])
def test_home_defense_reports_only_unavailable_non_mission_members(race, unit, monkeypatch):
    from sc2bench_env.adapters.llm.tool_results import _render_army_state
    from sc2bench_env.backends.sharpy.races import get_adapter
    from sc2bench_env.backends.sharpy.state_reader import read_snapshot
    from sc2bench_env.interface.observation_text import brief_forces_lines
    from tests.unit.test_platform_information import building
    from tests.unit.test_race_production_orders import Units

    units = Units(building(unit.upper(), tag) for tag in (1, 2, 3))
    for u in units:
        u.is_structure = False
    ai = NS(structures=Units(), units=units, gas_buildings=Units(), townhalls=Units(),
            state=NS(upgrades=[]), bench_group0_tags={3}, bench_combat_tags={2},
            bench_emergency_defense_tags={1, 2, 99})
    manager = NS(race=race, active_demands=lambda: [])
    adapter = get_adapter(race)
    monkeypatch.setattr(adapter, "read_ability_facts", lambda *_: {})
    monkeypatch.setattr(adapter, "read_production_capacity", lambda *_: {})
    snapshot = read_snapshot(ai, adapter)[0]
    data = own_forces_view(snapshot, manager).to_dict()
    assert data["home_defense"] == {unit: 1}
    assert "outside_pool" not in data
    assert data["assigned"] == {unit: 2} and data["free"] == {unit: 1}
    for text in ("\n".join(brief_forces_lines(data, race=race)), _render_army_state({"own_forces": data})):
        assert "assigned to automatic defense outside groups" in text
    ai.bench_combat_tags.clear()
    data = own_forces_view(read_snapshot(ai, adapter)[0], manager).to_dict()
    assert data["assigned"] == data["home_defense"] == {unit: 2}
    assert "Unavailable from group_0 (assigned to automatic defense)" in "\n".join(brief_forces_lines(data, race=race))
    ai.bench_emergency_defense_tags.remove(2)
    data = own_forces_view(read_snapshot(ai, adapter)[0], manager).to_dict()
    assert data["home_defense"] == data["outside_pool"] == {unit: 1}
    assert data["free"] == {unit: 1}
    assert f"Other ungrouped: {unit} x1" in _render_army_state({"own_forces": data})
    ai.bench_emergency_defense_tags.clear()
    snapshot = read_snapshot(ai, adapter)[0]
    data = own_forces_view(snapshot, manager).to_dict()
    assert "home_defense" not in data
    assert snapshot.info["outside_pool"] == data["outside_pool"] == {unit: 2}
    assert f"Unavailable from group_0 (ungrouped): {unit} 2" in brief_forces_lines(data, race=race)


@pytest.mark.parametrize("race,unit", [("terran", "viking"), ("protoss", "colossus"), ("zerg", "roach")])
def test_ungrouped_units_are_a_subset_of_unavailable_in_brief_and_query(race, unit):
    from sc2bench_env.adapters.llm.tool_results import render_tool_result
    from sc2bench_env.interface.observations import render_observation_text
    from sc2bench_env.runtime.query_tools import query_army_state

    snapshot = BackendSnapshot(units={unit: 3}, info={
        "unavailable_army": {unit: 2}, "outside_pool": {unit: 1},
    })
    groups = {"group_0": {"alive": {unit: 1}}, "group_1": {"alive": {unit: 1}}}
    forces = own_forces_view(snapshot, NS(race=race, active_demands=lambda: []), combat=groups)
    data = {"game": {"race": race}, "combat": groups, "own_forces": forces.to_dict()}
    assert forces.free == {unit: 1} and forces.assigned == {unit: 2}
    query = query_army_state(data, groups=["group_0"])
    assert query["own_forces"]["outside_pool"] == {unit: 1}
    brief = platform_messages("contract", data)[1]["content"]
    detail = render_tool_result("query_army_state", query)
    assert f"Available for deployment: {unit} 1" in brief
    assert f"Available from group_0: {unit} x1" in detail
    for text, prefix in ((brief, ""), (render_observation_text(data), ""), (detail, "x")):
        assert text.count("ungrouped") == 1
        assert f"Unavailable from group_0: {unit} {prefix}2 | Of these, ungrouped: {unit} {prefix}1" in text
        assert "automatic defense" not in text


def test_auto_defense_survives_compaction_and_reaches_actual_model_text():
    bot, _ = backend_progress()
    row = BenchBot._collect_combat_progress(bot)["task"]
    groups, forces = public_summary(row)
    data = {"combat": groups, "own_forces": forces.to_dict()}
    before = deepcopy(data)
    compact = compact_observation(data)
    assert compact["combat"]["group_1"]["auto_defense_units"] == {"marine": 1, "siege_tank": 1}
    from sc2bench_env.adapters.llm.tool_results import _render_army_state
    expected = "Of these, assigned to automatic defense: marine 1, siege_tank 1"
    for text in ("\n".join(combat_lines(groups)), "\n".join(brief_combat_lines(groups)),
                 _render_army_state({"groups": groups}),
                 platform_messages("contract", data)[1]["content"]):
        assert text.count(expected) == 1
        assert "Auto defense units:" not in text
    assert data == before


@pytest.mark.parametrize("counts", [None, {}])
def test_empty_auto_defense_adds_no_text(counts):
    row = {"style": "attack", "target": "zone_9", "alive": {"marine": 2}}
    if counts is not None:
        row["auto_defense_units"] = counts
    groups = {"group_1": row}
    for render in (combat_lines, brief_combat_lines):
        text = "\n".join(render(groups))
        assert "assigned to automatic defense" not in text
        assert "Auto defense units" not in text
