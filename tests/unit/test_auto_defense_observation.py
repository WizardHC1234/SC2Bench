"""Temporary home defense remains visible without changing group ownership."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U

from sc2bench_env.adapters.llm.observation import platform_messages
from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.races.terran import TerranAdapter
from sc2bench_env.interface.observation_text import brief_combat_lines, combat_lines
from sc2bench_env.runtime.observation_builder import (
    combat_summary, compact_observation, own_forces_view,
)
from tests.unit.test_combat_execution import UnitStub


@pytest.mark.parametrize("style", ["attack", "clear", "defend"])
def test_withdrawing_group_does_not_advertise_an_obsolete_destination(style):
    from sc2bench_env.adapters.llm.tool_results import _render_army_state
    groups = {"group_1": {
        "style": style, "phase": "withdrawing", "target": "zone_13", "nearest_zone": "zone_4",
        "order_seconds": 50, "search": {"target_kind": "visible_structure"}, "alive": {"marine": 2},
    }}
    brief = "\n".join(brief_combat_lines(groups))
    assert "withdrawing to home; near zone_4" in brief
    for text in (brief, "\n".join(combat_lines(groups)), _render_army_state({"groups": groups})):
        assert "withdrawing to home" in text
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
    assert row["target"] == "zone_12" and row["phase"] == "approaching target"
    assert row["visible_enemy_nearby"] == {"units": 0, "buildings": 0}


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
    assert data["assigned"] == {unit: 2} and data["free"] == {unit: 1}
    for text in ("\n".join(brief_forces_lines(data, race=race)), _render_army_state({"own_forces": data})):
        assert "assigned to automatic defense outside groups" in text
    ai.bench_combat_tags.clear()
    data = own_forces_view(read_snapshot(ai, adapter)[0], manager).to_dict()
    assert data["assigned"] == data["home_defense"] == {unit: 2}
    assert "Unavailable from group_0 (assigned to automatic defense)" in "\n".join(brief_forces_lines(data, race=race))
    ai.bench_emergency_defense_tags.clear()
    snapshot = read_snapshot(ai, adapter)[0]
    assert "home_defense" not in own_forces_view(snapshot, manager).to_dict()
    assert snapshot.info["outside_pool"] == {unit: 2}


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
