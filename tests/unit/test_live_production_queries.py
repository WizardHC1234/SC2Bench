"""Production queries use the current decision snapshot without changing the tech tree."""
from copy import deepcopy

import pytest

from sc2bench_env.adapters.llm.tool_results import render_tool_result
from sc2bench_env.runtime.query_tools import query_production_state, run_query

pytestmark = pytest.mark.usefixtures("windows_5016_snapshot")


def test_busy_tech_lab_and_pending_addon_are_visible_in_tank_query():
    lab = {"action": "build", "target": "factory_techlab", "remaining": 1}
    tank = {"action": "train", "target": "siege_tank", "remaining": 2}
    obs = {
        "production_priority": [lab, {"action": "build", "target": "starport"}, tank],
        "building": {"factory": {"completed": 3}, "factory_techlab": {"under_construction": 1},
                     "starport": {"under_construction": 1}},
        "production": [{"facility": "factory", "free_slots": 3, "capacity": 4,
                        "techlab_hosts": 1, "free_techlab_slots": 0}],
    }
    before = deepcopy(obs)
    result = query_production_state(obs, targets=["siege_tank", "hellion"])
    assert result["persistent_work"] == [lab, tank]
    assert result["observed_work"]["construction"] == {"factory_techlab": 1}
    text = render_tool_result("query_production_state", result)
    assert "siege_tank via factory + Tech Lab: free slots 0/1" in text
    assert "hellion via factory: free slots 3/4" in text
    assert "starport" not in text
    filtered = query_production_state(obs, actions=["train"], targets=["siege_tank"])
    assert filtered["persistent_work"] == [tank]
    assert filtered["infrastructure"]["factory_techlab"]["under_construction"] == 1
    assert obs == before


def test_missing_addon_metadata_never_falls_back_to_general_slots():
    obs = {"production": [{"facility": "factory", "free_slots": 2, "capacity": 2}]}
    row = query_production_state(obs, targets=["siege_tank"])["target_capacity"][0]
    assert row["free_slots"] is None and row["capacity"] is None


def test_protoss_reserved_gateways_warp_cooldown_and_free_templar():
    obs = {"production": [
        {"facility": "gateway", "capacity": 4, "free_slots": 3,
         "reserved_for_morph": 2, "waiting_for_queue": 1},
        {"facility": "warpgate", "capacity": 3, "ready_to_warp": 1, "cooling": 2},
    ], "own_forces": {"free": {"high_templar": 1, "dark_templar": 2}}}
    result = query_production_state(obs, race="protoss", targets=["stalker", "archon"])
    rows = {row["facility"]: row for row in result["target_capacity"]}
    assert rows["gateway"]["free_slots"] == rows["gateway"]["capacity"] == 2
    gateway = result["production_capacity"][0]
    assert (gateway["free_slots"], gateway["capacity"]) == (2, 2)
    assert obs["production"][0]["free_slots"] == 3
    assert rows["warpgate"]["free_slots"] == 1
    assert rows["templar pairs"]["available"] == 1


def test_extra_warpgate_order_identifies_missing_gateway_without_changing_wait_state():
    from sc2bench_env.interface.observations import render_brief_observation_text, render_observation_text

    obs = {
        "game": {"race": "protoss"},
        "building": {"warpgate": {"completed": 3}},
        "research": {"warp_gate": "completed"},
        "production_priority": [{"action": "build", "target": "warpgate", "remaining": 1,
                                 "state": "waiting_to_start", "waiting_for": "source_unit_unavailable"}],
    }
    result = query_production_state(obs, race="protoss", targets=["warpgate"])
    assert result["persistent_work"][0]["waiting_for"] == "source_unit_unavailable"
    for text in (render_brief_observation_text(obs), render_observation_text(obs),
                 render_tool_result("query_production_state", result)):
        assert "no completed Gateway to convert" in text


def test_zerg_sources_are_distinct_from_hatchery_queue():
    obs = {"production": [
        {"facility": "hatchery", "capacity": 2, "free_slots": 0},
        {"facility": "larva", "free_slots": 4},
        {"facility": "baneling_source", "source_available": 3},
    ]}
    result = query_production_state(obs, race="zerg", targets=["zergling"])
    assert result["target_capacity"][0]["batch_size"] == 2
    assert result["target_capacity"][0]["available"] == 4
    assert [row["facility"] for row in result["production_capacity"]] == ["larva"]
    result = query_production_state(obs, race="zerg", targets=["baneling"])
    assert result["target_capacity"][0]["available"] == 3
    assert "larva" not in render_tool_result("query_production_state", result)
    mixed = query_production_state(obs, race="zerg", targets=["zergling", "baneling"])
    assert {row["facility"] for row in mixed["production_capacity"]} == {"larva", "baneling_source"}
    mixed = query_production_state(obs, race="zerg", targets=["zergling", "queen"])
    rows = {row["target"]: row for row in mixed["target_capacity"]}
    assert rows["queen"]["free_slots"] == 0 and rows["zergling"]["available"] == 4
    text = render_tool_result("query_production_state", mixed)
    assert "queen via queen_training: free slots 0/2" in text
    assert "queen_training (free slots 0/2)" in text


def test_progress_only_for_live_own_race_keeps_static_steps():
    tool = "query_prerequisite_path"
    args = {"race": "terran", "target": "siege_tank"}
    obs = {"game": {"race": "terran", "game_time_seconds": 627},
           "building": {"barracks": {"completed": 1}, "factory": {"completed": 2},
                        "factory_techlab": {"under_construction": 1}},
           "own_forces": {"army": {"siege_tank": 2}},
           "training": {"siege_tank": {"in_production": 1, "waiting_to_produce": 4}}}
    static = run_query(tool, args)
    foreign = run_query(tool, args, observation={**obs, "game": {"race": "zerg"}}, race="zerg")
    assert static == foreign
    assert "Status" not in render_tool_result(tool, static)
    live = run_query(tool, args, observation=obs)
    assert "Requires | Status at 10:27" in render_tool_result(tool, live)
    states = {step["target"]: step.pop("status") for step in live["steps"]}
    assert live["steps"] == static["steps"]
    assert states["supply_depot"] == "missing"
    assert states["factory"] == "ready"
    assert states["factory_techlab"] == "under construction"
    assert states["siege_tank"] == "living 2, training 1, queued 4"


@pytest.mark.parametrize("race,target,building,research,key,expected", [
    ("protoss", "zealot", {"warpgate": {"completed": 1}}, {}, "gateway", "ready via warpgate"),
    ("protoss", "warpgate", {"warpgate": {"completed": 1}}, {"warp_gate": "completed"}, "gateway", "missing"),
    ("protoss", "warpgate", {"gateway": {"under_construction": 1}, "warpgate": {"completed": 2}},
     {"warp_gate": "completed"}, "gateway", "under construction"),
    ("zerg", "mutalisk", {"greater_spire": {"completed": 1}}, {}, "spire", "ready via greater_spire"),
    ("zerg", "greater_spire", {"greater_spire": {"completed": 1}}, {}, "spire", "missing"),
    ("terran", "infantry_weapons_2", {}, {"infantry_weapons_1": "in_progress"}, "infantry_weapons_1", "in progress"),
    ("terran", "marine", {"barracks": {"waiting_to_start": 1}}, {}, "barracks", "queued"),
])
def test_dependency_status(race, target, building, research, key, expected):
    result = run_query("query_prerequisite_path", {"target": target, "race": race}, race=race,
                       observation={"building": building, "research": research})
    assert {step["target"]: step["status"] for step in result["steps"]}[key] == expected
