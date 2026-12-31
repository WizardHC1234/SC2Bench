"""Direct cost deltas are recomputed from the saved milestones, independent of prior tool calls."""
from agents.react_agent.initialization.budget import interval_budget
from agents.react_agent.initialization.milestones import Milestone
from sc2bench_env.catalog.knowledge import game_data
from tests.unit.test_pregame_initialization import linux_snapshot


def test_interval_costs_include_only_new_work_and_account_for_morphs():
    opening = {"workers": {"scv": 12}, "ready_buildings": {"command_center": 1, "supply_depot": 1},
               "army": {"marine": 1}, "support": {"medivac": 1}}
    first = Milestone(120, 1, 1, 14, {"supply_depot": 1, "orbital_command": 1}, {"marine": 2, "medivac": 1})
    second = Milestone(360, 2, 1, 14, {**first.production, "planetary_fortress": 1, "stimpack": 1},
                       {"marine": 1, "medivac": 1})
    last = Milestone(420, 2, 1, 14, second.production, second.units)
    with game_data(linux_snapshot()):
        result = interval_budget([first, second, last], {"starting_state": opening})
    assert result == {"interval_costs": [
        {"end": "2:00", "minerals": 375, "gas": 0},    # 2 SCVs, a refinery, an Orbital and a Marine
        {"end": "6:00", "minerals": 650, "gas": 250},  # a CC, a planetary upgrade and Stimpack
        {"end": "7:00", "minerals": 0, "gas": 0},
    ]}


def test_existing_upgraded_base_and_gas_structure_are_credited():
    opening = {"economy": {"worker_count": 15}, "ready_buildings": {"orbital_command": 1, "refinery": 1}}
    row = Milestone(120, 1, 1, 15, {"orbital_command": 1}, {})
    assert interval_budget([row], {"starting_state": opening}) == {
        "interval_costs": [{"end": "2:00", "minerals": 0, "gas": 0}]}


def test_gas_note_is_cumulative_and_allows_starting_stock_and_savings():
    opening = {"economy": {"worker_count": 12, "bases_ready": 1, "gas_sites_operational": 1, "vespene": 0}}
    rows = [Milestone(240, 1, 1, 12, {}, {}), Milestone(300, 1, 1, 12, {}, {"siege_tank": 6}),
            Milestone(360, 1, 1, 12, {}, {"siege_tank": 8})]
    with game_data(linux_snapshot()):
        result = interval_budget(rows, {"starting_state": opening})
        assert result["budget_notes"] == [
            "6:00: cumulative gas cost 1000 exceeds estimated 936 available with fully staffed refineries at 156 gas/min each."]
        opening["economy"]["vespene"] = 64
        assert "budget_notes" not in interval_budget(rows, {"starting_state": opening})


def test_unknown_opening_does_not_invent_costs_or_income():
    rows = [Milestone(90, 1, 1, 12, {}, {}), Milestone(120, 1, 1, 12, {}, {"siege_tank": 2})]
    a = {"workers": {"scv": 12}, "ready_buildings": {"command_center": 1}}
    b = {**a, "workers": {"scv": 10}}
    with game_data(linux_snapshot()):
        for match in [{}, {"starting_state_by_map": {"A": a, "B": b}}]:
            assert interval_budget(rows, match) == {"interval_costs": [{"end": "2:00", "minerals": 300, "gas": 250}]}
