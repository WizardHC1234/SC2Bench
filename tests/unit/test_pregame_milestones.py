"""Regression checks at the same file boundary used by the pre-game model."""
import pytest

from agents.react_agent.initialization.milestones import check_row
from agents.react_agent.initialization.stage import InitializationStage
from agents.react_agent.initialization.submission import check_milestone_supply
from sc2bench_env.catalog.knowledge import game_data
from sc2bench_env.interface.tools import ToolCall, tool_specs
from tests.unit.test_pregame_initialization import POLICY, linux_snapshot, plan


@pytest.mark.parametrize("label", ["SCVs", "workers", "workers total"])
def test_trailing_scv_counts_get_the_same_checks_as_leading_counts(label):
    text = plan().replace("60 workers, 3 bases, 4 gas structures", f"3 bases, 4 gas, 60 {label}")
    with game_data(linux_snapshot()):
        assert check_milestone_supply(text, "terran") == check_milestone_supply(plan(), "terran")
        short = check_milestone_supply(text.replace("60 " + label, "59 " + label), "terran")
        assert "199/200 supply (1 below target)" in " ".join(short["notes"])
        with pytest.raises(ValueError, match="201"):
            check_milestone_supply(text.replace("60 " + label, "61 " + label), "terran")


def test_opening_warnings_allow_the_model_to_revise_either_draft(tmp_path):
    stage = InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    opening = ("| Opening | 2:30 | 16 workers, 1 base, 1 refinery | 1 supply_depot, 1 barracks, "
               "1 barracks_techlab, Orbital Command | 4 marine |")
    text = plan().replace("| Opening | 0:00 | 12 workers, 1 base, 0 gas | — | — |", opening)
    text = text.replace("21 Supply Depots", "8 Supply Depots")
    write = stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": text}))
    assert "validation_issue" not in write.data
    issue = " ".join(write.data["notes"])
    assert "barracks queue cannot finish before" in issue
    assert "Need 200 supply, listed providers give 109" in issue
    policy = POLICY.replace("4 gas structures", "6 gas structures").replace(
        "1. By 14:00", "1. By 3:10 — Train Marines as soon as the Barracks is ready.\n2. By 14:00")
    feedback = stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": policy}))
    assert "validation_issue" not in feedback.data
    assert "Economy differs" in " ".join(feedback.data["notes"])
    assert feedback.data["review"] == {"planning.md": text, "policy.md": policy}
    submit = ToolCall("submit_strategy", {"path": "policy.md"})
    conflict = stage.call_tool(submit)
    assert conflict.status == "rejected"
    assert "Economy differs" in conflict.data["error"]["message"]
    assert stage.submission.accepted is None
    assert (tmp_path / "planning.md").read_text(encoding="utf-8") == text
    for path, old, new in [("planning.md", "2:30", "3:10"), ("planning.md", "8 Supply", "21 Supply"),
                           ("policy.md", "6 gas structures", "4 gas structures")]:
        result = stage.call_tool(ToolCall("edit_file", {"path": path, "old_text": old, "new_text": new}))
        assert result.status == "ok"
    accepted = stage.call_tool(submit)
    assert accepted.status == "ok" and accepted.data["supply_cap_by_row"] == [23, 200]
    saved = (tmp_path / "policy.md").read_text(encoding="utf-8")
    assert saved == policy.replace("6 gas structures", "4 gas structures")
    assert "Economy differs" not in " ".join(accepted.data["notes"])


@pytest.mark.parametrize("old,new,reason", [
    ("3 Factory Tech Labs", "4 Factory Tech Labs", "add-ons exceed"),
    ("3 Factory Tech Labs", "1 Factory Reactor", "factory_techlab for siege_tank"),
    ("1 Armory", "1 Engineering Bay", "armory for thor"),
    ("1 Armory", "1 Armory, infantry_weapons_2", "infantry_weapons_1"),
    ("1 Armory", "1 Armory, 4 Orbital Commands", "upgraded bases exceed"),
    ("4 gas structures", "0 gas structures", "requires gas"),
    ("14:00", "0:00", "must increase"),
])
def test_feasibility_issues_are_reported_for_review(old, new, reason):
    with game_data(linux_snapshot()):
        result = check_milestone_supply(plan().replace(old, new), "terran")
    assert result["supply_by_row"][-1] == 200
    assert reason in " ".join(result["notes"])


@pytest.mark.parametrize("old,new,reason", [
    ("1 Armory", "1 Armory, 2 stimpack", "once"),
    ("1 Armory", "1 Armory, 1 Stargate", "Unknown Terran"),
    ("14:00", "10:60", "m:ss"),
])
def test_invalid_milestone_fields_still_block_submission(old, new, reason):
    with game_data(linux_snapshot()), pytest.raises(ValueError, match=reason):
        check_milestone_supply(plan().replace(old, new), "terran")


def test_more_depots_cannot_repair_an_incomplete_roster():
    text = (plan("44 Marines, 12 Marauders, 6 Siege Tanks, 6 Medivacs")
            .replace("60 workers, 3 bases", "48 workers, 2 bases")
            .replace("21 Supply Depots", "20 Supply Depots"))
    with game_data(linux_snapshot()):
        for count in (14, 20, 22):
            draft = text.replace("20 Supply Depots", f"{count} Supply Depots")
            result = check_milestone_supply(draft, "terran")
            notes = " ".join(result["notes"])
            assert "146/200 supply (54 below target)" in notes
            assert ("Need 146 supply, listed providers give 142" in notes) == (count == 14)
            assert "Need 200 supply" not in notes


def test_deepseek_126_supply_draft_has_no_capacity_shortfall(tmp_path):
    stage = InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    draft = (plan("30 Marines, 14 Marauders, 4 Siege Tanks, 4 Medivacs")
             .replace("60 workers, 3 bases", "48 workers, 2 bases")
             .replace("21 Supply Depots", "12 Supply Depots"))
    feedback = stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": draft}))
    assert "validation_issue" not in feedback.data
    notes = " ".join(feedback.data["notes"])
    assert "126/200 supply (74 below target)" in notes
    assert "short 74 capacity" not in notes


def test_terran_roster_gap_is_neutral_in_both_drafts_and_submission(tmp_path):
    stage = InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    units = "40 Marines, 12 Marauders, 4 Medivacs"
    draft = plan(units).replace("60 workers", "30 workers")
    policy = POLICY.replace("At 200 supply", "Target roster").replace(
        "60 workers, 30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors",
        f"30 workers, {units}")
    issues = []
    for path, content in (("planning.md", draft), ("policy.md", policy)):
        result = stage.call_tool(ToolCall("write_file", {"path": path, "content": content}))
        assert "validation_issue" not in result.data
        issues.append(" ".join(result.data["notes"]))
    result = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert result.status == "ok"
    assert stage.submission.accepted["supply"] == 102
    for issue in [*issues, " ".join(result.data["notes"])]:
        assert "30 workers + 72 army = 102/200 supply (98 below target)" in issue
        assert "Increase the listed unit counts" not in issue and "Add 98 supply" not in issue


def test_terran_addons_and_supply_drops():
    row = ["A", "20:00", "12 workers, 1 base, 2 gas",
           "1 Supply Depot, 1 Barracks (1 Tech Lab), 1 Orbital Command, 1 supply_drop", ""]
    with game_data(linux_snapshot()):
        _, capacity, errors = check_row(row, 12, {"marauder": 8}, 28, {})
        assert not errors and capacity == 31
        row[3] = "1 Supply Depot, 1 Barracks, 2 supply_drops"
        assert "distinct Supply Depot" in " ".join(check_row(row, 12, {}, 12, {})[2])


def test_elapsed_time_and_completed_research_are_cumulative():
    first = ["A", "14:00", "60 workers, 3 bases, 4 gas", "21 Supply Depots, 6 Barracks, 1 Barracks Tech Lab, Stimpack", ""]
    second = ["B", "14:01", first[2], first[3].replace(", Stimpack", ""), ""]
    with game_data(linux_snapshot()):
        prior, _, issues = check_row(first, 60, {}, 60, {})
        assert not issues
        _, _, issues = check_row(second, 60, {"marine": 140}, 200, {}, prior)
        assert "Already researched: stimpack" in " ".join(issues)
        assert "barracks queue cannot finish" in " ".join(issues)
        second[3] = first[3]
        # Six in-flight Marines could finish just after the first checkpoint.
        assert not check_row(second, 60, {"marine": 6}, 66, {}, prior)[2]


def test_deepseek_army_fits_supply_but_one_tech_lab_cannot_complete_it():
    production = ("4 barracks, 2 barracks_reactor, 1 barracks_techlab, 1 factory, 1 factory_techlab, "
                  "1 starport, 1 starport_reactor, 1 engineering_bay, 1 armory, stimpack, combat_shield, "
                  "infantry_weapons_1, infantry_armor_1")
    economy = "48 workers, 2 bases, 3 gas"
    text = f"""| Milestone | Estimated time | Economy | Production and technology | Units by type |
| --- | --- | --- | --- | --- |
| M5 | 10:00 | {economy} | 15 supply_depot, {production} | 44 marine, 12 marauder, 6 siege_tank, 6 medivac |
| M6 | 12:00 | {economy} | 22 supply_depot, {production}, infantry_weapons_2 | 54 marine, 34 marauder, 6 siege_tank, 6 medivac |
"""
    with game_data(linux_snapshot()):
        early = check_milestone_supply(text, "terran")
        later = check_milestone_supply(text.replace("12:00", "19:00"), "terran")
        assert early["supply_by_row"] == later["supply_by_row"] == [146, 200]
        warning = "barracks with tech lab queue cannot finish"
        assert warning in " ".join(early["notes"])
        assert warning not in " ".join(later["notes"])


def test_opening_supply_and_worker_count_follow_bound_snapshot(windows_5016_snapshot):
    row = ["Start", "0:00", "12 workers, 1 base, 0 gas", "-", "—"]
    match = {"starting_state_by_map": {"A": {"workers": {"scv": 8}}, "B": {"workers": {"scv": 12}}}}
    _, cap, errors = check_row(row, 12, {}, 12, match)
    assert cap == 13
    assert len(errors) == 1 and errors[0].startswith("A: command_center queue")
    with game_data(linux_snapshot()):
        assert check_row(row, 12, {}, 12, match)[1] == 15


def test_geysers_are_checked_only_for_known_sites():
    opening = {"economy": {"bases_ready": 1, "gas_sites_buildable": 2}}
    row = ["Opening", "5:00", "12 workers, 1 base, 3 gas", "-", "-"]
    match = {"starting_state": opening}
    with game_data(linux_snapshot()):
        assert "Only 2 gas sites" in " ".join(check_row(row, 12, {}, 12, match)[2])
        row[2] = "12 workers, 2 bases, 3 gas"
        assert not check_row(row, 12, {}, 12, match)[2]
