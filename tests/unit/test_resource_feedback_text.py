"""Waiting reasons remain consistent across observations and tool results."""
from copy import deepcopy

import pytest

from sc2bench_env.adapters.llm import adapter, tool_results
from sc2bench_env.interface import observation_text
from sc2bench_env.interface.tools import ToolCall, ToolResult


def row(reason, *, remaining=3):
    return {
        "action": "train", "target": "marine", "state": "waiting_to_start",
        "remaining": remaining, "in_production": 0,
        "waiting_to_produce": remaining, "cancellable_count": remaining,
        "waiting_for": reason,
    }




@pytest.mark.parametrize("reason,expected", [
    ("minerals", "mineral budget (after earlier requests)"),
    ("vespene", "gas budget (after earlier requests)"),
    ("minerals_and_vespene", "mineral and gas budget (after earlier requests)"),
    ("resources", "resource budget unavailable (including earlier spending priority)"),
    ("producer_busy", "all compatible production lanes are currently occupied"),
    ("production_slot", "compatible production is currently busy"),
    ("supply", "insufficient available supply"),
    ("energy", "insufficient available energy"),
])
def test_waiting_reason_is_consistent_in_obs_receipt_and_query(reason, expected):
    work = [row(reason)]
    original = deepcopy(work)
    brief = "\n".join(observation_text.brief_priority_lines(work))
    detail = "\n".join(observation_text.priority_lines(work))
    receipt = adapter.LLMAdapter().render_tool_result(
        ToolCall("train", {"target": "marine", "count": 2}),
        ToolResult(status="staged", data={
            "action": "train", "request": {"target": "marine", "count": 2},
            "effect": {"added": 2, "unfinished_before": 3, "unfinished_after": 5},
            "execution": "not_started_until_advance", "production_tasks": work,
        }),
    )
    query = tool_results.render_tool_result("query_production_state", {"persistent_work": work})
    for text in (brief, detail):
        assert expected in text
    tool_expected = reason if reason in ("producer_busy", "production_slot") else expected
    assert ("producer busy" if reason == "producer_busy" else expected) in receipt
    for text in (brief, detail, receipt, query):
        assert "waiting for waiting for" not in text
    assert "Status: staged | train marine x2\nUnfinished: 3 -> 5" in receipt
    assert "Execution: awaiting advance" in receipt
    assert "blocked=" + tool_expected in query
    assert work == original


def test_blocked_work_counts_each_budget_reason_once_and_preserves_other_categories():
    rows = [
        row("minerals", remaining=2), row("vespene", remaining=3),
        row("minerals_and_vespene", remaining=4), row("resources", remaining=5),
        row("supply", remaining=6), row("producer_busy", remaining=7),
        row("energy", remaining=8),
    ]
    text = "\n".join(observation_text.brief_priority_lines(rows))
    assert ("Blocked items: 2 awaiting mineral budget; 3 awaiting gas budget; "
            "4 awaiting mineral and gas budget; 5 awaiting resource budget; "
            "6 awaiting supply; 7 awaiting production capacity; 8 awaiting energy") in text
    assert "35 items remaining" in text


def test_budget_text_does_not_claim_account_bank_is_insufficient():
    for reason in ("minerals", "vespene", "minerals_and_vespene"):
        text = observation_text.blocker_text(reason)
        assert "budget" in text and "earlier requests" in text
        assert "bank" not in text and "insufficient" not in text


def test_other_blockers_and_unknown_stay_compatible():
    assert observation_text.blocker_text("prerequisite:barracks") == "requires ready barracks"
    assert observation_text.blocker_text("builder_unavailable:drone") == "no ready drone available to construct"
    assert observation_text.blocker_text("addon_host_busy") == "eligible add-on parents busy"
    assert observation_text.blocker_text(None) == "unknown"
