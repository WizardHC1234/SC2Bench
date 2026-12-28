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
    ("minerals", "mineral budget"),
    ("vespene", "gas budget"),
    ("minerals_and_vespene", "mineral and gas budget"),
    ("resources", "resource budget unavailable"),
    ("producer_busy", "no free barracks slot"),
    ("production_slot", "no free barracks slot"),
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
    assert expected in receipt
    for text in (brief, detail, receipt, query):
        assert "waiting for waiting for" not in text
    assert "Status: staged | train marine x2\nUnfinished: 3 -> 5" in receipt
    assert "Execution: awaiting advance" in receipt
    assert "Blocked: " + expected in query
    assert work == original


def test_brief_keeps_request_order_and_drops_repeated_totals():
    rows = [
        row("minerals", remaining=2), row("vespene", remaining=3),
        row("minerals_and_vespene", remaining=4), row("resources", remaining=5),
        row("supply", remaining=6), row("producer_busy", remaining=7),
        row("energy", remaining=8),
    ]
    text = "\n".join(observation_text.brief_priority_lines(rows))
    assert "Blocked items:" not in text and "items remaining" not in text
    assert len(text.splitlines()) == 1 + len(rows)
    for i, request in enumerate(rows, 1):
        line = text.splitlines()[i]
        assert line.startswith(f"{i}. train marine x{request['remaining']} | Unstarted: {request['remaining']}")
        assert observation_text.blocker_text(request["waiting_for"], target=request["target"]) in line


@pytest.mark.parametrize("target,reason,expected", [
    ("stalker", "producer_busy", "no free gateway/warpgate slot"),
    ("zealot", "warpgate_cooldown", "warpgate on cooldown"),
    ("immortal", "producer_busy", "no free robotics_facility slot"),
    ("probe", "producer_busy", "no free nexus slot"),
    ("scv", "producer_busy", "no free town_halls slot"),
    ("roach", "no_larva", "no available larva"),
    ("drone", "producer_busy", "no available larva"),
    ("queen", "producer_busy", "no free queen_training slot"),
    ("burrow", "producer_busy", "no free hatchery/lair/hive slot"),
    ("warp_gate", "producer_busy", "no free cybernetics_core slot"),
    ("unknown", "producer_busy", "producer busy for this request"),
])
def test_blocker_names_only_eligible_producers(target, reason, expected):
    assert observation_text.blocker_text(reason, target=target) == expected


def test_immortal_wait_keeps_other_training_slots_visible():
    from sc2bench_env.interface.observations import render_brief_observation_text
    from sc2bench_env.runtime.query_tools import query_production_state
    obs = {
        "game": {"race": "protoss"},
        "production_priority": [
            dict(row("producer_busy", remaining=2), target="immortal", in_production=1,
                 state="in_production", waiting_to_produce=1, cancellable_count=1),
        ],
        "production": [
            dict(facility="nexus", free_slots=2, capacity=2),
            dict(facility="gateway", free_slots=2, capacity=2),
            dict(facility="robotics_facility", free_slots=0, capacity=1),
        ],
    }
    brief = render_brief_observation_text(obs)
    result = query_production_state(obs, race="protoss", targets=["stalker", "immortal"])
    query = tool_results.render_tool_result("query_production_state", result)
    for text in (brief, query):
        assert "train immortal x2 | In production: 1 | Unstarted: 1" in text
        assert "Blocked: no free robotics_facility slot" in text
    assert "nexus 2/2, gateway 2/2, robotics_facility 0/1" in brief
    assert "stalker via gateway: free slots 2/2" in query


def test_stockpile_and_priority_budget_are_distinguished_in_the_same_queue():
    from sc2bench_env.interface.observations import render_brief_observation_text
    requests = [
        dict(row("vespene", remaining=2), target="immortal", in_production=1,
             state="in_production", waiting_to_produce=1, cancellable_count=1, shortfall={"gas": [42, 100]}),
        dict(row("vespene", remaining=2), target="stalker", shortfall={"gas": [0, 50]}),
        dict(action="build", target="robotics_bay", remaining=1, state="waiting_to_start",
             waiting_for="vespene", shortfall={"gas": [0, 150]}, cancellable_count=1),
    ]
    obs = {"game": {"race": "protoss"}, "economy": {"minerals": 1195, "vespene": 42},
           "production_priority": requests}
    text = render_brief_observation_text(obs)
    assert "Minerals | 1195 |" in text and "Gas | 42 |" in text and "0/50" not in text
    assert "1. train immortal x2 | In production: 1 | Unstarted: 1 | Waiting for gas (100 required per unit)" in text
    assert "2. train stalker x2 | Unstarted: 2 | Waiting for gas (50 required per unit)" in text
    assert "3. build robotics_bay x1 | Unstarted: 1 | Waiting for gas (150 required)" in text
    obs["economy"]["vespene"] = 60
    requests[0]["shortfall"]["gas"][0] = 60
    text = render_brief_observation_text(obs)
    assert "2. train stalker x2 | Unstarted: 2 | Waiting for gas due to higher-priority requests" in text
    assert text.count("higher-priority requests") == 1


def test_batch_cost_and_exceptional_cancellation_limits_stay_explicit():
    request = dict(row("minerals"), target="zergling", production_batch_size=2,
                   shortfall={"minerals": [20, 50]}, cancellable_count=1)
    line = observation_text.brief_priority_lines([request], economy={"minerals": 20})[-1]
    assert "Unstarted: 3 | Cancellable: 1" in line
    assert "minerals (50 required per batch)" in line
    assert "In production: 0" not in line


def test_budget_text_does_not_claim_account_bank_is_insufficient():
    for reason in ("minerals", "vespene", "minerals_and_vespene"):
        text = observation_text.blocker_text(reason)
        assert "budget" in text and "earlier requests" not in text
        assert "bank" not in text and "insufficient" not in text


def test_other_blockers_and_unknown_stay_compatible():
    assert observation_text.blocker_text("prerequisite:barracks") == "requires ready barracks"
    assert observation_text.blocker_text("builder_unavailable:drone") == "no ready drone available to construct"
    assert observation_text.blocker_text("addon_host_busy") == "eligible add-on parents busy"
    assert observation_text.blocker_text(None) == "unknown"


def test_noop_cancel_reports_queue_edit_only_after_actual_removal():
    from sc2bench_env.interface.tools import tool_specs
    from sc2bench_env.runtime.tool_turn import ToolTurn

    pending = dict(row("vespene"), target="stalker", shortfall={"gas": [0, 50]})

    def preview(actions):
        removed = int(actions[-1].target == "immortal")
        return {"after_priority": [pending], "receipt": {
            "result": "accepted", "reason": f"cleared_waiting={removed}",
            "details": {"removed_unstarted": removed},
        }}

    turn = ToolTurn(race="protoss", specs=tool_specs("protoss"), game_time_seconds=60,
                    decision_index=1, observation={"economy": {"vespene": 80}}, preview_actions=preview)
    ability = ToolCall("cancel", {"target_action": "research", "target": "chrono_boost"})
    first = turn.call(ability)
    assert first.status == "no_op" and not first.data.get("queue_edited")
    changed = turn.call(ToolCall("cancel", {"target_action": "train", "target": "immortal"}))
    assert changed.status == "staged" and changed.data["queue_edited"]
    later = turn.call(ability)
    assert later.status == "no_op" and later.data["queue_edited"]


def test_cancelling_an_earlier_order_does_not_claim_priority_is_unchanged():
    pending = dict(row("vespene"), target="stalker", shortfall={"gas": [0, 50]})
    result = ToolResult(status="staged", data={
        "action": "cancel", "request": {"target_action": "train", "target": "immortal"},
        "production_tasks": [pending], "queue_edited": True, "stockpile": {"vespene": 80},
    })
    text = adapter.LLMAdapter(race="protoss").render_tool_result(ToolCall("cancel", {}), result)
    assert "higher-priority requests at decision start" in text
    assert "due to higher-priority requests" not in text
    assert "returns no resources" in text
