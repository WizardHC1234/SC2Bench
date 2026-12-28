"""Repeated orders keep their execution positions in briefings and receipts."""
from copy import deepcopy

from sc2bench_env.adapters.llm.adapter import LLMAdapter
from sc2bench_env.interface.observation_text import brief_priority_lines, production_queue_line
from sc2bench_env.interface.observations import (
    Observation, agent_observation_view, render_brief_observation_text, render_observation_text,
)
from sc2bench_env.interface.tools import ToolCall, ToolResult
from sc2bench_env.runtime.observation_builder import compact_production_priority
from sc2bench_env.runtime.query_tools import query_production_state


def train(target, count):
    return dict(action="train", target=target, state="waiting_to_start", remaining=count,
                in_production=0, waiting_to_produce=count, cancellable_count=count,
                order_progress=f"0/{count}", waiting_for="minerals")


def test_repeated_pairs_keep_nexus_position_and_detailed_query():
    obs = Observation()
    obs.game.race = "protoss"
    pair = [train("immortal", 1), train("stalker", 2)]
    first = dict(action="build", target="warpgate", state="waiting_to_start", remaining=1)
    nexus = dict(first, target="nexus", waiting_for="minerals", shortfall={"minerals": [0, 400]})
    obs.production_priority = [first] + pair * 14 + [nexus] + pair * 17
    original = deepcopy(obs.production_priority)

    view = agent_observation_view(obs)
    text = render_brief_observation_text(view.to_dict())
    assert text.index("1. build warpgate") < text.index("Positions 2-29: 14 repeats")
    assert "  2. train immortal x1 | Unstarted: 1 | Blocked: mineral budget" in text
    assert "  3. train stalker x2 | Unstarted: 2 | Blocked: mineral budget" in text
    assert "30. build nexus x1 | Unstarted: 1 | Waiting for minerals (400 required)" in text
    assert text.index("30. build nexus") < text.index("Positions 31-64: 17 repeats")
    assert text.count("train stalker") == 2
    assert view.production_priority == obs.production_priority == original

    result = query_production_state(obs.to_dict(), race="protoss", actions=["train"], targets=["stalker"])
    assert result["queue_positions"] == list(range(3, 30, 2)) + list(range(32, 65, 2))
    detail = LLMAdapter(race="protoss").render_tool_result(ToolCall("query_production_state", {}), result)
    assert detail.count("train stalker x2") == 31
    assert "64. train stalker x2" in detail and "Progress: 0/2" in detail


def test_preserve_single_requests_and_hidden_progress_across_both_briefing_passes():
    single = train("marine", 1)
    double = train("marine", 2)
    # A single x2 and two x1 requests must stay distinct even with identical blockers.
    obs = Observation()
    obs.production_priority = [double, single, single] * 4 + [dict(single, order_progress="1/2")] + [single] * 3
    view = agent_observation_view(obs)
    assert view.production_priority == obs.production_priority
    text = render_brief_observation_text(view.to_dict())
    assert "Positions 1-12: 4 repeats" in text
    assert "  1. train marine x2" in text
    assert "  2. train marine x1" in text and "  3. train marine x1" in text
    assert "\n13. train marine x1" in text and "14-16 (3 repeats, counts per request). train marine x1" in text


def test_receipt_keeps_latest_delta_paid_counts_and_edited_queue_blockers():
    paid = dict(train("marine", 2), submission="committed", state="in_production",
                in_production=1, waiting_to_produce=1, cancellable_count=1, shortfall={"minerals": [0, 50]})
    staged = dict(train("marine", 2), submission="staged", waiting_for=None)
    result = ToolResult("staged", {
        "action": "train", "request": {"target": "marine"}, "effect": {"added": 2},
        "production_tasks": [paid] * 8 + [staged] * 4, "queue_edited": True,
        "stockpile": {"minerals": 75}, "production_in_progress": {"training": {"marine": 8}},
    })
    text = LLMAdapter().render_tool_result(ToolCall("train", {}), result)
    assert "1-8 (8 repeats, counts per request). train marine x2" in text
    assert "In production: 1 | Unstarted: 1" in text
    assert "Cancellable:" not in text
    assert "higher-priority requests at decision start, queue since edited" in text
    assert "Training: marine" not in text
    assert "9-11 (3 repeats, counts per request). train marine x2 | Staged" in text
    assert "12. train marine x2 | Staged (+2)" in text
    assert text.count("Staged (+2)") == 1


def test_receipt_keeps_exceptions_and_query_keeps_exact_cancel_counts():
    for submission in ("committed", "staged"):
        item = dict(train("marine", 3), submission=submission, waiting_for=None)
        assert "Cancellable:" not in production_queue_line(1, item)
        assert "Cancellable: 3" in production_queue_line(1, item, detail=True)
        for n, expected in [(0, "Not cancellable"), (1, "Cancellable: 1"), (None, "Cancellable: unknown")]:
            assert expected in production_queue_line(1, dict(item, cancellable_count=n))


def test_short_or_nonrepeating_queues_keep_original_lines():
    for rows in ([train("marine", 1), train("scv", 1)] * 5,
                 [train("marine", n) for n in range(1, 20)]):
        assert brief_priority_lines(rows)[1:] == [
            production_queue_line(i, row) for i, row in enumerate(rows, 1)
        ]


def test_short_brief_preserves_individual_counts_and_matches_receipt_positions():
    obs = Observation()
    worker = dict(train("scv", 4), waiting_for="prerequisite:command_center")
    base = dict(action="build", target="command_center", state="waiting_to_start", remaining=1)
    obs.production_priority = [train("marauder", 1), worker, dict(worker), base,
                               train("marine", 2), train("marine", 4)]
    original = deepcopy(obs.production_priority)
    view = agent_observation_view(obs)
    text = render_brief_observation_text(view.to_dict())
    assert view.production_priority == obs.production_priority == original
    assert text == render_brief_observation_text(obs.to_dict())
    assert "2-3 (2 repeats, counts per request). train scv x4 | Unstarted: 4" in text
    assert "4. build command_center x1" in text
    assert "5. train marine x2" in text and "6. train marine x4" in text

    data = {"action": "cancel", "production_tasks": original}
    receipt = LLMAdapter().render_tool_result(ToolCall("cancel", {}), ToolResult("no_op", data))
    assert "2. train scv x4" in receipt and "3. train scv x4" in receipt
    assert "4. build command_center x1" in receipt and "6. train marine x4" in receipt
    detail = render_observation_text(view.to_dict())
    assert "2-3. train scv x8" in detail and "4. build command_center x1" in detail
    grouped = compact_production_priority(original)
    assert compact_production_priority(grouped) == grouped
