"""Opt-in compaction preserves native ReAct semantics and the full archive."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from agents.react_agent import ReActAgent
from agents.react_agent.prompts import gameplay_tool_schemas
from agents.react_agent.compacting_agent import CompactingReActAgent
from sc2bench_env import Environment
from sc2bench_env.interface.agent import AgentInput
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.observations import agent_observation_view
from sc2bench_env.interface.tools import tool_specs


def _reply(*calls, note=""):
    return {"content": note, "model": "mock", "tool_calls": [
        {"id": f"item_{i}", "name": name, "arguments": args}
        for i, (name, args) in enumerate(calls)
    ], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


def _advance(note="Wait for current work."):
    return _reply(("advance", {"seconds": 1}), note=note)


def _model(*steps):
    replies = iter(steps)
    seen = []

    def call(messages, tools=None):
        seen.append({"messages": deepcopy(messages), "tools": deepcopy(tools)})
        step = next(replies)
        response = step(messages, tools) if callable(step) else deepcopy(step)
        for i, tool in enumerate(response.get("tool_calls") or []):
            tool["id"] = f"reply_{len(seen)}_{i}"
        return response

    return call, seen


class SummaryModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.seen = []

    def __call__(self, messages, tools=None, **kwargs):
        self.seen.append({"messages": deepcopy(messages), "tools": deepcopy(tools),
                          "options": deepcopy(kwargs)})
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return deepcopy(response)


def _summary(text="A concise account of earlier decisions.", **extra):
    return {"content": text, "model": "mock-summary", "tool_calls": [],
            "usage": {"prompt_tokens": 80, "completion_tokens": 12}, **extra}


def _tokens(messages, tools):
    # A deterministic offline counter; tests do not need a tokenizer or API.
    return len(json.dumps({"messages": messages, "tools": tools}, sort_keys=True))


def _json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _digest(value):
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(serialized.encode("utf-8")).hexdigest()


def _play(agent, decisions, race="terran", record_dir=None):
    env = Environment("fake", record_dir=record_dir)
    result = SimpleNamespace(calls=[], contexts=[], directory=None)
    try:
        observation = env.reset(EpisodeConfig(race=race, game_time_limit_seconds=decisions))
        feedback = None
        for _ in range(decisions):
            tool_turn = env.begin_tool_turn()

            def invoke(call):
                result.calls.append(deepcopy(call))
                return tool_turn.call(call)

            request = AgentInput(agent_observation_view(observation), feedback,
                                 tuple(env.tool_specs()), invoke)
            turn = agent(request)
            result.contexts.append(deepcopy(turn.agent_context))
            observation, feedback, terminated, info = env.step(
                tool_turn.finish(), agent_context=turn.agent_context)
            if terminated:
                break
        result.directory = env.record_path
        result.info = info
    finally:
        env.close()
    return result


def _observations(messages):
    return [message for message in messages if message.get("role") == "user"
            and "[Current Observation]" in (message.get("content") or "")]


def _assert_valid_tool_pairs(messages):
    pending = []
    for message in messages:
        if message.get("role") == "tool":
            assert pending, "A tool result must have a retained assistant call."
            assert message["tool_call_id"] == pending.pop(0)
        else:
            assert not pending, "Compaction must not cut through a tool exchange."
            pending = [call["id"] for call in message.get("tool_calls") or []]
    assert not pending


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_disabled_compaction_sends_original_native_context(tmp_path, race):
    steps = [_reply(("query_map_overview", {})), _advance("First wait."),
             _advance("Second wait.")]
    baseline_model, baseline_seen = _model(*deepcopy(steps))
    trial_model, trial_seen = _model(*deepcopy(steps))
    summaries = SummaryModel()
    baseline = ReActAgent(baseline_model, verbose=False, skill_name="none")
    trial = CompactingReActAgent(trial_model, trigger_tokens=0,
                                token_counter=_tokens, summarize_llm=summaries,
                                audit_dir=tmp_path / "audit",
                                verbose=False, skill_name="none")
    baseline_result = _play(baseline, 2, race)
    trial_result = _play(trial, 2, race)
    assert trial_seen == baseline_seen
    assert trial.messages == baseline.messages
    assert trial_result.calls == baseline_result.calls
    assert summaries.seen == []
    assert all(request["tools"] == gameplay_tool_schemas(tool_specs(race)) for request in trial_seen)


@pytest.mark.parametrize("compact", [False, True])
def test_deferred_advance_and_receipt_remain_in_full_decision_history(tmp_path, compact):
    mixed = _reply(("train", {"target": "scv", "count": 1}),
                   ("train", {"target": "scv", "count": 0}),
                   ("advance", {"seconds": 30}))
    model, seen = _model(mixed, _advance(), mixed, _advance(), _advance(), _advance())
    if compact:
        agent = CompactingReActAgent(
            model, trigger_tokens=1, keep_recent_decisions=1, token_counter=_tokens,
            summarize_llm=SummaryModel(_summary(), _summary()), audit_dir=None, verbose=False, skill_name="none",
        )
    else:
        agent = ReActAgent(model, verbose=False, skill_name="none")
    result = _play(agent, 4, record_dir=tmp_path)
    assert [c.name for c in result.calls] == ["train", "train", "advance"] * 2 + ["advance"] * 2
    from agents.react_agent.prompts import ADVANCE_REMINDER
    assert [ADVANCE_REMINDER in seen[i]["messages"][-1]["content"] for i in (0, 2, 4, 5)] == [False, True, True, False]
    for i, request in enumerate(seen):
        view = request["messages"]
        _assert_valid_tool_pairs(view)
        expected = [0, 1, 1, 2, 1 if compact else 2, 0 if compact else 2][i]
        assert json.dumps(view).count("not_submitted") == expected
        assert sum(len(m.get("tool_calls") or []) == 3 for m in view) == expected
        if i and not (compact and i >= 4):
            previous = seen[i - 1]["messages"]
            assert view[:len(previous)] == previous
    latest = seen[4]["messages"]
    assert "Status: staged" in json.dumps(latest)
    assert "Status: rejected" in json.dumps(latest)
    assert "Status: decision_ready" in json.dumps(latest)
    if compact:
        assert "[Earlier game history]" in json.dumps(latest)
    raw = json.loads((result.directory / "session.json").read_text(encoding="utf-8"))["messages"]
    _assert_valid_tool_pairs(raw)
    assert json.dumps(raw).count("not_submitted") == 2
    assert sum(len(m.get("tool_calls") or []) == 3 for m in raw) == 2


@pytest.mark.parametrize("delta,expected", [(-1, True), (0, True), (1, False)])
def test_threshold_includes_current_observation_and_tools_and_fires_at_equality(
    tmp_path, delta, expected,
):
    steps = [_advance("FIRST_DECISION " + "old detail " * 300), _advance("SECOND_DECISION")]
    baseline_model, baseline_seen = _model(*deepcopy(steps))
    baseline = ReActAgent(baseline_model, verbose=False, skill_name="none")
    _play(baseline, 2)
    boundary = _tokens(**baseline_seen[1])
    model, seen = _model(*deepcopy(steps))
    summaries = SummaryModel(_summary())
    agent = CompactingReActAgent(
        model, trigger_tokens=boundary + delta, keep_recent_decisions=0,
        token_counter=_tokens, summarize_llm=summaries, audit_dir=tmp_path / "audit",
        verbose=False, skill_name="none",
    )
    _play(agent, 2)
    assert bool(summaries.seen) is expected
    assert seen[0] == baseline_seen[0]
    assert seen[1]["tools"] == baseline_seen[1]["tools"]
    assert seen[1]["messages"][-1] == baseline_seen[1]["messages"][-1]
    if expected:
        assert _tokens(**seen[1]) < boundary
        source = summaries.seen[0]
        assert source["tools"] == []
        assert source["messages"][0] == baseline_seen[0]["messages"][0]
        assert source["messages"][-1]["content"].rstrip().endswith("Return only the summary.")
        assert "Aim for 1000–1400 tokens when needed" in source["messages"][-1]["content"]
        assert "without tools" not in source["messages"][-1]["content"]
        assert _observations(source["messages"]) == _observations(baseline_seen[0]["messages"])
        assert "FIRST_DECISION" not in json.dumps(seen[1]["messages"])
    else:
        assert seen == baseline_seen
    assert agent.messages == baseline.messages


@pytest.mark.parametrize("keep_recent", [0, 4, 10])
def test_retains_requested_whole_decisions_and_current_observation_and_full_saved_archive(
    tmp_path, keep_recent,
):
    decisions = keep_recent + 2
    steps = [_advance(f"RAW_DECISION_{index:02d} " + "details " * 100)
             for index in range(1, decisions + 1)]
    model, seen = _model(*steps)
    summaries = SummaryModel(_summary("SUMMARY_FIRST_DECISION"))
    agent = CompactingReActAgent(
        model, trigger_tokens=1, keep_recent_decisions=keep_recent, token_counter=_tokens,
        summarize_llm=summaries, audit_dir=tmp_path / "audit", verbose=False,
        skill_name="none",
    )
    result = _play(agent, decisions, record_dir=tmp_path / "records")
    assert result.info["end_reason"] == "time_limit"
    assert len(summaries.seen) == 1
    assert len(_observations(summaries.seen[0]["messages"])) == 1
    assert _observations(seen[-1]["messages"]) == _observations(agent.messages)[-(keep_recent + 1):]
    assert seen[-1]["messages"][0] == agent.messages[0]
    final_prompt = json.dumps(seen[-1]["messages"])
    assert "SUMMARY_FIRST_DECISION" in final_prompt
    assert "RAW_DECISION_01 " not in final_prompt
    for index in range(2, decisions):
        assert f"RAW_DECISION_{index:02d} " in final_prompt
    for request in seen:
        _assert_valid_tool_pairs(request["messages"])
    _assert_valid_tool_pairs(agent.messages)
    saved = json.loads((result.directory / "session.json").read_text(encoding="utf-8"))
    assert saved["messages"] == agent.messages
    assert len(_observations(saved["messages"])) == decisions
    assert "SUMMARY_FIRST_DECISION" not in json.dumps(saved["messages"])
    assert result.contexts[-1]["messages"] == agent.messages


def test_crossing_threshold_after_actions_does_not_compact_until_next_decision(tmp_path):
    def counter(messages, tools):
        return 1000 if messages[-1]["role"] == "tool" or len(_observations(messages)) >= 3 else 10

    model, seen = _model(
        _advance("RAW_FIRST"),
        _reply(("train", {"target": "scv", "count": 1}), note="RAW_SECOND_ACTION"),
        _advance("RAW_SECOND_ADVANCE"), _advance("RAW_THIRD"),
    )
    summaries = SummaryModel(_summary("SUMMARY_PREVIOUS_DECISIONS"))
    agent = CompactingReActAgent(
        model, trigger_tokens=100, keep_recent_decisions=0, token_counter=counter,
        summarize_llm=summaries, audit_dir=tmp_path / "audit", verbose=False,
        skill_name="none",
    )
    result = _play(agent, 3)
    assert [call.name for call in result.calls] == ["advance", "train", "advance", "advance"]
    assert len(summaries.seen) == 1
    assert "SUMMARY_PREVIOUS_DECISIONS" not in json.dumps(seen[2]["messages"])
    assert seen[2]["messages"][-1]["role"] == "tool"
    assert "Status: staged" in seen[2]["messages"][-1]["content"]
    assert "SUMMARY_PREVIOUS_DECISIONS" in json.dumps(seen[3]["messages"])
    source = json.dumps(summaries.seen[0]["messages"])
    assert "RAW_SECOND_ACTION" in source and "RAW_SECOND_ADVANCE" in source
    for request in seen:
        _assert_valid_tool_pairs(request["messages"])


def test_repeated_compaction_rolls_previous_summary_and_only_newly_retired_raw_decisions(tmp_path):
    model, seen = _model(*[_advance(f"RAW_{i}_UNIQUE") for i in range(1, 6)])
    summaries = SummaryModel(*[_summary(f"ROLLED_SUMMARY_{i}") for i in range(1, 4)])
    agent = CompactingReActAgent(
        model, trigger_tokens=1, keep_recent_decisions=1, token_counter=_tokens,
        summarize_llm=summaries, audit_dir=tmp_path / "audit", verbose=False,
        skill_name="none",
    )
    _play(agent, 5)
    assert len(summaries.seen) == 3
    for index, request in enumerate(summaries.seen, 1):
        source = json.dumps(request["messages"])
        assert f"RAW_{index}_UNIQUE" in source
        assert len(_observations(request["messages"])) == 1
        for old in range(1, index):
            assert f"RAW_{old}_UNIQUE" not in source
        if index > 1:
            assert f"ROLLED_SUMMARY_{index - 1}" in source
        assert f"RAW_{index + 1}_UNIQUE" not in source
        _assert_valid_tool_pairs(request["messages"])
    assert "ROLLED_SUMMARY_3" in json.dumps(seen[-1]["messages"])
    assert "RAW_1_UNIQUE" in json.dumps(agent.messages)


def test_summary_retires_complete_multi_call_decision_including_original_feedback(tmp_path):
    model, seen = _model(
        _reply(("query_unit_data", {"race": "terran", "names": ["scv"]}),
               ("train", {"target": "scv", "count": 1}),
               ("advance", {"seconds": 30}), note="FULL_NATIVE_DECISION"),
        _advance("Submit after reviewing the worker request."),
        _advance("CURRENT_NATIVE_DECISION"),
    )
    summaries = SummaryModel(_summary("Earlier worker was queued."))
    agent = CompactingReActAgent(
        model, trigger_tokens=1, keep_recent_decisions=0, token_counter=_tokens,
        summarize_llm=summaries, audit_dir=tmp_path / "audit", verbose=False,
        skill_name="none",
    )
    result = _play(agent, 2)
    assert [call.name for call in result.calls] == ["query_unit_data", "train", "advance", "advance"]
    source = summaries.seen[0]["messages"]
    retired = [message for message in source if message.get("tool_calls")]
    assert [len(reply["tool_calls"]) for reply in retired] == [3, 1]
    feedback = [message for message in source if message.get("role") == "tool"]
    assert len(feedback) == 4
    assert "not_submitted" in feedback[2]["content"]
    assert "Status: decision_ready" in feedback[3]["content"]
    assert any("Status: staged" in message["content"] for message in feedback)
    _assert_valid_tool_pairs(source)
    _assert_valid_tool_pairs(seen[-1]["messages"])
    assert len(_observations(seen[-1]["messages"])) == 1
    assert seen[-1]["messages"][-1] == _observations(agent.messages)[-1]


@pytest.mark.parametrize("failure", [
    {"error": "TimeoutError", "retryable": False},
    _summary(""), _summary("   "),
    _summary("Do this instead.", tool_calls=[{"id": "forbidden", "name": "train",
             "arguments": {"target": "marine", "count": 200}}]),
    _summary("An incomplete summary", finish_reason="length"),
    _summary("oversized summary " * 10000),
    RuntimeError("offline summary failed"),
], ids=["provider_error", "empty", "whitespace", "tool_calls", "truncated",
        "not_smaller", "callback_exception"])
def test_unusable_summary_preserves_original_context_and_has_no_tool_side_effects(tmp_path, failure):
    steps = [_advance("RAW_OLD_DECISION"), _advance("RAW_CURRENT_DECISION")]
    baseline_model, baseline_seen = _model(*deepcopy(steps))
    baseline = ReActAgent(baseline_model, verbose=False, skill_name="none")
    expected = _play(baseline, 2)
    model, seen = _model(*deepcopy(steps))
    summaries = SummaryModel(failure)
    agent = CompactingReActAgent(
        model, trigger_tokens=1, keep_recent_decisions=0, token_counter=_tokens,
        summarize_llm=summaries, audit_dir=tmp_path / "audit", verbose=False,
        skill_name="none",
    )
    actual = _play(agent, 2)
    assert len(summaries.seen) == 1
    assert seen == baseline_seen
    assert agent.messages == baseline.messages
    assert actual.calls == expected.calls
    assert [call.name for call in actual.calls] == ["advance", "advance"]
    events = _json_lines(tmp_path / "audit" / "events.jsonl")
    rejected = [event for event in events if event.get("status") == "rejected"]
    assert len(rejected) == 1
    assert rejected[0]["after_tokens"] == rejected[0]["before_tokens"]
    assert rejected[0]["new_summary_version"] == rejected[0]["old_summary_version"] == 0
    assert rejected[0]["new_active_start"] == rejected[0]["old_active_start"]


def test_failed_refresh_preserves_previous_summary_and_unretired_raw_decisions(tmp_path):
    model, seen = _model(*[_advance(f"RAW_{i}_UNIQUE") for i in range(1, 5)])
    summaries = SummaryModel(_summary("PREVIOUS_VALID_SUMMARY"), _summary("", finish_reason="length"))
    agent = CompactingReActAgent(
        model, trigger_tokens=1, keep_recent_decisions=1, token_counter=_tokens,
        summarize_llm=summaries, audit_dir=tmp_path / "audit", verbose=False,
        skill_name="none",
    )
    _play(agent, 4)
    assert len(summaries.seen) == 2
    context = json.dumps(seen[-1]["messages"])
    assert "PREVIOUS_VALID_SUMMARY" in context
    assert "RAW_1_UNIQUE" not in context
    assert "RAW_2_UNIQUE" in context and "RAW_3_UNIQUE" in context
    assert _observations(seen[-1]["messages"]) == _observations(agent.messages)[-3:]
    _assert_valid_tool_pairs(seen[-1]["messages"])


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_truncation_recovery_uses_only_retired_history_and_resets_on_success(tmp_path, race):
    from agents.react_agent.compacting_agent import RECOVERY_SYSTEM, SUMMARY_PREFIX

    model, seen = _model(*[_advance(f"STEP_{i}_RAW") for i in range(6)])
    summaries = SummaryModel(_summary("Previous summary"),
                             _summary("Incomplete fragment", finish_reason="length"),
                             _summary("Recovered summary"), _summary("Normal refresh"))
    agent = CompactingReActAgent(
        model, trigger_tokens=1, keep_recent_decisions=1, token_counter=_tokens,
        summarize_llm=summaries, audit_dir=tmp_path, verbose=False, skill_name="none",
    )
    _play(agent, 6, race)
    events = [e for e in _json_lines(tmp_path / "events.jsonl") if e["event"] == "compaction"
              and e.get("summary_call_attempted")]
    assert [e["truncation_recovery"] for e in events] == [False, False, True, False]
    assert [e["new_summary_version"] for e in events] == [1, 1, 2, 3]
    assert events[1]["reason"] == "summary_truncated"
    assert all(not req["tools"] for req in summaries.seen)
    retry = summaries.seen[2]["messages"]
    assert retry[0] == {"role": "system", "content": RECOVERY_SYSTEM}
    assert retry[1]["content"] == SUMMARY_PREFIX + "Previous summary"
    assert _observations(retry) == _observations(agent.messages)[1:3]
    assert _observations(seen[4]["messages"]) == _observations(agent.messages)[3:5]
    assert seen[4]["messages"][1]["content"] == SUMMARY_PREFIX + "Recovered summary"
    assert summaries.seen[3]["messages"][0] == agent.messages[0]
    assert all(req["messages"][0] == agent.messages[0] for req in seen)
    assert "Incomplete fragment" not in json.dumps([seen, summaries.seen, agent.messages])
    assert len(_observations(agent.messages)) == 6
    _assert_valid_tool_pairs(retry)
    _assert_valid_tool_pairs(agent.messages)


def test_equal_size_summary_is_rejected_without_changing_gameplay_request(tmp_path):
    model, seen = _model(_advance("RAW_OLD"), _advance("RAW_CURRENT"))
    summaries = SummaryModel(_summary("Small but equally expensive under this counter."))
    agent = CompactingReActAgent(
        model, trigger_tokens=100, keep_recent_decisions=0,
        token_counter=lambda messages, tools: 100, summarize_llm=summaries,
        audit_dir=tmp_path / "audit", verbose=False, skill_name="none",
    )
    _play(agent, 2)
    assert len(summaries.seen) == 1
    assert len(_observations(seen[-1]["messages"])) == 2
    assert seen[-1]["messages"] == agent.messages[:-2]
    completed = [event for event in _json_lines(tmp_path / "audit" / "events.jsonl")
                 if event.get("status") == "completed"]
    assert completed == []


def test_every_effective_request_and_summary_is_auditable_and_retry_does_not_resummarize(tmp_path):
    model, seen = _model(_advance("RAW_OLD"),
                         {"error": "TimeoutError", "retryable": True},
                         _advance("RAW_CURRENT"))
    summaries = SummaryModel(_summary("SUMMARY_OLD"))
    agent = CompactingReActAgent(
        model, trigger_tokens=1, keep_recent_decisions=0, token_counter=_tokens,
        summarize_llm=summaries, audit_dir=tmp_path / "audit",
        episode_instance="test-episode-instance", max_api_attempts=2,
        api_retry_delay_seconds=0, verbose=False, skill_name="none",
    )
    result = _play(agent, 2)
    assert result.info["end_reason"] == "time_limit"
    assert [call.name for call in result.calls] == ["advance", "advance"]
    assert len(summaries.seen) == 1
    assert seen[1] == seen[2]
    requests = _json_lines(tmp_path / "audit" / "requests.jsonl")
    assert len(requests) == len(seen) == 3
    assert [row["request_index"] for row in requests] == [1, 2, 3]
    assert [row["decision_index"] for row in requests] == [1, 2, 2]
    assert [row["summary_version"] for row in requests] == [0, 1, 1]
    for row, request in zip(requests, seen):
        assert row["episode_instance"] == "test-episode-instance"
        assert row["context_sha256"] == _digest(request["messages"])
        assert row["tools_sha256"] == _digest(request["tools"])
        assert row["input_tokens_counted"] == _tokens(**request)
    events = _json_lines(tmp_path / "audit" / "events.jsonl")
    completed = [event for event in events if event.get("status") == "completed"]
    assert len(completed) == 1
    event = completed[0]
    assert event["summary_request_sha256"] == _digest(summaries.seen[0]["messages"])
    assert event["tools_sha256"] == _digest([])
    assert event["summary_request_tokens"] == _tokens(summaries.seen[0]["messages"], [])
    assert event["summary_text"] == "SUMMARY_OLD"
    assert event["new_summary_version"] == 1 and event["old_summary_version"] == 0
    assert event["after_tokens"] < event["before_tokens"]
    assert event["summary_call_attempted"] is True
    assert event["summary_attempt_index"] == 1
    assert event["response"]["usage"] == {"prompt_tokens": 80, "completion_tokens": 12}
