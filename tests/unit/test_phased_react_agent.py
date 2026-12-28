"""The opt-in phased loop retains native tools and feedback-driven decisions."""
from contextlib import contextmanager
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agents.llm_agent.cli import run_episode
from agents.llm_agent.tools import tool_schemas
from agents.react_agent import ReActAgent
from agents.react_agent.phased_agent import PhasedReActAgent, consolidated_receipts
from sc2bench_env import Environment
from sc2bench_env.adapters.llm import LLMAdapter
from sc2bench_env.interface.agent import AgentInput, AgentStopped
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.tools import ToolCall, ToolResult, tool_specs


def _reply(*calls, note=""):
    return {"content": note, "model": "mock", "tool_calls": [
        {"id": f"item_{i}", "name": name, "arguments": args}
        for i, (name, args) in enumerate(calls)
    ], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


def _script(*steps):
    replies = iter(steps)
    seen = []

    def model(messages, tools=None):
        seen.append({"messages": deepcopy(messages), "tools": deepcopy(tools)})
        step = next(replies)
        response = step(messages, tools) if callable(step) else deepcopy(step)
        for i, call in enumerate(response.get("tool_calls") or []):
            call["id"] = f"reply_{len(seen)}_{i}"
        return response

    return model, seen


@contextmanager
def _decision(race="terran", game_time_limit_seconds=600):
    env = Environment("fake", record_trajectory=False)
    try:
        observation = env.reset(EpisodeConfig(race=race, game_time_limit_seconds=game_time_limit_seconds))
        turn = env.begin_tool_turn()
        state = SimpleNamespace(env=env, turn=turn, observation=observation,
                                calls=[], results=[])

        def callback(call):
            state.calls.append(deepcopy(call))
            result = turn.call(call)
            state.results.append(deepcopy(result))
            return result

        state.request = AgentInput(observation, None, tuple(env.tool_specs()), callback)
        yield state
    finally:
        env.close()


def _tool_texts(messages):
    return [m["content"] for m in messages if m.get("role") == "tool"]


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_grouped_queries_actions_and_review_use_unchanged_native_tools(race, worker):
    with _decision(race) as state:
        original_specs = deepcopy(tuple(state.env.tool_specs()))

        def inspect_queries(messages, schemas):
            assert schemas == tool_schemas(original_specs)
            assert state.env.backend.snapshot().game_time_seconds == 0
            assert [c.name for c in state.calls] == ["query_unit_data", "query_map_overview"]
            texts = _tool_texts(messages)
            assert len(texts) == 2
            assert worker in texts[0] and "Map overview" in texts[1]
            return _reply(("train", {"target": worker, "count": 1}),
                          ("build", {"target": {"terran": "supply_depot", "protoss": "pylon", "zerg": "spawning_pool"}[race]}))

        def inspect_actions(messages, schemas):
            assert schemas == tool_schemas(original_specs)
            assert state.env.backend.snapshot().game_time_seconds == 0
            assert state.env.task_manager.active_demands() == []
            assert [r.status for r in state.results[-2:]] == ["staged", "staged"]
            texts = _tool_texts(messages)[-2:]
            assert len(texts) == 2 and all("Status: staged" in t for t in texts)
            assert sum(t.count("Production queue (execution order):") for t in texts) == 1
            assert f"1. train {worker} x1 | Staged" in texts[1] and "2. build" in texts[1]
            return _reply(("advance", {"seconds": 5}))

        model, seen = _script(
            _reply(("query_unit_data", {"race": race, "names": [worker]}),
                   ("query_map_overview", {})),
            inspect_queries, inspect_actions,
        )
        agent = PhasedReActAgent(model, verbose=False, skill_name="none")
        result = agent(state.request)
        assert [c.name for c in state.calls] == ["query_unit_data", "query_map_overview", "train", "build", "advance"]
        assert state.env.backend.snapshot().game_time_seconds == 0
        batch = state.turn.finish()
        state.env.step(batch, agent_context=result.agent_context)
        assert state.env.backend.snapshot().game_time_seconds == 5
        assert tuple(state.env.tool_specs()) == original_specs
        assert all(x["tools"] == tool_schemas(original_specs) for x in seen)
        assert result.agent_context["tools"] == tool_schemas(original_specs)


def test_query_and_action_phases_can_be_skipped_for_plain_waiting():
    model, seen = _script(_reply(("advance", {"seconds": 5})))
    with _decision() as state:
        agent = PhasedReActAgent(model, verbose=False, skill_name="none")
        agent(state.request)
        assert [c.name for c in state.calls] == ["advance"]
        assert len(seen) == 1
        assert state.turn.finish().to_dicts() == [{"name": "advance", "arguments": {"seconds": 5}}]


@pytest.mark.parametrize("agent_type", [ReActAgent, PhasedReActAgent])
@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_stalled_read_rounds_preserve_calls_and_allow_new_information(agent_type, race):
    army = ("query_army_state", {})
    production = ("query_production_state", {})
    model, seen = _script(
        _reply(army), _reply(army), _reply(army, production),
        _reply(army), _reply(production), _reply(note="Okay."),
        _reply(army), _reply(("advance", {"seconds": 5})),
    )
    with _decision(race) as state:
        agent_type(model, verbose=False, skill_name="none")(state.request)
        assert [s["messages"][-1]["role"] for s in seen[1:]] == [
            "tool", "tool", "tool", "tool", "user", "user", "tool",
        ]
        assert "repeated earlier queries" in seen[5]["messages"][-1]["content"]
        assert "No tool was called" in seen[6]["messages"][-1]["content"]
        assert len(_tool_texts(seen[-1]["messages"])) == 7
        assert [c.name for c in state.calls].count("advance") == 1
        assert state.turn.finish().to_dicts() == [{"name": "advance", "arguments": {"seconds": 5}}]


def test_queries_and_corrections_remain_available_after_action_feedback():
    with _decision() as state:
        def correct(messages, _schemas):
            assert "Unstarted: 0 -> 3" in _tool_texts(messages)[-1]
            return _reply(("query_production_state", {}))

        model, seen = _script(
            _reply(("train", {"target": "marine", "count": 3})),
            correct,
            _reply(("cancel", {"target_action": "train", "target": "marine", "count": 2})),
            _reply(("advance", {"seconds": 1})),
        )
        PhasedReActAgent(model, verbose=False, skill_name="none")(state.request)
        assert [c.name for c in state.calls] == ["train", "query_production_state", "cancel", "advance"]
        assert len(seen) == 4
        state.env.step(state.turn.finish())
        rows = state.env.task_manager.production_priority_summary()
        assert sum(r["remaining"] for r in rows if r["target"] == "marine") == 1


def test_native_rejection_keeps_earlier_successful_work_and_item_feedback():
    with _decision() as state:
        def review(messages, _schemas):
            texts = _tool_texts(messages)
            assert len(texts) == 2
            assert "Status: staged" in texts[0]
            assert "Status: rejected" in texts[1]
            assert "Missing: marine 1" in texts[1]
            assert [r.status for r in state.results] == ["staged", "rejected"]
            return _reply(("advance", {"seconds": 5}))

        model, _ = _script(
            _reply(("train", {"target": "scv", "count": 1}),
                   ("dispatch_group", {"source": "group_0", "units": {"marine": 1},
                                       "order": "attack", "target": "zone_1"})),
            review,
        )
        PhasedReActAgent(model, verbose=False, skill_name="none")(state.request)
        actions = state.turn.finish().to_dicts()
        assert [a["name"] for a in actions] == ["train", "advance"]
        assert actions[0]["arguments"] == {"target": "scv", "count": 1}


def test_identical_action_items_are_not_deduplicated():
    with _decision() as state:
        model, _ = _script(
            _reply(("train", {"target": "scv", "count": 2}),
                   ("train", {"target": "scv", "count": 2})),
            _reply(("advance", {"seconds": 5})),
        )
        PhasedReActAgent(model, verbose=False, skill_name="none")(state.request)
        assert [r.data["effect"]["unfinished_after"] for r in state.results[:2]] == [2, 4]
        assert [a["name"] for a in state.turn.finish().to_dicts()] == ["train", "train", "advance"]


def test_native_research_noop_is_visible_and_not_committed_twice():
    with _decision() as state:
        def review(messages, _schemas):
            texts = _tool_texts(messages)
            assert "Status: staged" in texts[0]
            assert "Status: no_op" in texts[1]
            assert "research_already_active" in texts[1]
            assert [r.status for r in state.results] == ["staged", "no_op"]
            return _reply(("advance", {"seconds": 1}))

        model, _ = _script(_reply(("research", {"target": "stimpack"}),
                                  ("research", {"target": "stimpack"})), review)
        PhasedReActAgent(model, verbose=False, skill_name="none")(state.request)
        assert [a["name"] for a in state.turn.finish().to_dicts()] == ["research", "advance"]


def test_rejected_advance_can_be_corrected_without_discarding_staged_work():
    with _decision() as state:
        def correct(messages, _schemas):
            assert "rejected" in _tool_texts(messages)[-1]
            assert state.env.backend.snapshot().game_time_seconds == 0
            return _reply(("advance", {"seconds": 1}))

        model, _ = _script(_reply(("train", {"target": "scv", "count": 1})),
                           _reply(("advance", {"seconds": 0})), correct)
        PhasedReActAgent(model, verbose=False, skill_name="none")(state.request)
        assert [r.status for r in state.results] == ["staged", "rejected", "decision_ready"]
        assert [a["name"] for a in state.turn.finish().to_dicts()] == ["train", "advance"]


@pytest.mark.parametrize("mixed", [
    [("train", {"target": "scv", "count": 1}), ("advance", {"seconds": 5})],
    [("query_map_overview", {}), ("train", {"target": "scv", "count": 1})],
    [("advance", {"seconds": 5}), ("query_map_overview", {})],
    [("train", {"target": "scv", "count": 1}), ("unknown_tool", {})],
    [("train", {"target": "scv", "count": 1}), ("chrono_boost", {})],
])
def test_mixed_or_unoffered_replies_have_no_partial_side_effects(mixed):
    with _decision() as state:
        model, _ = _script(_reply(*mixed), _reply(("advance", {"seconds": 1})))
        agent = PhasedReActAgent(model, verbose=False, skill_name="none")
        agent(state.request)
        assert [c.name for c in state.calls] == ["advance"]
        assert len([t for t in _tool_texts(agent.messages) if "not_submitted" in t]) == len(mixed)
        assert state.turn.finish().to_dicts() == [{"name": "advance", "arguments": {"seconds": 1}}]


def test_invalid_argument_container_is_rejected_before_valid_earlier_call():
    with _decision() as state:
        bad = _reply(("train", {"target": "scv", "count": 1}), ("build", "invalid"))
        model, _ = _script(bad, _reply(("advance", {"seconds": 1})))
        PhasedReActAgent(model, verbose=False, skill_name="none")(state.request)
        assert [c.name for c in state.calls] == ["advance"]


def test_unknown_callback_outcome_preserves_partial_feedback_and_is_not_replayed():
    with _decision() as state:
        def callback(call):
            result = state.request.call_tool(call)
            if call.name == "build":
                raise OSError("unknown delivery outcome")
            return result

        request = AgentInput(state.observation, None, tuple(state.env.tool_specs()), callback)
        model, seen = _script(_reply(
            ("train", {"target": "scv", "count": 1}),
            ("build", {"target": "supply_depot"}),
            ("train", {"target": "scv", "count": 2}),
        ))
        with pytest.raises(AgentStopped) as stopped:
            PhasedReActAgent(model, verbose=False, skill_name="none")(request)
        assert [c.name for c in state.calls] == ["train", "build"]
        assert len(seen) == 1
        texts = _tool_texts(stopped.value.agent_context["messages"])
        assert len(texts) == 3
        assert "Status: staged" in texts[0]
        assert "execution_unknown" in texts[1]
        assert "not_submitted" in texts[2]
        assert state.env.backend.snapshot().game_time_seconds == 0


def test_feedback_consolidation_keeps_distinct_snapshots_after_cancellation():
    with _decision() as state:
        calls = [ToolCall("train", {"target": "marine", "count": 5}),
                 ToolCall("cancel", {"target_action": "train", "target": "marine", "count": 2})]
        entries = [(c, state.request.call_tool(c)) for c in calls]
        originals = deepcopy(entries)
        texts = consolidated_receipts(LLMAdapter(), entries)
        assert entries == originals
        assert sum(t.count("Production queue (execution order):") for t in texts) == 2
        assert "marine x5" in texts[0] and "marine x3" in texts[1]
        assert "removed 2" in texts[1]


def test_feedback_consolidation_keeps_distinct_native_production():
    entries = [
        (ToolCall("train", {"target": "scv", "count": 1}), ToolResult("staged", {
            "action": "train", "request": {"target": "scv", "count": 1},
            "effect": {"added": 1}, "production_in_progress": {"construction": {}, "training": {"scv": 1}, "research": []},
        })),
        (ToolCall("build", {"target": "supply_depot"}), ToolResult("staged", {
            "action": "build", "request": {"target": "supply_depot"},
            "effect": {"added": 1}, "production_in_progress": {"construction": {"supply_depot": 1}, "training": {"scv": 1}, "research": []},
        })),
    ]
    texts = consolidated_receipts(LLMAdapter(), entries)
    assert all("Training: scv 1" in t for t in texts)
    assert "Construction:" not in texts[0]
    assert "Construction: supply_depot 1" in texts[1]


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_original_prompt_is_preserved_and_full_session_saves_native_schema(tmp_path, race):
    baseline = ReActAgent(lambda messages, tools=None: _reply(("advance", {"seconds": 1})),
                          verbose=False, skill_name="none")
    with _decision(race, game_time_limit_seconds=2) as state:
        baseline._append_turn_input(state.request)
        baseline_prompt = baseline.messages[0]["content"]
        baseline_obs = baseline.messages[-1]["content"]

    model, seen = _script(_reply(("advance", {"seconds": 1})),
                          _reply(("advance", {"seconds": 1})))
    agent = PhasedReActAgent(model, verbose=False, skill_name="none")
    env = Environment("fake", record_dir=tmp_path)
    try:
        info = run_episode(env, agent, EpisodeConfig(race=race, game_time_limit_seconds=2))
        directory = env.record_path
    finally:
        env.close()
    assert info["end_reason"] == "time_limit" and len(seen) == 2
    assert seen[0]["messages"][0]["content"].startswith(baseline_prompt + "\n\n")
    assert seen[0]["messages"][-1]["content"] == baseline_obs
    assert all(item["tools"] == tool_schemas(tool_specs(race)) for item in seen)
    assert sum(m["role"] == "system" for m in agent.messages) == 1
    assert sum(m["role"] == "user" and "[Current Observation]" in m.get("content", "")
               for m in seen[-1]["messages"]) == 2
    saved = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    assert saved["scope"] == "episode"
    assert saved["tools"] == tool_schemas(tool_specs(race))
    assert len(saved["tools"]) == {"terran": 26, "protoss": 23, "zerg": 25}[race]
