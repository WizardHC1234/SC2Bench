"""Independent planning sessions using real file/query tools and a fake game."""
from copy import deepcopy
import json

import pytest

from agents.react_agent import benchmark_runtime
from agents.react_agent.initialization import stage as initialization
from agents.react_agent.initialization.runtime import AgentRuntime
from sc2bench_env import Environment
from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match
from sc2bench_env.interface.agent import AgentInput, AgentStopped
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.observations import agent_observation_view
from sc2bench_env.interface.tools import ToolCall


POLICY = """# Mobile Pressure

## Overall Game Plan
Build a two-base economy and use a mobile army to pressure exposed expansions.

## Opening and Build Order
Establish supply and production before expanding.

## Economy, Production and Technology
Add production when income supports it; maintain worker and army production.

## Army Use and Engagements
Commit with reinforcements ready and withdraw from unfavorable engagements.

## Scouting and Adaptation
Scout expansions and army movement; defend earlier against visible pressure.
"""


def reply(*calls, **extra):
    return {"model": "mock", "content": "", "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            "tool_calls": [{"id": "item_" + str(i), "name": name, "arguments": args}
                           for i, (name, args) in enumerate(calls)], **extra}


def linux_snapshot():
    return require_snapshot_match(game_version="4.10.0.75689", base_build=75689,
                                  data_version="B89B5D6FA7CBF6452E721311BFBC6CB2")


def request_for(env, observation):
    turn = env.begin_tool_turn()
    return AgentInput(agent_observation_view(observation), None, tuple(env.tool_specs()), turn.call), turn


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_actual_opening_version_tools_and_session_are_isolated(tmp_path, race, worker):
    env = Environment("fake", record_dir=tmp_path / "game")
    seen = []
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryhard",
                                      enemy_style="air", seed=18731))
        # Deliberate extra attributes must never leak through the public whitelist.
        obs.hidden_config = {"opponent": "veryhard", "enemy_style": "air", "seed": 18731}
        request, turn = request_for(env, obs)

        def call(messages, tools=None):
            seen.append(deepcopy(messages))
            names = {t["function"]["name"] for t in tools}
            assert names == {"query_unit_data", "query_building_data", "query_research_data",
                             "query_prerequisite_path", "query_race_data", "read_file", "write_file",
                             "edit_file", "submit_strategy"}
            if len(seen) == 1:
                return reply(("query_unit_data", {"race": race, "names": [worker]}), content="stage-only note")
            assert messages[-1]["role"] == "tool" and "Status: ok" in messages[-1]["content"]
            return reply(("write_file", {"path": "policy.md", "content": POLICY}),
                         ("submit_strategy", {"path": "policy.md"}))

        directory = tmp_path / "initialization"
        with game_data(linux_snapshot()):
            result = initialization.run_initialization(request, call, directory,
                episode_instance="instance", retry_delay=0, verbose=False, map_name="KairosJunctionLE")
        public = json.loads((directory / "workspace/reference/public_match.json").read_text())
        assert public["game_version"] == "4.10.0.75689"
        assert public["map_name"] == "KairosJunctionLE"
        assert public["starting_state"]["workers"] == {worker: 12}
        assert public["starting_state"]["economy"]["worker_count"] == 12
        assert not {"opponent", "difficulty", "enemy_style", "seed", "hidden_config"} & public.keys()
        supplied = json.dumps(seen)
        assert "18731" not in supplied and '"opponent"' not in supplied and '"enemy_style"' not in supplied
        assert result["policy"] == POLICY
        session = json.loads((directory / "session.json").read_text())
        assert session["scope"] == "initialization" and session["episode_instance"] == "instance"
        assert len(session["messages"]) == 7
        events = [json.loads(line) for line in (directory / "tool_events.jsonl").read_text().splitlines()]
        assert [e["name"] for e in events] == ["query_unit_data", "write_file", "submit_strategy"]
        assert all(e["result"]["status"] == "ok" for e in events)
        assert env.backend.snapshot().game_time_seconds == 0
        turn.abort()
    finally:
        env.close()


def test_stage_rejects_gameplay_path_escape_reference_writes_and_code_policy(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    for call in (ToolCall("train", {"target": "scv", "count": 1}),
                 ToolCall("advance", {"seconds": 5}),
                 ToolCall("write_file", {"path": "../outside.md", "content": POLICY}),
                 ToolCall("write_file", {"path": "reference/platform.md", "content": POLICY})):
        assert stage.call_tool(call).status == "rejected"
    assert stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": "mode=clear"})).status == "ok"
    assert stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"})).status == "rejected"
    assert stage.submission.accepted is None


def test_all_api_attempt_usage_saved_and_failed_initialization_has_no_policy(tmp_path):
    env = Environment("fake", record_dir=tmp_path / "game")
    seen = []
    try:
        request, turn = request_for(env, env.reset(EpisodeConfig()))
        def call(messages, tools=None):
            seen.append(deepcopy(messages))
            return {"error": "TimeoutError", "retryable": True,
                    "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
        directory = tmp_path / "initialization"
        with pytest.raises(initialization.InitializationFailed, match="api_error"):
            initialization.run_initialization(request, call, directory,
                episode_instance="failed", api_attempts=5, retry_delay=0, verbose=False)
        assert len(seen) == 5 and all(m == seen[0] for m in seen)
        assert not (directory / "policy.md").exists()
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["api_calls"] == 5 and len(summary["attempt_usage"]) == 5
        assert summary["model_rounds"] == 0 and summary["status"] == "api_error"
        assert len((directory / "model_calls.jsonl").read_text().splitlines()) == 5
        assert env.backend.snapshot().game_time_seconds == 0
        turn.abort()
    finally:
        env.close()


def test_multi_tool_reply_cannot_exceed_total_tool_budget(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    runtime = AgentRuntime(lambda *_args, **_kwargs: reply(
        ("write_file", {"path": "policy.md", "content": POLICY}),
        ("submit_strategy", {"path": "policy.md"})), max_tool_calls=1, verbose=False)
    assert runtime.run(stage).status == "tool_call_limit"
    assert runtime.tool_calls == 0 and not (tmp_path / "policy.md").exists()


@pytest.mark.parametrize("enabled", [False, True])
def test_gameplay_stays_fresh_and_policy_survives_compaction(tmp_path, monkeypatch, enabled):
    from tests.unit.test_compacting_react_agent import _play, _tokens
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda _path: _tokens)
    gameplay_requests, initialization_requests = [], []
    def call(messages, tools=None):
        gameplay_requests.append(deepcopy(messages))
        return reply(("advance", {"seconds": 1}), content="ordinary game note " * 50)
    def initialize(messages, tools=None):
        initialization_requests.append(deepcopy(messages))
        return reply(("write_file", {"path": "policy.md", "content": POLICY}),
                     ("submit_strategy", {"path": "policy.md"}), content="initialization-only marker")
    call.initialize = initialize
    call.summarize = lambda *_args, **_kwargs: {"content": "Earlier production continues.", "tool_calls": []}
    options = {"record_dir": str(tmp_path), "tokenizer_dir": "unused", "trigger_tokens": 1,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600,
               "api_attempts": 5, "max_tool_rounds": 200, "debug_logs": False,
               "pregame_strategy": enabled}
    audit = benchmark_runtime.EpisodeAudit(tmp_path, "instance")
    agent = benchmark_runtime.RecordedCompactingAgent(call, options, audit)
    _play(agent, 8, record_dir=tmp_path / "game")
    assert len(initialization_requests) == int(enabled)
    assert all(len([m for m in messages if m["role"] == "system"]) == 1 for messages in gameplay_requests)
    assert "initialization-only marker" not in json.dumps(gameplay_requests)
    if enabled:
        assert all(POLICY in messages[0]["content"] for messages in gameplay_requests)
        assert (tmp_path / "initialization/instance/policy.md").read_text() == POLICY
    else:
        assert all("[Pre-game strategy]" not in messages[0]["content"] for messages in gameplay_requests)
        assert not (tmp_path / "initialization").exists()
    assert agent._summary_version > 0
    assert agent.keep_recent_decisions == 4 and agent.summary_max_tokens == 1600


def test_native_callback_audits_initialization_retries_with_same_instance(tmp_path, monkeypatch):
    from tests.unit.test_compacting_react_agent import _play, _tokens
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda _path: _tokens)
    monkeypatch.setattr(benchmark_runtime, "install_worker_hooks", lambda _options: None)
    roles = []
    def native_factory(**settings):
        assert settings["model"] == "same-model" and settings["temperature"] == .2
        assert settings["thinking"] is False
        def native(messages, tools=None):
            role = benchmark_runtime.API_ROLE.get()
            roles.append(role)
            if role == "initialization":
                if roles.count(role) == 1:
                    return {"error": "TimeoutError", "retryable": True,
                            "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
                return reply(("write_file", {"path": "policy.md", "content": POLICY}),
                             ("submit_strategy", {"path": "policy.md"}))
            return reply(("advance", {"seconds": 1}))
        return native
    monkeypatch.setattr(benchmark_runtime, "_NATIVE_CALL", native_factory)
    options = {"record_dir": str(tmp_path), "tokenizer_dir": "unused", "trigger_tokens": 32768,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600, "api_attempts": 5,
               "api_timeout": 600, "max_tool_rounds": 200, "debug_logs": False, "pregame_strategy": True}
    model = {"model_name": "same-model", "api_key": "test-private-key",
             "api_url": "http://unused.invalid/v1", "temperature": .2, "is_reasoning": False}
    agent = benchmark_runtime.agent_factory(model, options)
    _play(agent, 1, record_dir=tmp_path / "game")
    rows = [json.loads(line) for line in agent._audit_log.path.read_text().splitlines()]
    calls = [row for row in rows if row["record_type"] == "api_call"]
    assert roles == ["initialization", "initialization", "main"]
    assert [row["usage"]["prompt_tokens"] for row in calls] == [7, 120, 120]
    assert all(row["episode_instance"] == agent.episode_instance for row in rows)
    assert all(row["thinking_requested"] is False for row in calls)
    assert "test-private-key" not in agent._audit_log.path.read_text()


@pytest.mark.parametrize("mixed_maps", [False, True])
def test_cli_records_explicit_condition_hashes_and_only_a_known_public_map(tmp_path, monkeypatch, capsys, mixed_maps):
    from agents.react_agent import benchmark
    monkeypatch.setattr(benchmark, "ReferenceTokenCounter", lambda _path: object())
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"llm_agents_pool": {"mock": {
        "model_name": "mock", "api_url": "http://unused.invalid/v1", "api_key": "not-for-records",
        "temperature": .2, "is_reasoning": False}}}))
    cases = [{"case_id": "hard_macro", "episode": {"opponent": "hard", "enemy_style": "macro"}}]
    if mixed_maps:
        cases.append({"case_id": "other", "episode": {"map_name": "AcropolisLE"}})
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"schema_version": "1", "suite_id": "pregame", "suite_version": "1",
        "purpose": "evaluation", "repetitions": 1, "game_seeds": [1], "max_decisions": 10,
        "episode_defaults": {"race": "terran", "enemy_race": "terran", "map_name": "KairosJunctionLE",
                             "opponent": "hard", "blocking_decisions": True, "game_time_limit_seconds": 30},
        "cases": cases}))
    assert benchmark.main(["--config", str(config), "--model-key", "mock", "--suite", str(suite),
        "--record-dir", str(tmp_path / "run"), "--pregame-strategy", "--dry-run"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["pregame_strategy"] is True
    assert output["initialization"] == initialization.metadata()
    assert output["initialization"]["max_model_rounds"] == 200
    assert output["initialization"]["max_tool_calls"] == 200
    assert output["initialization_public_map_name"] == (None if mixed_maps else "KairosJunctionLE")
    assert not (tmp_path / "run").exists()


def test_initialization_failure_stops_attempt_and_never_calls_gameplay(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda _path: lambda *_args: 1)
    called = []
    def call(*_args, **_kwargs):
        called.append(True)
        return reply(("advance", {"seconds": 1}))
    call.initialize = lambda *_args, **_kwargs: {"error": "HTTPError", "http_status": 401, "retryable": False}
    call.summarize = lambda *_args, **_kwargs: {}
    options = {"record_dir": str(tmp_path), "tokenizer_dir": "unused", "trigger_tokens": 32768,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600, "api_attempts": 5,
               "max_tool_rounds": 200, "debug_logs": False, "pregame_strategy": True}
    audit = benchmark_runtime.EpisodeAudit(tmp_path, "failed-instance")
    agent = benchmark_runtime.RecordedCompactingAgent(call, options, audit)
    env = Environment("fake", record_dir=tmp_path / "game")
    try:
        request, turn = request_for(env, env.reset(EpisodeConfig()))
        for _ in range(2):
            with pytest.raises(AgentStopped) as failure:
                agent(request)
            assert failure.value.agent_context["episode_instance"] == "failed-instance"
            assert failure.value.agent_context["initialization_failed"] is True
        assert not called and not agent.messages
        turn.abort()
    finally:
        env.close()
