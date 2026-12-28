"""ReAct integration checks with real tool turns and a deterministic backend."""
from copy import deepcopy
import json

import pytest

from agents.llm_agent import LLMAgent
from agents.llm_agent.cli import run_episode
from agents.react_agent import ReActAgent, create_agent
from agents.react_agent.prompts import REACT_GUIDANCE, STRATEGIC_GUIDANCE
from sc2bench_env import Environment
from sc2bench_env.interface.agent import AgentInput
from sc2bench_env.interface.config import EpisodeConfig


def reply(name="advance", arguments=None, note="The current work needs time."):
    return {"content": note, "model": "mock", "tool_calls": [{
        "id": "call", "name": name,
        "arguments": arguments if arguments is not None else {"seconds": 5},
    }]}


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_feedback_loop_full_session_and_saved_analysis(tmp_path, capsys, race, worker):
    seen = []
    def call(messages, tools=None):
        seen.append(deepcopy(messages))
        if len(seen) == 1:
            system = messages[0]["content"]
            assert f"You are an expert StarCraft II player controlling {race} through SC2Bench." in system
            assert "autonomous StarCraft II agent" not in system
            assert "New bases provide access to additional mineral fields and geysers" in system
            assert "Gas extraction requires a gas structure and workers" in system
            assert "As mineral fields run out, fewer workers can mine there" in system
            assert "mineral cost and construction time of an expansion" in system
            assert "Workers, buildings, upgrades and troops draw from the same stockpile" in system
            assert system.count("up to three workers per completed gas structure") == 1
            assert "at most half the gathering workforce" not in system
            assert "mineral and gas demand" in system
            assert "available production capacity" in system
            assert "Completed upgrades affect existing and future eligible units" in system
            assert system.count("Request additional workers through train") == 1
            assert system.count("The platform assigns existing workers automatically") == 1
            assert "Workers and troops share the supply cap" in system
            assert "Compatible facilities can produce in parallel" in system
            basics = system.split("2. Game basics\n")[1].split("3. Reading Observation")[0]
            assert "forces present" in basics
            assert "unoccupied geyser" not in basics
            for owner, markers in {
                "terran": ("only at its host", "must be idle to begin upgrading"),
                "protoss": ("completed idle Gateways", "where power and space are available"),
                "zerg": ("fewer than three", "One larva produces two Zerglings", "without using larvae"),
            }.items():
                for marker in markers:
                    assert (marker in basics) == (owner == race)
            assert "submit build and train requests in advance" in system
            assert "subtract living units, units in production and unstarted requests before setting count" in system
            assert "or act directly" not in system
            assert "call advance alone in a separate reply" in system
            assert "even if some goals must wait" in system
            assert "Actions and advance may share" not in system
            assert "<think>" not in system
            assert "Fog may hide surviving enemies" in system
            assert "One train call" not in system
            assert "Decision timing." not in system
            assert "Shorter intervals near contact" not in system
            assert "[Agent Skill:" not in system and "[Pre-game strategy]" not in system
            specs = {tool["function"]["name"]: tool["function"] for tool in tools}
            assert "unoccupied geyser near a completed friendly" in specs["build"]["description"]
            assert "additional target units" in specs["train"]["description"]
            assert specs["train"]["parameters"]["properties"]["count"]["minimum"] == 1
            assert "Call advance as the only tool in a reply" in specs["advance"]["description"]
            assert "after reviewing the current plan" in specs["advance"]["description"]
            timing = (
                "Consider how quickly the situation may change when choosing the interval. "
                "Shorter intervals allow earlier responses to enemy contact, losses, and reinforcement needs."
            )
            assert timing not in system
            assert [name for name, spec in specs.items() if timing in spec["description"]] == ["advance"]
            return reply("query_unit_data", {"race": race, "names": [worker]}, "Check the worker cost.")
        if len(seen) == 2:
            assert seen[-1][-1]["role"] == "tool"
            return reply("train", {"target": worker, "count": 1}, "Train one worker with the available minerals.")
        return reply()

    agent = create_agent(call_llm=call)
    env = Environment("fake", record_dir=tmp_path)
    try:
        info = run_episode(env, agent, EpisodeConfig(race=race, game_time_limit_seconds=10))
        directory = env.record_path
    finally:
        env.close()
    assert info["end_reason"] == "time_limit"
    assert len(seen) == 4
    assert len([m for m in agent.messages if m["role"] == "system"]) == 1
    assert REACT_GUIDANCE in seen[0][0]["content"]
    guidance = "Briefly explain your decision and its rationale before the first tool call."
    for messages in seen:
        assert messages[0]["content"].count(guidance) == 1
        assert guidance not in json.dumps(messages[1:])
        assert "Before calling tools, summarize your decision" not in json.dumps(messages)
    assert all(STRATEGIC_GUIDANCE not in messages[0]["content"] for messages in seen)
    assert all('Strategic guidance' not in messages[0]['content'] for messages in seen)
    assert f"controlling {race}" in seen[0][0]["content"]
    assert "Train one worker" in json.dumps(seen[-1])
    console = capsys.readouterr().out
    assert "Train one worker" in console
    assert "[Model note]\nCheck the worker cost." in console
    assert "<think>" not in console and "[formatted]" not in console
    session = json.loads((directory / "session.json").read_text(encoding="utf8"))
    assert session["scope"] == "episode"
    assert session["messages"][2]["content"] == "Check the worker cost."
    assert "Train one worker" in json.dumps(session["messages"])
    assert (directory / "metrics.json").is_file()
    log = (directory / "log.txt").read_text(encoding="utf8")
    assert "Train one worker" in log
    assert "[Knowledge query]\nquery_unit_data {" in log
    assert f'"names": [\n    "{worker}"' in log
    assert f'[Tool call]\ntrain {{\n  "target": "{worker}",\n  "count": 1\n}}' in log
    assert '[Tool call]\nadvance {\n  "seconds": 5\n}' in log
    assert "[Tool result]\nStatus: staged" in log


def test_rejected_reply_does_not_discard_earlier_staged_work(tmp_path):
    replies = iter([
        reply("train", {"target": "scv", "count": 1}),
        {"content": "Add supply and advance.", "tool_calls": [
            {"id": "advance", "name": "advance", "arguments": {"seconds": 5}},
            {"id": "build", "name": "build", "arguments": {"target": "supply_depot"}},
        ]},
        reply(),
    ])
    agent = create_agent(call_llm=lambda messages, **_: next(replies), verbose=False)
    env = Environment("fake", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig())
        turn = env.begin_tool_turn()
        agent(AgentInput(obs, None, tuple(env.tool_specs()), turn.call))
        actions = turn.finish().to_dicts()
    finally:
        env.close()
    assert [a["name"] for a in actions] == ["train", "advance"]
    assert sum(m["role"] == "tool" and "not_submitted" in m["content"] for m in agent.messages) == 2


def test_api_failure_is_interruption_not_result(tmp_path):
    agent = create_agent(call_llm=lambda messages, **_: {
        "error": "TimeoutError", "retryable": False,
    }, verbose=False)
    env = Environment("fake", record_dir=tmp_path)
    try:
        info = run_episode(env, agent, EpisodeConfig())
    finally:
        env.close()
    assert info["end_reason"] == "agent_call_failed"
    assert info.get("result") is None


def test_retried_api_failure_keeps_its_original_context():
    replies = iter([
        {"model": "mock", "error": "TimeoutError", "retryable": True},
        reply(note="RECOVERED_REPLY"),
    ])
    agent = create_agent(call_llm=lambda messages, **_: next(replies),
                         max_api_attempts=2, api_retry_delay_seconds=0, verbose=False)
    env = Environment("fake")
    try:
        observation = env.reset(EpisodeConfig())
        tools = env.begin_tool_turn()
        turn = agent(AgentInput(observation, None, tuple(env.tool_specs()), tools.call))
        failure = turn.call_failures[0]
        assert "RECOVERED_REPLY" in json.dumps(turn.agent_context["messages"])
        assert "RECOVERED_REPLY" not in json.dumps(failure["messages"])
        snapshot = deepcopy(failure["tools"])
        agent._sent_tools[0]["function"]["description"] = "Later tool description"
        assert failure["tools"] == snapshot
        tools.abort()
    finally:
        env.close()


def test_factory_and_original_agent_are_separate():
    a = create_agent(call_llm=lambda messages, **_: reply())
    b = create_agent(call_llm=lambda messages, **_: reply())
    assert isinstance(a, ReActAgent) and a is not b
    assert a.conversation_mode == "full_session" and a.skill_name is None
    assert a.max_tool_rounds == 24
    assert LLMAgent._append_turn_input is not ReActAgent._append_turn_input


@pytest.mark.parametrize("temperature_args,expected_temperature", [([], 0.0), (["--temperature", "0.4"], 0.4)])
def test_cli_selects_model_without_printing_secret(tmp_path, capsys, temperature_args, expected_temperature):
    from agents.react_agent.cli import main
    config = tmp_path / "models.json"
    config.write_text(json.dumps({"llm_agents_pool": {"test": {
        "model_name": "mock-model", "api_url": "http://localhost:1/v1",
        "api_key": "private-test-value", "temperature": 0.7, "is_reasoning": True,
    }}}), encoding="utf8")
    assert main(["--config", str(config), "--model-key", "test", "--no-thinking", "--dry-run", *temperature_args]) == 0
    text = capsys.readouterr().out
    data = json.loads(text)
    assert "private-test-value" not in text
    assert data["temperature"] == expected_temperature and data["thinking"] is False
    assert data["agent"] == "agents.react_agent.compacting_agent.CompactingReActAgent"
    assert data["trigger_tokens"] == 49152
    assert data["reference_counter"]["encoding"] == "o200k_base"
    assert data["conversation_mode"] == "full_session"


@pytest.mark.parametrize("mode", ["full_session", "per_decision"])
def test_thinking_fields_survive_tool_and_text_replies(tmp_path, capsys, mode):
    seen = []
    def call(messages, tools=None):
        seen.append(deepcopy(messages))
        if len(seen) == 1:
            return {"content": "The worker is still training.", "tool_calls": [],
                    "reasoning": "Review the current production before acting."}
        result = reply()
        result["reasoning"] = "Allow the existing production to finish."
        return result
    agent = create_agent(call_llm=call, thinking_requested=True, conversation_mode=mode)
    env = Environment("fake", record_dir=tmp_path)
    try:
        info = run_episode(env, agent, EpisodeConfig(game_time_limit_seconds=10))
        directory = env.record_path
    finally:
        env.close()
    assert info["end_reason"] == "time_limit"
    first_note = next(m for m in seen[1] if m["role"] == "assistant")
    assert first_note["reasoning_content"] == "Review the current production before acting."
    assert "Allow the existing production to finish." in capsys.readouterr().out
    session = json.loads((directory / "session.json").read_text(encoding="utf8"))
    assert any(m.get("reasoning_content") == "Allow the existing production to finish."
               for m in session["messages"])
    assert REACT_GUIDANCE in session["messages"][0]["content"]
    assert "Allow the existing production to finish." in (directory / "log.txt").read_text(encoding="utf8")


def test_factory_passes_native_thinking_setting(monkeypatch):
    import agents.react_agent.agent as module
    options = {}
    def make(**kwargs):
        options.update(kwargs)
        return lambda messages, **_: reply()
    monkeypatch.setattr(module, "make_llm_call", make)
    module.create_agent(thinking_requested=True)
    assert options["thinking"] is True
    assert options["temperature"] == 0.0


def test_prompted_analysis_survives_transport_history_and_recording_without_native_thinking(
    tmp_path, monkeypatch, capsys,
):
    from io import BytesIO
    import agents.llm_agent.client as client

    analysis = "<think>The current construction needs time to finish.</think>"
    payloads = []

    def serve(request, **kwargs):
        payloads.append(json.loads(request.data))
        message = {"role": "assistant", "content": analysis}
        if len(payloads) > 1:
            message["tool_calls"] = [{
                "id": f"advance_{len(payloads)}", "type": "function",
                "function": {"name": "advance", "arguments": '{"seconds": 5}'},
            }]
        return BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    monkeypatch.setattr(client, "urlopen", serve)
    monkeypatch.setattr("agents.react_agent.agent.llm_api_key", lambda: "test-key")
    monkeypatch.setattr("agents.react_agent.agent.llm_base_url", lambda: "http://example.invalid/v1")
    agent = create_agent(thinking_requested=False)
    env = Environment("fake", record_dir=tmp_path)
    try:
        info = run_episode(env, agent, EpisodeConfig(game_time_limit_seconds=10))
        directory = env.record_path
    finally:
        env.close()

    assert info["end_reason"] == "time_limit"
    assert len(payloads) == 3
    assert all(p["chat_template_kwargs"]["enable_thinking"] is False for p in payloads)
    assert any(m.get("content") == analysis for m in payloads[-1]["messages"])
    assert all("reasoning_content" not in m for m in agent.messages)
    session = json.loads((directory / "session.json").read_text(encoding="utf8"))
    assert any(m.get("content") == analysis for m in session["messages"])
    assert analysis in (directory / "log.txt").read_text(encoding="utf8")
    assert analysis in capsys.readouterr().out


def test_cli_runs_and_records_direct_episode(tmp_path, monkeypatch):
    import agents.react_agent.cli as cli
    monkeypatch.setattr(cli, "make_llm_call", lambda **_: lambda messages, **__: reply())
    monkeypatch.setattr(cli, "Environment", lambda backend, **kwargs: Environment("fake", **kwargs))
    assert cli.main(["--record-dir", str(tmp_path), "--game-time-limit", "10", "--seed", "7"]) == 0
    paths = list(tmp_path.rglob("session.json"))
    assert len(paths) == 1
    session = json.loads(paths[0].read_text(encoding="utf8"))
    assert REACT_GUIDANCE in session["messages"][0]["content"]
    assert (paths[0].parent / "log.txt").is_file()


def test_single_game_compaction_keeps_full_record_without_batch_files(tmp_path, monkeypatch):
    from io import BytesIO
    import agents.react_agent.cli as cli
    import agents.llm_agent.client as client
    from agents.react_agent.compacting_agent import SUMMARY_PREFIX

    payloads = []

    def serve(request, **kwargs):
        payload = json.loads(request.data)
        payloads.append(payload)
        message = {"role": "assistant", "content": "Opening complete."}
        if "max_tokens" not in payload:
            message["tool_calls"] = [{
                "id": f"advance_{len(payloads)}", "type": "function",
                "function": {"name": "advance", "arguments": '{"seconds": 5}'},
            }]
        return BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    monkeypatch.setattr(cli, "Environment", lambda backend, **kwargs: Environment("fake", **kwargs))
    monkeypatch.setattr(cli, "ReferenceTokenCounter", lambda: lambda messages, tools: len(json.dumps(messages)))
    monkeypatch.setattr(cli, "llm_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "llm_base_url", lambda: "http://example.invalid/v1")
    monkeypatch.setattr(client, "urlopen", serve)
    assert cli.main(["--record-dir", str(tmp_path), "--game-time-limit", "30",
                     "--trigger-tokens", "1", "--quiet"]) == 0
    assert [p["max_tokens"] for p in payloads if "max_tokens" in p] == [1600]
    assert payloads[-1]["messages"][1]["content"].startswith(SUMMARY_PREFIX)
    path, = tmp_path.rglob("session.json")
    messages = json.loads(path.read_text(encoding="utf8"))["messages"]
    assert sum(m["role"] == "user" and m["content"].startswith("[Current Observation]") for m in messages) == 6
    assert REACT_GUIDANCE in messages[0]["content"]
    assert "Request appropriate quantities of units" not in messages[0]["content"]
    assert "batch requests" not in messages[0]["content"].lower()
    assert not {p.name for p in tmp_path.rglob("*")} & {
        "audits", "matches", "process.json", "progress.json", "protocol.json",
        "run.lock", "suite.json", "events.jsonl", "requests.jsonl",
    }


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_action_and_query_can_share_reply_before_separate_advance(tmp_path, race, worker):
    calls = [
        {"id": "train", "name": "train", "arguments": {"target": worker, "count": 1}},
        {"id": "query", "name": "query_unit_data", "arguments": {"race": race, "names": [worker]}},
    ]
    responses = iter([{"content": "Train a worker and check its cost.", "tool_calls": calls}, reply()])
    agent = create_agent(call_llm=lambda messages, **_: next(responses), verbose=False)
    env = Environment("fake", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race))
        turn = env.begin_tool_turn()
        result = agent(AgentInput(obs, None, tuple(env.tool_specs()), turn.call))
        actions = turn.finish().to_dicts()
    finally:
        env.close()
    assert [a["name"] for a in actions] == ["train", "advance"]
    replies = [m for m in result.agent_context["messages"] if m["role"] == "tool"]
    assert len(replies) == 3
    assert not any("not_submitted" in m["content"] for m in replies)


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_mixed_advance_waits_for_review_and_allows_correction(race, worker):
    seen, invoked = [], []
    responses = iter([
        {"tool_calls": [
            {"id": "valid", "name": "train", "arguments": {"target": worker, "count": 1}},
            {"id": "invalid", "name": "train", "arguments": {"target": worker, "count": 0}},
            {"id": "early", "name": "advance", "arguments": {"seconds": 30}},
        ]},
        reply("train", {"target": worker, "count": 2}),
        reply(),
    ])

    def model(messages, **_):
        seen.append(deepcopy(messages))
        return next(responses)

    agent = create_agent(call_llm=model, verbose=False)
    env = Environment("fake")
    try:
        obs = env.reset(EpisodeConfig(race=race))
        turn = env.begin_tool_turn()

        def invoke(call):
            invoked.append((len(seen), call.name))
            return turn.call(call)

        agent(AgentInput(obs, None, tuple(env.tool_specs()), invoke))
        actions = turn.finish().to_dicts()
    finally:
        env.close()

    receipts = seen[1][-3:]
    assert [m["tool_call_id"] for m in receipts] == ["valid", "invalid", "early"]
    assert "Status: staged" in receipts[0]["content"]
    assert "Status: rejected" in receipts[1]["content"]
    assert "not_submitted" in receipts[2]["content"] and "advance alone" in receipts[2]["content"]
    assert invoked == [(1, "train"), (1, "train"), (2, "train"), (3, "advance")]
    assert [a["arguments"]["count"] for a in actions[:-1]] == [1, 2]
    assert actions[-1] == {"name": "advance", "arguments": {"seconds": 5}}


def test_query_after_staged_action_remains_available(tmp_path):
    replies = iter([
        reply("train", {"target": "scv", "count": 1}),
        reply("query_map_overview", {}),
        reply(),
    ])
    seen = []
    def call(messages, tools=None):
        seen.append(deepcopy(messages))
        return next(replies)
    agent = create_agent(call_llm=call, verbose=False)
    env = Environment("fake", record_dir=tmp_path)
    try:
        info = run_episode(env, agent, EpisodeConfig(game_time_limit_seconds=5))
    finally:
        env.close()
    assert info["end_reason"] == "time_limit"
    assert len(seen) == 3 and seen[-1][-1]["role"] == "tool"
    assert "Map overview at game time 0" in seen[-1][-1]["content"]


def test_unknown_tool_execution_is_not_retried(tmp_path):
    invoked = []
    def fail(tool_call):
        invoked.append(tool_call.name)
        raise OSError("delivery failed")
    agent = create_agent(call_llm=lambda messages, **_: {"content": "Train and advance.", "tool_calls": [
        {"id": "train", "name": "train", "arguments": {"target": "scv", "count": 1}},
        {"id": "advance", "name": "advance", "arguments": {"seconds": 5}},
    ]}, verbose=False)
    env = Environment("fake", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig())
        from sc2bench_env.interface.agent import AgentStopped
        with pytest.raises(AgentStopped) as stop:
            agent(AgentInput(obs, None, tuple(env.tool_specs()), fail))
    finally:
        env.close()
    assert invoked == ["train"]
    replies = [m for m in stop.value.agent_context["messages"] if m["role"] == "tool"]
    assert "execution_unknown" in replies[0]["content"]
    assert "not_submitted" in replies[1]["content"]


def test_text_only_replies_get_tool_feedback_without_calling_environment(tmp_path):
    seen, actual_calls = [], []
    replies = iter([
        {"content": "I need to inspect the available information before choosing an action.", "tool_calls": []},
        {"content": "The ongoing work can continue while I wait.", "tool_calls": []},
        reply(),
    ])
    def call(messages, tools=None):
        seen.append(deepcopy(messages))
        return next(replies)
    env = Environment("fake", record_dir=tmp_path)
    agent = create_agent(call_llm=call, verbose=False)
    try:
        obs = env.reset(EpisodeConfig())
        turn = env.begin_tool_turn()
        def tool_call(call):
            actual_calls.append(call.name)
            return turn.call(call)
        agent(AgentInput(obs, None, tuple(env.tool_specs()), tool_call))
        actions = turn.finish().to_dicts()
    finally:
        env.close()
    assert actual_calls == ["advance"]
    assert len(seen) == 3
    for messages in seen[1:]:
        assert messages[-1]["role"] == "user"
        assert "No tool was called" in messages[-1]["content"]
        assert "advance alone" in messages[-1]["content"]
    assert actions == [{"name": "advance", "arguments": {"seconds": 5}}]


def test_next_observation_has_no_repeated_actor_instruction(tmp_path):
    seen = []
    def call(messages, tools=None):
        seen.append(deepcopy(messages))
        return reply()
    env = Environment("fake", record_dir=tmp_path)
    agent = create_agent(call_llm=call, verbose=False)
    try:
        run_episode(env, agent, EpisodeConfig(game_time_limit_seconds=10))
    finally:
        env.close()
    assert len(seen) == 2
    assert all(m[-1]["role"] == "user" and "[Current Observation]" in m[-1]["content"] for m in seen)
    assert sum(m["role"] == "system" for m in seen[-1]) == 1
    assert not any("Select the next tools using" in (m.get("content") or "") for m in seen[-1])


@pytest.mark.parametrize('race,skill', [('terran','terran/two-base-tanks'),
    ('protoss','protoss/macro-stalkers'),('zerg','zerg/lurkers')])
def test_selected_skill_reaches_the_model_once_per_session(tmp_path,race,skill):
    from agents.llm_agent.skills import load_skill
    seen=[]
    def call(messages,tools=None):
        seen.append(deepcopy(messages))
        return reply()
    env=Environment('fake',record_dir=tmp_path)
    agent=create_agent(call_llm=call,verbose=False,skill_name=skill)
    try:
        run_episode(env,agent,EpisodeConfig(race=race,game_time_limit_seconds=10))
    finally:
        env.close()
    text=load_skill(skill)[1]
    assert len(seen)==2
    assert all(m[0]['content'].count(text)==1 for m in seen)
    assert all(sum(x['role']=='system' for x in m)==1 for m in seen)


def test_cli_rejects_a_skill_from_another_race_before_model_setup(monkeypatch):
    from agents.react_agent import cli
    monkeypatch.setattr(cli,'llm_model',lambda:pytest.fail('model setup ran before validation'))
    with pytest.raises(SystemExit) as stopped:
        cli.main(['--race','terran','--skill','zerg/lurkers','--dry-run'])
    assert stopped.value.code==2
