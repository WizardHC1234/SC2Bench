"""Exercise both benchmark clients in one process, without SC2 or a network."""
import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.react_agent import benchmark_runtime as runtime
from agents.react_agent import versus
from sc2bench_env import AgentTurn, EpisodeConfig
from sc2bench_env.interface.tools import ToolCall
from sc2bench_env.versus import VersusMatch, run_versus


def test_self_play_requires_separate_react_sessions(tmp_path):
    from agents.react_agent.agent import ReActAgent

    agent = ReActAgent(lambda *args, **kwargs: pytest.fail("shared agent was called"), verbose=False)
    match = VersusMatch(backend="fake", record_dir=tmp_path)
    with pytest.raises(ValueError, match="separate agent instances"):
        run_versus(match, agent, agent, EpisodeConfig(), verbose=False)
    assert not list(tmp_path.iterdir())
    assert not agent.messages


@pytest.fixture
def paired_models(monkeypatch):
    def factory(model, options):
        def agent(request):
            request.call_tool(ToolCall("advance", {"seconds": 5}))
            return AgentTurn()

        agent.episode_instance = f"instance-{model['model_name']}"
        return agent

    monkeypatch.setattr(versus, "agent_factory", factory)
    return [dict(model_name=name, temperature=0, api_key="private-key")
            for name in ("left", "right")]


def test_match_links_each_seat_to_its_closed_record(tmp_path, paired_models):
    info = versus.play_match(EpisodeConfig(game_time_limit_seconds=4), paired_models,
                             record_dir=tmp_path, backend="fake")
    marker, = tmp_path.glob("*/match.json")
    saved = json.loads(marker.read_bytes())
    assert saved["valid_result"] and "error_type" not in saved
    for i, seat in enumerate(saved["players"]):
        metrics = json.loads((marker.parent / f"player_{i}" / "metrics.json").read_bytes())
        assert seat["episode_id"] == metrics["episode_id"] == info["players"][i]["episode_id"]
    assert len({seat["episode_id"] for seat in saved["players"]}) == 2


@pytest.mark.parametrize("opened", [0, 1, 2])
def test_failed_match_retains_available_diagnostics(monkeypatch, tmp_path, paired_models, opened):
    rows = [dict(player=i, episode_id=f"episode-{i}", sc2_player_id=2-i,
                 start_location=[10+i, 20], end_reason="time_limit", result="Result.Tie")
            for i in range(opened)]
    engine = {"partial_steps": 3}
    info = dict(record_dir=str(tmp_path), players=rows, engine=engine)
    match = SimpleNamespace(close=Mock(), outcome=lambda: info)
    monkeypatch.setattr(versus, "_Match", lambda **kwargs: match)
    failure = RuntimeError("unredacted message with private-key")
    monkeypatch.setattr(versus, "run_versus", Mock(side_effect=failure))
    with pytest.raises(RuntimeError) as caught:
        versus.play_match(EpisodeConfig(), paired_models, record_dir=tmp_path, order_by_spawn=True)
    assert caught.value is failure
    match.close.assert_called_once()
    raw = (tmp_path / "match.json").read_text(encoding="utf-8")
    assert "unredacted" not in raw and "private-key" not in raw
    saved = json.loads(raw)
    assert saved["error_type"] == "RuntimeError" and saved["valid_result"] is False
    assert saved["engine"] == engine
    assert [s["instance"] for s in saved["players"]] == ["instance-left", "instance-right"]
    for i, seat in enumerate(saved["players"]):
        for key in ("episode_id", "sc2_player_id", "start_location"):
            if i < opened:
                assert seat[key] == rows[i][key]
            else:
                assert key not in seat


def test_diagnostic_failure_preserves_runner_exception(monkeypatch, tmp_path, paired_models):
    match = SimpleNamespace(close=Mock(side_effect=OSError("cleanup failed")),
                            outcome=lambda: {"record_dir": str(tmp_path), "players": []})
    monkeypatch.setattr(versus, "_Match", lambda **kwargs: match)
    failure = RuntimeError("runner failed")
    monkeypatch.setattr(versus, "run_versus", Mock(side_effect=failure))
    write = Mock(side_effect=OSError("write failed"))
    monkeypatch.setattr(versus, "atomic_json", write)
    with pytest.raises(RuntimeError) as caught:
        versus.play_match(EpisodeConfig(), paired_models, record_dir=tmp_path)
    assert caught.value is failure
    write.assert_called_once()


@pytest.mark.parametrize("native_thinking", [True, False])
def test_versus_clients_keep_separate_payloads_history_and_audits(monkeypatch, tmp_path, native_thinking):
    monkeypatch.setattr(runtime, "ReferenceTokenCounter", lambda: lambda msgs, tools: len(msgs))
    sent = {"left": [], "right": []}
    hashes = {"left": [], "right": []}

    def responder(side):
        def respond(request, timeout, context=None):
            body = json.loads(request.data)
            assert request.full_url == f"http://{side}.invalid/v1/chat/completions"
            assert request.get_header("Authorization") == f"Bearer {side}-private-key"
            assert body["model"] == side and timeout == 600
            sent[side].append(body)
            hashes[side].append(hashlib.sha256(request.data).hexdigest())
            message = {"content": f"note-{side}"}
            if "tools" in body:
                message["tool_calls"] = [{
                    "id": f"call-{len(sent[side])}", "type": "function",
                    "function": {"name": "advance", "arguments": '{"seconds":1}'},
                }]
            completion = {"choices": [{"message": message}]}
            if side == "right":
                completion.update(model="served-right", system_fingerprint="fixture-backend")
            return io.BytesIO(json.dumps(completion).encode())
        return respond

    monkeypatch.setattr(runtime, "_NATIVE_OPEN", responder("left"))
    monkeypatch.setattr(runtime, "build_opener", lambda *_: SimpleNamespace(open=responder("right")))
    original = runtime.client_module.build_chat_payload, runtime.client_module.urlopen

    def player(side, **settings):
        model = {"model_name": side, "api_key": side + "-private-key",
                 "api_url": f"http://{side}.invalid/v1", **settings}
        return runtime.agent_factory(model, {
            "record_dir": tmp_path, "api_timeout": 600, "api_attempts": 5,
            "max_tool_rounds": 200, "debug_logs": False, "direct_http": side == "right",
            "native_thinking": native_thinking,
            "trigger_tokens": 1, "keep_recent_decisions": 4,
            "summary_max_tokens": 1600 if side == "left" else 900,
        })

    left = player("left", temperature=0, is_reasoning=native_thinking)
    right = player("right", temperature=.2, reasoning_effort="high")
    assert left.thinking_requested == native_thinking and right.thinking_requested
    match = VersusMatch(backend="fake", record_dir=tmp_path)
    outcome = run_versus(match, left, right, EpisodeConfig(game_time_limit_seconds=6), verbose=False)
    assert [p["end_reason"] for p in outcome["players"]] == ["time_limit", "time_limit"]
    assert original == (runtime.client_module.build_chat_payload, runtime.client_module.urlopen)
    assert left.episode_instance != right.episode_instance
    for agent, side, other in [(left, "left", "right"), (right, "right", "left")]:
        calls = sent[side]
        assert len(calls) == 7 and "tools" not in calls[-2]
        assert all("tools" in c for c in calls if c is not calls[-2])
        assert f"note-{other}" not in json.dumps(calls)
        assert f"note-{side}" in json.dumps(calls[-1])
        for call in calls:
            if agent is left:
                enabled = native_thinking and "tools" in call
                assert call["temperature"] == 0
                assert call["thinking"]["type"] == ("enabled" if enabled else "disabled")
                assert call["chat_template_kwargs"]["enable_thinking"] == enabled
                assert "reasoning_effort" not in call and "max_completion_tokens" not in call
                assert call.get("max_tokens") == (None if "tools" in call else 1600)
            else:
                assert call["temperature"] == .2 and call["reasoning_effort"] == "high"
                assert "thinking" not in call and "max_tokens" not in call
                assert call.get("max_completion_tokens") == (None if "tools" in call else 900)
        audit = (tmp_path / "audits" / f"{agent.episode_instance}.jsonl").read_text(encoding="utf-8")
        assert "-private-key" not in audit and f"note-{other}" not in audit
        rows = [json.loads(line) for line in audit.splitlines()]
        api_calls = [r for r in rows if r["record_type"] == "api_call"]
        assert [r["request_sha256"] for r in api_calls] == hashes[side]
        assert "fixture-backend" not in audit and f"note-{side}" not in json.dumps(api_calls)
        if side == "right":
            assert all(r["model_reported"] == "served-right" for r in api_calls)
            assert all(r["system_fingerprint_sha256"] == hashlib.sha256(b"fixture-backend").hexdigest()
                       for r in api_calls)
        else:
            assert all(r["model_reported"] is None and "system_fingerprint_sha256" not in r for r in api_calls)
        assert [r["role"] for r in rows if r["record_type"] == "api_call"] == (
            ["main"] * 5 + ["compaction", "main"])
        for row in rows:
            if row["record_type"] == "api_call":
                assert row["thinking_requested"] == (agent is right or native_thinking and row["role"] == "main")
        assert any(r.get("event") == "compaction" and r["status"] == "completed" for r in rows)
