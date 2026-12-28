"""Two-agent CLI contracts using simulated outcomes only."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from examples import llm_vs_llm as single, run_deepseek_versus as batch


def outcome(reason):
    result = "Result.Tie" if reason == "time_limit" else None
    return {"record_dir": "recorded", "players": [
        {"player": i, "result": result, "end_reason": reason} for i in (0, 1)
    ]}


@pytest.mark.parametrize("module", [single, batch])
def test_versus_dry_run_uses_benchmark_defaults_without_credentials(module, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(module.agent_module, "llm_api_key", lambda: pytest.fail("should not read keys"))
    root = tmp_path / "not-created"
    assert module.main(["--dry-run", "--record-dir", str(root)]) == 0
    settings = json.loads(capsys.readouterr().out)["budget"]
    assert settings["max_tool_rounds"] == 200 and settings["trigger_tokens"] == 49152
    assert settings["api_timeout"] == 600 and settings["api_attempts"] == 5
    assert not root.exists()


def test_single_does_not_pass_key_to_another_endpoint(monkeypatch):
    monkeypatch.delenv("LLM_OPPONENT_API_KEY", raising=False)
    monkeypatch.setattr(single, "play_match", lambda *a, **kw: pytest.fail("should not launch"))
    with pytest.raises(SystemExit):
        single.main(["--api-base-url", "http://localhost:1234/v1",
                     "--opponent-api-base-url", "http://localhost:2345/v1"])


def test_single_game_preserves_seats_and_rejects_interruption(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "a")
    monkeypatch.setenv("LLM_OPPONENT_API_KEY", "b")

    def play(config, models, **kw):
        assert config.seed == 0 and config.terran_formation == "roles"
        assert [(m["api_key"], m["model_name"], m["temperature"]) for m in models] == [
            ("a", "home", 0), ("b", "away", .2)]
        assert kw["options"]["native_thinking"] and kw["options"]["max_tool_rounds"] == 55
        assert kw["skills"] == ("none", "test-skill")
        info = outcome("time_limit")
        info["players"][1].update(result=None, end_reason="agent_call_failed")
        return info

    monkeypatch.setattr(single, "play_match", play)
    assert single.main(["--seed", "0", "--terran-formation", "roles", "--thinking",
                        "--model", "home", "--opponent-model", "away", "--opponent-temperature", "0.2",
                        "--opponent-skill", "test-skill", "--max-tool-rounds", "55"]) == 1


@pytest.mark.parametrize("recover", [False, True])
def test_batch_retries_same_seed_and_directory_until_valid(recover, tmp_path, monkeypatch, capsys):
    jobs = batch.jobs()
    assert len(jobs) == 120 and [j["seed"] for j in jobs[:20]] == list(range(1, 21))
    monkeypatch.setattr(batch, "jobs", lambda: jobs[:1])
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    pool = SimpleNamespace(imap_unordered=map)
    monkeypatch.setattr(batch.mp, "get_context", lambda _: SimpleNamespace(
        Pool=lambda *a, **kw: nullcontext(pool)))
    attempts = []

    def play(config, models, **kwargs):
        assert models[0] == models[1] and models[0] is not models[1]
        attempts.append((config.seed, kwargs["record_dir"]))
        return outcome("time_limit" if recover and len(attempts) == 2 else "agent_call_failed")

    monkeypatch.setattr(batch, "play_match", play)
    assert batch.main(["--record-dir", str(tmp_path), "--quiet"]) == (0 if recover else 1)
    assert attempts == [(1, tmp_path / jobs[0]["cell"])] * (2 if recover else batch.MATCH_ATTEMPTS)
    assert f"Valid matches: {int(recover)}/1" in capsys.readouterr().out
