"""Built-in skill guidance and run provenance."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from agents.llm_agent.skills import load_skill
from agents.react_agent import benchmark, benchmark_runtime, benchmark_report
from agents.react_agent.prompts import POLICY_GUIDANCE, STRATEGIC_GUIDANCE
from tests.unit.test_compacting_react_agent import _advance, _play, _tokens


SKILL = "terran/two-base-tanks"


def options(tmp_path, **overrides):
    return {"record_dir": str(tmp_path), "trigger_tokens": 1,
            "keep_recent_decisions": 4, "summary_max_tokens": 1600,
            "api_attempts": 5, "max_tool_rounds": 200, "debug_logs": False,
            **overrides}


@pytest.mark.parametrize("guidance", [False, True])
@pytest.mark.parametrize("skill", ["none", SKILL, "terran/tvt-tank-timing", "terran/three-base-bio-tank"])
def test_native_skill_system_injection_survives_compaction(tmp_path, monkeypatch, skill, guidance):
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda: _tokens)
    seen = []

    def call(messages, tools=None):
        seen.append(deepcopy(messages))
        return _advance("ordinary game note " * 50)

    call.summarize = lambda *_args, **_kwargs: {"content": "Earlier production continues.", "tool_calls": []}
    loaded = load_skill(skill)
    expected = sha256(loaded[1].encode("utf-8")).hexdigest() if loaded else None
    agent = benchmark_runtime.RecordedCompactingAgent(
        call, options(tmp_path, skill_name=skill, skill_sha256=expected, strategic_guidance=guidance),
        benchmark_runtime.EpisodeAudit(tmp_path, "skill-test"))
    _play(agent, 8, record_dir=tmp_path / "game")
    assert agent._summary_version > 0
    assert all(len([m for m in messages if m["role"] == "system"]) == 1 for messages in seen)
    assert all(messages[0]["content"].count(POLICY_GUIDANCE) == int(bool(loaded)) for messages in seen)
    assert all(messages[0]["content"].count(STRATEGIC_GUIDANCE) == int(guidance) for messages in seen)
    if loaded:
        assert all(f"[Pre-game strategy]\n{loaded[1]}" in messages[0]["content"] for messages in seen)
        assert agent.skill_name == skill and agent.skill_text == loaded[1]
    else:
        assert agent.skill_name is None and not agent.skill_text
        assert all("[Agent Skill:" not in messages[0]["content"] for messages in seen)


def test_same_strategy_has_identical_player_input_regardless_of_source(tmp_path, monkeypatch):
    from sc2bench_env.catalog.knowledge import record_fields
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda: _tokens)
    name, text = load_skill("terran/three-base-bio-tank")
    digest = sha256(text.encode("utf-8")).hexdigest()
    shared = {"policy": text, "sha256": digest, "knowledge": record_fields()}
    prompts = []

    def call(messages, tools=None):
        prompts.append(messages[0]["content"])
        return _advance("Continue.")

    call.summarize = call
    for index, condition in enumerate([dict(skill_name=name, skill_sha256=digest),
                                       dict(pregame_strategy=True, shared_policy=shared)]):
        agent = benchmark_runtime.RecordedCompactingAgent(
            call, options(tmp_path, trigger_tokens=0, **condition),
            benchmark_runtime.EpisodeAudit(tmp_path, str(index)))
        _play(agent, 1, record_dir=tmp_path / f"game{index}")
    assert len(prompts) == 2 and prompts[0] == prompts[1]
    assert prompts[0].count(text) == 1 and name not in prompts[0]


@pytest.mark.parametrize("overrides,match", [
    ({"skill_name": SKILL, "skill_sha256": "0" * 64}, "changed after benchmark preflight"),
    ({"skill_name": SKILL, "pregame_strategy": True}, "cannot be combined"),
])
def test_runtime_rejects_changed_skill_or_mixed_strategy(tmp_path, monkeypatch, overrides, match):
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda: _tokens)

    def call(*_args, **_kwargs):
        pytest.fail("Construction must not call the model")

    call.summarize = call
    with pytest.raises(ValueError, match=match):
        benchmark_runtime.RecordedCompactingAgent(
            call, options(tmp_path, **overrides), benchmark_runtime.EpisodeAudit(tmp_path, "reject"))


def cli_args(tmp_path, monkeypatch, *, race="terran"):
    monkeypatch.setattr(benchmark, "ReferenceTokenCounter", lambda: _tokens)
    config = tmp_path / "models.json"
    config.write_text(json.dumps({"default_model_key": "mock", "llm_agents_pool": {"mock": {
        "model_name": "mock", "api_url": "http://unused.invalid/v1", "api_key": "never-record-this-key",
        "temperature": .6, "is_reasoning": False}}}), encoding="utf-8")
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"schema_version": "1", "suite_id": "skill", "suite_version": "1",
        "purpose": "evaluation", "repetitions": 1, "game_seeds": [1], "max_decisions": 10,
        "episode_defaults": {"race": race, "enemy_race": "terran", "map_name": "KairosJunctionLE",
                             "opponent": "hard", "blocking_decisions": True, "game_time_limit_seconds": 30},
        "cases": [{"case_id": "macro", "episode": {"enemy_style": "macro"}}]}), encoding="utf-8")
    return ["--config", str(config), "--suite", str(suite), "--record-dir", str(tmp_path / "run"),
            "--skill", SKILL]


def test_second_coordinator_cannot_replace_owner_metadata(tmp_path, monkeypatch):
    argv = cli_args(tmp_path, monkeypatch)
    run = tmp_path / "run"
    run.mkdir()
    original = b'{"coordinator_pid":123}'
    (run / "process.json").write_bytes(original)
    with benchmark.coordinator_lock(run / "run.lock"):
        with pytest.raises(RuntimeError, match="already running"):
            benchmark.main(argv)
        assert (run / "process.json").read_bytes() == original


def test_cannot_resume_fake_records_with_live_backend(tmp_path, monkeypatch):
    argv = cli_args(tmp_path, monkeypatch)
    monkeypatch.setattr(benchmark, "run_parallel", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(benchmark, "serialize_factories", lambda *_args: None)
    monkeypatch.setattr(benchmark_report, "main", lambda _argv: 0)
    assert benchmark.main([*argv, "--backend", "fake"]) == 130
    run = tmp_path / "run"
    before = {p.name: p.read_bytes() for p in run.glob("*.json")}
    with pytest.raises(ValueError, match="different experiment"):
        benchmark.main([*argv, "--backend", "sharpy"])
    assert before == {p.name: p.read_bytes() for p in run.glob("*.json")}


@pytest.mark.parametrize("guidance", [True, False])
def test_cli_skill_provenance_dry_run_and_saved_metadata(tmp_path, monkeypatch, capsys, guidance):
    argv = cli_args(tmp_path, monkeypatch)
    if guidance:
        argv.append("--strategic-guidance")
    assert benchmark.main([*argv, "--dry-run"]) == 0
    dry = json.loads(capsys.readouterr().out)
    text = load_skill(SKILL)[1]
    digest = sha256(text.encode("utf-8")).hexdigest()
    assert dry["skill"] == SKILL and dry["skill_sha256"] == digest
    assert dry["skill_source"] == f"agents/llm_agent/skills/{SKILL}.md"
    assert not (tmp_path / "run").exists()
    # Exercise actual metadata/protocol creation without workers, SC2 or an API.
    monkeypatch.setattr(benchmark, "run_parallel", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(benchmark, "serialize_factories", lambda *_args: None)
    monkeypatch.setattr(benchmark_report, "main", lambda _argv: 0)
    assert benchmark.main(argv) == 130  # zero completed workers is interrupted
    run = tmp_path / "run"
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    identity = json.loads((run / "matches/run_identity.json").read_text(encoding="utf-8"))
    batch = json.loads(next(run.glob("matches/batch_*/batch.json")).read_text(encoding="utf-8"))
    for settings in [dry, protocol, identity["agent"]["settings"], batch["agent_metadata"]["settings"]]:
        assert settings["strategic_guidance"] is guidance
        assert settings["strategic_guidance_sha256"] == (sha256(STRATEGIC_GUIDANCE.encode()).hexdigest() if guidance else None)
        assert settings["skill"] == SKILL and settings["skill_sha256"] == digest
        assert settings["skill_snapshot"] == "skill.md"
        assert "never-record-this-key" not in json.dumps(settings)
    assert (run / "skill.md").read_bytes() == text.encode("utf-8")
    benchmark.save_skill_snapshot(run, text, digest)
    (run / "skill.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot does not match"):
        benchmark.save_skill_snapshot(run, text, digest)
    assert (run / "skill.md").read_text(encoding="utf-8") == "changed"


@pytest.mark.parametrize("case", ["pregame", "wrong_race"])
def test_cli_rejects_incompatible_skill_before_start(tmp_path, monkeypatch, case):
    argv = cli_args(tmp_path, monkeypatch, race="protoss" if case == "wrong_race" else "terran")
    if case == "pregame":
        argv.append("--pregame-strategy")
    with pytest.raises(SystemExit) as error:
        benchmark.main([*argv, "--dry-run"])
    assert error.value.code == 2
    assert not (tmp_path / "run").exists()
