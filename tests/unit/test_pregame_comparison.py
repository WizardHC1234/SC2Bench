"""Exercise the sequential controller without API calls or native games."""
import json
from pathlib import Path

import pytest

from scripts import run_pregame_comparison as comparison
from sc2bench_env.benchmark import BenchmarkSuite

REPO = Path(__file__).resolve().parents[2]
SUITE = REPO / "benchmarks/kairos_tvt_200.json"


def setup_run(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(comparison, "ROOT", project)
    monkeypatch.setattr(comparison, "source_commit", lambda: "test-source-commit")
    monkeypatch.setattr(comparison, "code_fingerprints", lambda **kwargs: {"source": "test-content-hash", **kwargs})
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"llm_agents_pool": {"deepseek-v4.1-flash": {
        "api_url": "http://localhost:12325/v1", "api_key": "NEVER-SERIALIZE-THIS-SECRET",
        "model_name": "deepseek-v4.1-flash", "is_reasoning": False, "temperature": .2,
    }}}), encoding="utf-8")
    root = tmp_path / "records"
    return ["--record-dir", str(root), "--config", str(config), "--suite", str(SUITE)], root


def fake_children(monkeypatch, *, exits=(0, 0), quotas=(200, 200)):
    events = []
    commands = []

    class Child:
        def __init__(self, command, *, cwd, env, stdout, stderr, **kwargs):
            index = len(commands)
            self.directory = Path(command[command.index("--record-dir") + 1])
            self.exit = exits[index]
            self.quota = quotas[index]
            self.pid = 900000 + index
            self.returncode = None
            self.name = self.directory.name
            if index:
                assert events[-1] == ("wait", "baseline"), "Children must never overlap"
                manifest = json.loads((self.directory.parent / "comparison.json").read_text())
                assert manifest["stages"][0]["status"] == "completed"
            assert not Path(stdout.name).is_relative_to(self.directory.parent)
            assert env["TEMP"] == env["TMP"] == str(comparison.ROOT / "temp")
            commands.append(command)
            events.append(("start", self.name))

        def wait(self):
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / "progress.json").write_text(json.dumps({
                "status": "completed" if self.quota == 200 else "failed",
                "valid_games": self.quota, "expected_valid_games": 200,
            }), encoding="utf-8")
            self.returncode = self.exit
            events.append(("wait", self.name))
            return self.exit

    monkeypatch.setattr(comparison.subprocess, "Popen", Child)
    return commands, events


def test_suite_has_200_matched_case_seed_configurations():
    suite = BenchmarkSuite.load(SUITE)
    plan = suite.episode_plan()
    assert len(plan) == 200
    assert suite.max_decisions == 500
    pairs = {(row["config"].opponent, row["config"].enemy_style) for row in plan}
    assert pairs == {(difficulty, style)
                     for difficulty in ("mediumhard", "hard", "harder", "veryhard")
                     for style in ("rush", "timing", "power", "macro", "air")}
    for pair in pairs:
        assert sorted(row["config"].seed for row in plan
                      if (row["config"].opponent, row["config"].enemy_style) == pair) == list(range(1, 11))
    assert all(row["config"].race == row["config"].enemy_race == "terran"
               and row["config"].map_name == "KairosJunctionLE"
               and row["config"].game_time_limit_seconds == 1800 for row in plan)


@pytest.mark.parametrize("guidance", [True, False])
def test_two_groups_use_existing_benchmark_identically_and_run_sequentially(tmp_path, monkeypatch, guidance):
    argv, root = setup_run(tmp_path, monkeypatch)
    if guidance:
        argv.append("--strategic-guidance")
    commands, events = fake_children(monkeypatch)
    assert comparison.main(argv) == 0
    assert events == [("start", "baseline"), ("wait", "baseline"),
                      ("start", "pregame_strategy"), ("wait", "pregame_strategy")]
    baseline, strategy = commands
    assert baseline[:3] == [comparison.sys.executable, "-m", "agents.react_agent.benchmark"]
    assert "--pregame-strategy" not in baseline
    assert strategy[-3:] == ["--pregame-model-key", "deepseek-v4.1-flash", "--pregame-strategy"]
    for command in commands:
        assert ("--strategic-guidance" in command) == guidance
        assert ("--no-strategic-guidance" in command) == (not guidance)
        expected = {"--temperature": "0.0", "--max-parallel": "10", "--trigger-tokens": "49152",
                    "--keep-recent-decisions": "4", "--summary-max-tokens": "1600",
                    "--max-tool-rounds": "200", "--api-timeout": "600", "--api-attempts": "5"}
        assert all(command[command.index(flag) + 1] == value for flag, value in expected.items())
    normalized = [command[:command.index("--record-dir") + 1] + ["RECORD"]
                  + command[command.index("--record-dir") + 2:] for command in commands]
    assert normalized[0] == normalized[1][:-3]
    state = json.loads((root / "comparison.json").read_text())
    assert state["status"] == "completed"
    assert state["source_commit"] == "test-source-commit"
    assert state["settings"]["thinking"] is False
    assert state["settings"]["strategic_guidance"] is guidance
    assert bool(state["settings"]["strategic_guidance_sha256"]) is guidance
    assert [stage["child_pid"] for stage in state["stages"]] == [900000, 900001]
    assert [stage["exit_status"] for stage in state["stages"]] == [0, 0]
    assert "NEVER-SERIALIZE-THIS-SECRET" not in (root / "comparison.json").read_text()
    assert sorted(path.name for path in root.iterdir()) == ["baseline", "comparison.json", "pregame_strategy"]
    # A completed comparison is a no-op: never launch either group again.
    assert comparison.main(argv) == 0
    assert len(commands) == 2


@pytest.mark.parametrize("exit_code,quota", [(1, 0), (0, 199)])
def test_failed_or_incomplete_baseline_never_starts_strategy(tmp_path, monkeypatch, exit_code, quota):
    argv, root = setup_run(tmp_path, monkeypatch)
    commands, _ = fake_children(monkeypatch, exits=(exit_code,), quotas=(quota,))
    assert comparison.main(argv) == 1
    assert len(commands) == 1
    state = json.loads((root / "comparison.json").read_text())
    assert state["status"] == "failed" and state["stopped_after"] == "baseline"
    assert state["stages"][1]["status"] == "pending"
    assert not (root / "pregame_strategy").exists()


def test_dry_run_does_not_write_records_or_launch_children(tmp_path, monkeypatch, capsys):
    argv, root = setup_run(tmp_path, monkeypatch)
    commands, _ = fake_children(monkeypatch)
    assert comparison.main([*argv, "--dry-run"]) == 0
    assert not commands and not root.exists()
    state = json.loads(capsys.readouterr().out)
    assert state["settings"]["total_expected_valid_games"] == 400


def test_resume_skips_completed_baseline_and_preserves_partial_strategy_data(tmp_path, monkeypatch):
    argv, root = setup_run(tmp_path, monkeypatch)
    commands, _ = fake_children(monkeypatch, exits=(0, 1), quotas=(200, 100))
    assert comparison.main(argv) == 1
    assert len(commands) == 2
    sentinel = root / "pregame_strategy" / "existing_episode.txt"
    sentinel.write_text("already recorded data")
    resumed, events = fake_children(monkeypatch, exits=(0,), quotas=(200,))
    assert comparison.main(argv) == 0
    assert len(resumed) == 1
    assert events == [("start", "pregame_strategy"), ("wait", "pregame_strategy")]
    assert sentinel.read_text() == "already recorded data"
    state = json.loads((root / "comparison.json").read_text())
    assert [len(stage["attempts"]) for stage in state["stages"]] == [1, 2]
    assert "stopped_after" not in state


def test_thinking_config_is_rejected_before_start(tmp_path, monkeypatch):
    argv, root = setup_run(tmp_path, monkeypatch)
    config = Path(argv[argv.index("--config") + 1])
    model = json.loads(config.read_text())
    model["llm_agents_pool"]["deepseek-v4.1-flash"].update(is_reasoning=True, reasoning_effort="medium")
    config.write_text(json.dumps(model))
    commands, _ = fake_children(monkeypatch)
    with pytest.raises(SystemExit):
        comparison.main(argv)
    assert not commands and not root.exists()


def test_resume_rejects_different_source_or_settings(tmp_path, monkeypatch):
    argv, root = setup_run(tmp_path, monkeypatch)
    commands, _ = fake_children(monkeypatch)
    assert comparison.main(argv) == 0
    with pytest.raises(SystemExit):
        comparison.main([*argv, "--temperature", "0.6"])
    assert len(commands) == 2
    monkeypatch.setattr(comparison, "source_commit", lambda: "different-source-commit")
    with pytest.raises(SystemExit):
        comparison.main(argv)
    assert len(commands) == 2


@pytest.mark.parametrize("change", ["commit", "uncommitted_code", "model_name", "api_url", "is_reasoning", "reasoning_effort"])
def test_inputs_changed_between_groups_prevent_strategy_launch(tmp_path, monkeypatch, change):
    argv, root = setup_run(tmp_path, monkeypatch)
    commands, _ = fake_children(monkeypatch)
    original_completed = comparison.completed_progress
    changed = False

    def completed(directory, expected):
        nonlocal changed
        result = original_completed(directory, expected)
        if result and Path(directory).name == "baseline" and not changed:
            changed = True
            if change == "commit":
                monkeypatch.setattr(comparison, "source_commit", lambda: "different-commit")
            elif change == "uncommitted_code":
                monkeypatch.setattr(comparison, "code_fingerprints", lambda **kwargs: {"source": "changed-file-content"})
            else:
                config = Path(argv[argv.index("--config") + 1])
                data = json.loads(config.read_text())
                values = {"model_name": "changed-model", "api_url": "http://changed.invalid/v1",
                          "is_reasoning": True, "reasoning_effort": "medium"}
                data["llm_agents_pool"]["deepseek-v4.1-flash"][change] = values[change]
                config.write_text(json.dumps(data))
        return result

    monkeypatch.setattr(comparison, "completed_progress", completed)
    assert comparison.main(argv) == 1
    assert len(commands) == 1
    state = json.loads((root / "comparison.json").read_text())
    assert state["status"] == "failed" and state["stopped_after"] == "pregame_strategy"
    assert state["stages"][0]["status"] == "completed"
    assert state["stages"][1]["child_pid"] is None
    assert not (root / "pregame_strategy").exists()
    assert "NEVER-SERIALIZE-THIS-SECRET" not in json.dumps(state)
