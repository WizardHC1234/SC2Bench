"""Formation selection must reach episode identity without changing old suites."""
import json

import pytest

from sc2bench_env.benchmark import BenchmarkSuite
from sc2bench_env.interface.config import EpisodeConfig
from agents.react_agent import benchmark, benchmark_report
from tests.unit.test_benchmark_skill import cli_args


def test_episode_formation_is_opt_in_and_supports_all_three_races():
    assert EpisodeConfig().to_dict()["terran_formation"] == "legacy"
    assert EpisodeConfig(terran_formation="roles").to_dict()["terran_formation"] == "roles"
    with pytest.raises(ValueError, match="legacy or roles"):
        EpisodeConfig(terran_formation="unknown")
    for race in ("terran", "zerg", "protoss"):
        assert EpisodeConfig(race=race, terran_formation="roles").terran_formation == "roles"


def test_cli_override_reaches_saved_suite_protocol_and_identity(tmp_path, monkeypatch, capsys):
    argv = cli_args(tmp_path, monkeypatch)
    suite_path = tmp_path / "suite.json"
    data = json.loads(suite_path.read_text(encoding="utf-8"))
    data["cases"][0]["episode"]["terran_formation"] = "legacy"
    suite_path.write_text(json.dumps(data), encoding="utf-8")
    suite = BenchmarkSuite.load(suite_path)
    original_hash = suite.sha256
    selected = suite.with_overrides(terran_formation="roles")
    assert selected.sha256 != original_hash
    assert all(p["config"].terran_formation == "roles" for p in selected.episode_plan())
    assert suite.episode_plan()[0]["config"].terran_formation == "legacy"
    argv += ["--terran-formation", "roles"]
    assert benchmark.main([*argv, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["terran_formation_modes"] == ["roles"]
    monkeypatch.setattr(benchmark, "run_parallel", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(benchmark, "serialize_factories", lambda *_args: None)
    monkeypatch.setattr(benchmark_report, "main", lambda _argv: 0)
    assert benchmark.main(argv) == 130
    saved = BenchmarkSuite.load(tmp_path / "run/suite.json")
    assert saved.sha256 == selected.sha256
    protocol = json.loads((tmp_path / "run/protocol.json").read_text(encoding="utf-8"))
    identity = json.loads((tmp_path / "run/matches/run_identity.json").read_text(encoding="utf-8"))
    assert protocol["terran_formation_modes"] == ["roles"]
    assert identity["agent"]["settings"]["terran_formation_modes"] == ["roles"]
