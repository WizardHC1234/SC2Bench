"""Unique critical paths for seed-free Suite loading and serial execution."""

import pytest

from tests.helpers.terran_baseline import DEFAULT_SUITE
from tests.helpers.drive import scripted_advance
from sc2bench_env.backends.fake import FakeBackend
from sc2bench_env.benchmark import BenchmarkRunner, BenchmarkSuite, Evaluator


def _advance_one_second(request):
    return scripted_advance(request, seconds=1)


def _seed_free_suite():
    data = BenchmarkSuite.load(DEFAULT_SUITE).to_dict()
    data.pop("game_seeds", None)
    return BenchmarkSuite.from_dict(data)


@pytest.mark.parametrize('cap', [4, 1])
@pytest.mark.parametrize('parallel', [1, 2])
def test_positive_decision_limit_runs_to_game_end_or_explicit_cap(tmp_path, cap, parallel):
    data = _seed_free_suite().to_dict()
    data['max_decisions'] = cap
    data['episode_defaults']['game_time_limit_seconds'] = 3
    suite = BenchmarkSuite.from_dict(data)
    batch = BenchmarkRunner(backend_factory=FakeBackend, record_dir=tmp_path).run(
        suite, lambda: _advance_one_second, max_parallel=parallel)
    assert batch['max_decisions'] == cap
    row, = batch['episodes']
    assert row['end_reason'] == ('time_limit' if cap == 4 else 'decision_limit')
    assert row['decision_count'] == (3 if cap == 4 else 1)


def test_suite_loads_deterministic_plan_without_seed_or_agent_policy():
    suite = _seed_free_suite()
    plan = suite.episode_plan()
    assert [(item["case_id"], item["repetition"]) for item in plan] == [
        ("kairos_tvt_mediumhard_macro", 1),
    ]
    assert all(item["config"].seed is None for item in plan)
    assert suite.max_decisions == 500
    data = suite.to_dict()
    data["episode_defaults"]["map_name"] = "changed"
    assert suite.episode_plan()[0]["config"].map_name == "KairosJunctionLE"
    assert BenchmarkSuite.from_dict(suite.to_dict()).sha256 == suite.sha256


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(repetitions=0),
    lambda d: d.update(max_decisions=True),
    lambda d: d["episode_defaults"].update(seed=123),
    lambda d: d["episode_defaults"].update(race="random"),
    lambda d: d["episode_defaults"].update(blocking_decisions="true"),
    lambda d: d["episode_defaults"].update(game_time_limit_seconds=float("nan")),
    lambda d: d["cases"][0]["episode"].update(opponent="not_an_opponent"),
    lambda d: d["cases"].append(d["cases"][0]),
    lambda d: d.update(cases=[]),
])
def test_invalid_suite_rejects_before_launch(mutation):
    data = _seed_free_suite().to_dict()
    mutation(data)
    with pytest.raises(ValueError):
        BenchmarkSuite.from_dict(data)


def test_loader_rejects_duplicate_json_keys(tmp_path):
    # File creation stays in pytest's isolated fixture; no actual game or API.
    path = tmp_path / "suite.json"
    path.write_text('{"schema_version":"1","schema_version":"1"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        BenchmarkSuite.load(path)


def test_overrides_change_actual_suite_fingerprint_and_do_not_mutate_original():
    suite = _seed_free_suite()
    changed = suite.with_overrides(repetitions=1, max_decisions=20,
                                   opponents=("mediumhard",))
    assert len(changed.episode_plan()) == 1 and changed.max_decisions == 20
    assert changed.sha256 != suite.sha256 and len(suite.episode_plan()) == 1
    with pytest.raises(ValueError):
        suite.with_overrides(opponents=("easy",))


def test_suite_runner_records_plan_versions_case_and_termination_categories(tmp_path):
    data = _seed_free_suite().to_dict()
    data["episode_defaults"]["game_time_limit_seconds"] = 1
    data["max_decisions"] = 5
    suite = BenchmarkSuite.from_dict(data)
    calls = []

    class VersionedFake(FakeBackend):
        def snapshot(self):
            snapshot = super().snapshot()
            snapshot.info["game_version"] = "test-only-version"
            return snapshot

    def create_agent():
        calls.append(object())
        return lambda request: scripted_advance(request, seconds=1)

    runner = BenchmarkRunner(backend_factory=VersionedFake, record_dir=tmp_path / "records")
    batch = runner.run(suite, create_agent, agent_metadata={"name": "test"})
    assert len(calls) == 1
    assert batch["suite"]["sha256"] == suite.sha256
    assert batch["suite"]["specification"] == suite.to_dict()
    assert len(batch["planned_configs"]) == 1 and batch["max_decisions"] == 5
    assert batch["platform_versions"]["python"]
    assert len(batch["platform_source_sha256"]) == 64
    assert batch["termination_counts"] == {"completed/time_limit": 1}
    assert batch["case_results"]["kairos_tvt_mediumhard_macro"]["aggregate"]["tie"] == 1
    assert batch["case_results"]["kairos_tvt_mediumhard_macro"]["termination_counts"] == {
        "completed/time_limit": 1}
    for row in batch["episodes"]:
        assert row["versions"]["python"] and len(row["platform_prompt_sha256"]) == 64
        assert row["runtime_versions"]["game_version"] == "test-only-version"
        assert row["config"]["seed"] is None
    assert batch["suite"]["sha256"] == suite.sha256
    with pytest.raises(ValueError, match="with_overrides"):
        runner.run(suite, create_agent, max_decisions=99)


def test_termination_summary_does_not_merge_timeout_agent_failure_and_defeat():
    rows = [{"status": "completed", "end_reason": "game_ended", "outcome": "defeat"},
            {"status": "completed", "end_reason": "time_limit", "outcome": "tie"},
            {"status": "interrupted", "end_reason": "agent_call_failed"},
            {"status": "failed", "end_reason": "backend_error"}]
    assert Evaluator.termination_counts(rows) == {
        "completed/game_ended": 1, "completed/time_limit": 1,
        "interrupted/agent_call_failed": 1, "failed/backend_error": 1}
