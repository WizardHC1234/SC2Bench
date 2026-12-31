"""Initialization usage is separate from gameplay, but included in actual totals."""
import csv
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agents.react_agent import benchmark_report as report


def api_row(role, prompt=None, completion=None, cached=None, *, error=None):
    usage = {}
    if prompt is not None:
        usage["prompt_tokens"] = prompt
    if completion is not None:
        usage["completion_tokens"] = completion
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return {"role": role, "usage": usage, "error": error, "model_reported": "fixture"}


@pytest.fixture
def mixed_usage():
    valid_rows = [
        api_row("initialization", 100, 20, 40),
        api_row("initialization", 50, 0, error="retryable"),
        api_row("main", 1000, 30, 900),
        api_row("main", 1200, 40),
        api_row("main", error="no usage returned"),
        api_row("compaction", 200, 25, 0),
        api_row("evaluation", 10, 2, 0),
    ]
    failed_rows = [
        api_row("initialization", 70, 0, 20, error="interrupted"),
        api_row("main", 80, 0, 0, error="interrupted"),
    ]
    instances = {
        "valid": {"uuid": "valid", "pid": 101, "started": 150, "rows": valid_rows,
                  "events": [], "files": []},
        "failed": {"uuid": "failed", "pid": 102, "started": 150, "rows": failed_rows,
                   "events": [], "files": []},
        "orphan": {"uuid": "orphan", "pid": 103, "started": 150,
                   "rows": [api_row("initialization", 300, 60, 150)], "events": [], "files": []},
    }
    attempts = []
    for name, valid in (("valid", True), ("failed", False)):
        attempts.append({
            "attempt_id": name, "case_id": "macro", "seed": 1, "instance": name,
            "worker_pid": instances[name]["pid"], "pid_source": "worker_pid",
            "started": 100, "ended": 200, "evaluated_status": "completed" if valid else "interrupted",
            "valid_for_quota": valid, "counts_toward_quota": valid, "config_matches_plan": True,
            "game_seconds": 120, "decisions": 2, "outcome": "victory" if valid else "unfinished",
            "metrics": {"model_calls": [{"status": "ok", "role": "main"}] * 2} if valid else {},
            "assistant_messages": 2 if valid else 0, "config": {},
        })
    return attempts, instances, {("macro", 1): {}}


def test_retry_reasons_stay_visible_after_a_valid_result(mixed_usage):
    attempts, instances, expected = mixed_usage
    attempts[0]["end_reason"] = "game_ended"
    attempts[1]["end_reason"] = "tool_round_limit"
    result = report.group_report(attempts, instances, expected)
    assert result["failed_attempts_by_end_reason"] == {"tool_round_limit": 1}
    assert result["valid_games"] == 1 and result["win_rate"] == 1


def test_initialization_partition_includes_retries_without_double_counting(mixed_usage):
    attempts, instances, expected = mixed_usage
    raw = [row for item in instances.values() for row in item["rows"]]
    result = report.group_report(attempts, instances, expected, all_rows=raw)
    usage = result["all_attempt_usage"]
    assert {role: value["calls"] for role, value in usage.items()} == {
        "main": 4, "compaction": 1, "initialization": 4, "other": 1, "total": 10,
    }
    assert usage["total"]["tokens"]["input"] == {
        "known_sum": 3010, "known_calls": 9, "missing_calls": 1, "total_if_all_reported": None,
    }
    assert usage["total"]["tokens"]["output"]["known_sum"] == 177
    assert usage["total"]["tokens"]["cache_read"] == {
        "known_sum": 1110, "known_calls": 7, "missing_calls": 3, "total_if_all_reported": None,
    }
    assert usage["total"]["matched_cache_sample"] == {
        "calls": 7, "input_tokens": 1760, "cached_tokens": 1110, "hit_rate": 1110 / 1760,
    }
    partition = result["additive_request_partition"]
    assert {key: value for key, value in partition.items() if key != "note"} == {
        "successful_main": 2, "successful_summary": 1, "successful_initialization": 2,
        "successful_other": 1, "failed_provider_attempts": 4, "total": 10,
    }
    assert result["failed_game_attempt_usage"]["initialization"]["calls"] == 1
    assert result["valid_game_usage"]["known_mapped_usage"]["initialization"]["calls"] == 2
    avg = result["averages"]
    assert avg["initialization_requests_per_valid_game"] == 2
    assert avg["initialization_input_tokens_per_valid_game"] == 150
    assert avg["initialization_output_tokens_per_valid_game"] == 20
    assert avg["known_initialization_input_per_mapped_valid_game"] == 150
    assert avg["known_initialization_output_per_mapped_valid_game"] == 20
    assert avg["api_requests_per_valid_game"] == 7
    assert avg["input_tokens_per_valid_game"] is None
    assert avg["known_input_per_mapped_valid_game"] == 2560
    assert avg["known_output_per_mapped_valid_game"] == 117


def test_initialization_is_not_counted_as_gameplay_session_responses(mixed_usage):
    attempts, instances, _ = mixed_usage
    attempts[0].update(usage_mapping="unique_worker_pid_and_lifetime", mapping_candidates=["valid"])
    episode = report.episode_report(attempts[0], instances)
    alignment = episode["archive_main_response_alignment"]
    assert alignment["status"] == "matched"
    assert alignment["raw_successful_main_calls"] == alignment["archive_assistant_messages"] == 2
    assert episode["usage"]["initialization"]["successful_calls"] == 1


def test_missing_initialization_usage_and_unmapped_games_stay_unknown(mixed_usage):
    attempts, instances, expected = mixed_usage
    instances["valid"]["rows"].append(api_row("initialization", error="unreported failure"))
    group = report.group_report(attempts, instances, expected)
    avg = group["averages"]
    assert avg["initialization_requests_per_valid_game"] == 3
    assert avg["initialization_input_tokens_per_valid_game"] is None
    assert avg["initialization_output_tokens_per_valid_game"] is None
    assert avg["known_initialization_input_per_mapped_valid_game"] == 150
    attempts[0]["instance"] = None
    avg = report.group_report(attempts, instances, expected)["averages"]
    assert avg["initialization_requests_per_valid_game"] is None
    assert avg["initialization_input_tokens_per_valid_game"] is None
    assert avg["known_initialization_input_per_mapped_valid_game"] is None


def test_nonthinking_control_without_initialization_keeps_original_totals(mixed_usage):
    attempts, instances, expected = mixed_usage
    instances["valid"]["rows"] = [api_row("main", 200, 8, 100), api_row("compaction", 40, 4, 0)]
    group = report.group_report(attempts[:1], instances, expected)
    assert group["all_attempt_usage"]["initialization"]["calls"] == 0
    assert group["all_attempt_usage"]["other"]["calls"] == 0
    assert group["additive_request_partition"]["successful_initialization"] == 0
    assert group["averages"]["initialization_requests_per_valid_game"] == 0
    assert group["averages"]["initialization_input_tokens_per_valid_game"] == 0
    assert group["averages"]["input_tokens_per_valid_game"] == 240
    assert group["averages"]["output_tokens_per_valid_game"] == 12
    assert group["averages"]["main_requests_per_valid_game"] == 1
    assert group["averages"]["summary_attempts_per_valid_game"] == 1
    assert group["averages"]["api_requests_per_valid_game"] == 2


def test_report_files_include_initialization_but_exclude_orphans_from_case_means(tmp_path, monkeypatch, mixed_usage, capsys):
    attempts, instances, expected = mixed_usage
    audits = tmp_path / "audits"
    audits.mkdir()
    for item in instances.values():
        rows = [{"record_type": "event", "episode_instance": item["uuid"], "pid": item["pid"],
                 "event": "instance_started", "recorded_at": datetime.fromtimestamp(150, timezone.utc).isoformat()}]
        # Call indices are role-local, including initialization in the same UUID.
        counts = {}
        for call in item["rows"]:
            role = call["role"]
            counts[role] = counts.get(role, 0) + 1
            rows.append({**call, "record_type": "api_call", "episode_instance": item["uuid"],
                         "pid": item["pid"], "call_index": counts[role]})
        (audits / f"{item['uuid']}.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    settings = {"model": "fixture", "thinking": False, "pregame_strategy": True,
                "initialization": {"max_model_rounds": 200, "max_tool_calls": 200,
                                   "prompt_sha256": "1" * 64, "template_sha256": "2" * 64}}
    (tmp_path / "protocol.json").write_text(json.dumps(settings), encoding="utf-8")
    (tmp_path / "progress.json").write_text('{"status":"completed"}', encoding="utf-8")
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "read_attempts", lambda warnings: attempts)
    monkeypatch.setattr(report, "plan_and_classify", lambda rows: (
        SimpleNamespace(to_dict=lambda: {"suite_id": "fixture"}), expected,
        {"macro": {"opponent": "mediumhard", "enemy_style": "macro"}},
    ))
    assert report.main(["--record-dir", str(tmp_path), "--csv", "--debug-report"]) == 0
    saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "complete"
    assert saved["run_settings"]["thinking"] is False
    assert saved["run_settings"]["pregame_strategy"] is True
    assert saved["run_settings"]["initialization"] == settings["initialization"]
    assert saved["all_attempt_usage"]["total"]["tokens"]["input"]["known_sum"] == 3010
    assert saved["all_attempt_usage"]["total"]["tokens"]["output"]["known_sum"] == 177
    assert saved["unassigned_api_usage"]["initialization"]["calls"] == 1
    assert saved["main_response_alignment_mismatches"] == []
    assert all(saved["consistency_checks"].values())
    with (tmp_path / "report.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    row = rows[0]
    assert row["valid_initialization_calls"] == "2"
    assert row["all_attempt_initialization_calls"] == "3"
    assert row["initialization_input_tokens_known"] == row["initialization_input_tokens_complete"] == "150"
    assert row["initialization_output_tokens_known"] == "20"
    assert row["mean_initialization_requests_per_valid_game"] == "2.0"
    assert row["input_tokens_known"] == "2560"
    assert row["input_tokens_complete"] == row["cache_read_complete"] == ""
    assert row["all_attempt_input_known"] == "2710"
    assert row["all_attempt_output_known"] == "117"
    printed = json.loads(capsys.readouterr().out)
    assert printed["initialization_calls_all_attempts"] == 4


@pytest.mark.parametrize("shared", [False, True])
def test_run_policy_cost_is_counted_once_outside_games(tmp_path, monkeypatch, mixed_usage, capsys, shared):
    attempts, instances, _ = mixed_usage
    expected = {("macro", 1): {}, ("macro", 2): {}}
    instances.pop("orphan")
    for seed, attempt in enumerate(attempts, 1):
        attempt.update(seed=seed, valid_for_quota=True, counts_toward_quota=True,
                       evaluated_status="completed", outcome="victory", assistant_messages=1,
                       metrics={"model_calls": [{"status": "ok", "role": "main"}]})
        instances[attempt["instance"]]["rows"] = [api_row("main", 100, 10, 80)]
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "read_attempts", lambda warnings: attempts)
    monkeypatch.setattr(report, "read_instances", lambda warnings: instances)
    monkeypatch.setattr(report, "plan_and_classify", lambda rows: (
        SimpleNamespace(to_dict=lambda: {"suite_id": "fixture"}), expected,
        {"macro": {"opponent": "harder", "enemy_style": "macro"}},
    ))
    settings = {"initialization": {"scope": "run"} if shared else {"max_model_rounds": 200}}
    (tmp_path / "protocol.json").write_text(json.dumps(settings), encoding="utf-8")
    (tmp_path / "preflight.json").write_text(json.dumps(api_row("preflight", 7, 1)), encoding="utf-8")
    init = tmp_path / "initialization"
    init.mkdir()
    log = init / "model_calls.jsonl"
    with log.open("w", encoding="utf-8") as stream:
        for number, row in enumerate([api_row("initialization", 50, 0, error="retryable"),
                                      api_row("initialization", 300, 40, 150)], 1):
            row.pop("role")
            row.update(round=1, attempt=number, content="private policy" * 10_000)
            stream.write(json.dumps(row) + "\n")
    assert report.main(["--record-dir", str(tmp_path), "--debug-report"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["shared_initialization_calls"] == (2 if shared else 0)
    for filename in ("report.json", "analysis.json"):
        text = (tmp_path / filename).read_text(encoding="utf-8")
        assert "private policy" not in text
        saved = json.loads(text)
        assert saved["valid_games"] == 2
        assert saved["all_attempt_usage"]["total"]["calls"] == 2
        assert saved["averages"]["input_tokens_per_valid_game"] == 100
        assert saved["by_case"]["macro"]["all_attempt_usage"]["initialization"]["calls"] == 0
        assert saved["unassigned_api_usage"]["total"]["calls"] == 0
        assert not saved.get("unmapped_instances")
        total = saved["whole_experiment_usage_including_preflight"]
        assert total["calls"] == (5 if shared else 3)
        assert total["tokens"]["input"]["total_if_all_reported"] == (557 if shared else 207)
        assert total["tokens"]["output"]["total_if_all_reported"] == (61 if shared else 21)
        if shared:
            usage = saved["shared_initialization"]["usage"]
            assert usage["calls"] == 2 and usage["failed_calls"] == 1
            assert usage["tokens"]["input"]["known_sum"] == 350
            assert usage["tokens"]["cache_read"]["missing_calls"] == 1
        else:
            assert "shared_initialization" not in saved
