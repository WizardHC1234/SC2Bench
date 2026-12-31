"""Read-only sweep analysis; writes analysis.json and the parent report JSON/CSV.

Uses the runner's quota predicate, maps worker PID plus lifetime to a unique
per-episode UUID, and keeps all logged consumption separate from valid games.
No API requests, game launches, currency rates, or archive copies.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
REPO = next(path for path in Path(__file__).resolve().parents if (path / "pyproject.toml").is_file() and (path / "agents").is_dir())
sys.path[:0] = [str(REPO), str(REPO / "src")]
from agents.run_suite import episode_counts_for_quota
from sc2bench_env.benchmark import BenchmarkSuite, Evaluator
from sc2bench_env.recording.reader import parse_episode_text


def timestamp(value):
    if not value:
        return None
    value = re.sub(r"\.(\d+)(?=[+-]\d\d:\d\d$)", lambda m: "." + m[1][:6].ljust(6, "0"), value.replace("Z", "+00:00"))
    parsed = datetime.fromisoformat(value)
    return parsed.replace(tzinfo=timezone.utc).timestamp() if parsed.tzinfo is None else parsed.timestamp()


def json_file(path, warnings):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        warnings.append(f"Cannot read snapshot {path.relative_to(ROOT)}: {type(error).__name__}")
        return {}


def json_lines(path, warnings):
    """Stream records so a generation transcript need not fit in memory."""
    try:
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                except ValueError:
                    warnings.append(f"Incomplete/invalid JSON line {path.relative_to(ROOT)}:{number}")
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError as error:
        warnings.append(f"Cannot read {path.relative_to(ROOT)}: {type(error).__name__}")


def integer(value):
    return value if type(value) is int and value >= 0 else None


def first_integer(mapping, *names):
    for name in names:
        result = integer(mapping.get(name))
        if result is not None:
            return result
    return None


def tokens(row):
    usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    cached = first_integer(usage, "prompt_cache_hit_tokens", "cached_input_tokens")
    if cached is None:
        for key in ("prompt_tokens_details", "input_tokens_details"):
            details = usage.get(key)
            if isinstance(details, dict):
                cached = first_integer(details, "cached_tokens")
                if cached is not None:
                    break
    details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
    return {
        "input": first_integer(usage, "prompt_tokens", "input_tokens"),
        "output": first_integer(usage, "completion_tokens", "output_tokens"),
        "cache_read": cached,
        "cache_miss_reported": first_integer(usage, "prompt_cache_miss_tokens"),
        "reasoning": first_integer(details, "reasoning_tokens") if isinstance(details, dict) else None,
    }


def optional_total(values):
    known = [value for value in values if value is not None]
    return {"known_sum": sum(known), "known_calls": len(known), "missing_calls": len(values) - len(known),
            "total_if_all_reported": sum(known) if len(known) == len(values) else None}


def usage_summary(rows):
    values = [tokens(row) for row in rows]
    prompts = [value["input"] for value in values if value["input"] is not None]
    reasoning = [value["reasoning"] for value in values if value["reasoning"] is not None]
    cache_sample = [value for value in values if value["input"] is not None and value["cache_read"] is not None
                    and value["cache_read"] <= value["input"]]
    denominator = sum(value["input"] for value in cache_sample)
    return {
        "calls": len(rows), "successful_calls": sum(not row.get("error") for row in rows),
        "failed_calls": sum(bool(row.get("error")) for row in rows),
        "tokens": {key: optional_total([value[key] for value in values]) for key in ("input", "output", "cache_read", "cache_miss_reported")},
        "actual_prompt_tokens": {"reported_calls": len(prompts), "missing_calls": len(rows) - len(prompts),
                                 "mean": mean(prompts) if prompts else None, "median": median(prompts) if prompts else None,
                                 "max": max(prompts, default=None)},
        "thinking_returned": {"known_calls": len(reasoning), "explicit_zero_calls": sum(value == 0 for value in reasoning),
                              "nonzero_calls": sum(value > 0 for value in reasoning), "missing_calls": len(rows) - len(reasoning),
                              "reported_reasoning_tokens_sum": sum(reasoning)},
        "matched_cache_sample": {"calls": len(cache_sample), "input_tokens": denominator,
                                 "cached_tokens": sum(value["cache_read"] for value in cache_sample),
                                 "hit_rate": sum(value["cache_read"] for value in cache_sample) / denominator if denominator else None},
        "models_reported": dict(Counter(row.get("model_reported") or "unknown" for row in rows)),
    }


def by_role(rows):
    return {role: usage_summary(selected) for role, selected in (
        ("main", [row for row in rows if row.get("role") == "main"]),
        ("compaction", [row for row in rows if row.get("role") == "compaction"]),
        ("initialization", [row for row in rows if row.get("role") == "initialization"]),
        ("other", [row for row in rows if row.get("role") not in ("main", "compaction", "initialization")]),
        ("total", rows),
    )}


def compaction_summary(events):
    compactions = [event for event in events if event.get("event") == "compaction"]
    pairs = [{key: event.get(key) for key in (
        "event_index", "status", "reason", "decision_index", "game_time_seconds", "summary_call_attempted",
        "summary_attempt_index", "before_tokens", "after_tokens", "old_summary_version", "new_summary_version",
    )} for event in compactions]
    accepted = [event for event in compactions if event.get("status") == "completed"]
    return {"accepted": len(accepted), "rejected": sum(event.get("status") == "rejected" for event in compactions),
            "status_counts": dict(Counter(event.get("status") or "unknown" for event in compactions)),
            "reason_counts": dict(Counter(event.get("reason") or "none" for event in compactions)),
            "summary_api_attempts_audited": sum(event.get("summary_call_attempted") is True for event in compactions),
            "accepted_reference_before_tokens": [event.get("before_tokens") for event in accepted],
            "accepted_reference_after_tokens": [event.get("after_tokens") for event in accepted],
            "events": pairs,
            "token_count_note": "before/after are the harness reference counter, not necessarily the served tokenizer's billable prompt count."}


def read_instances(warnings):
    instances = {}
    identities = set()
    for path in sorted((ROOT / "audits").glob("*.jsonl")):
        uuid = path.stem
        item = instances.setdefault(uuid, {"uuid": uuid, "rows": [], "events": [], "requests": [], "files": [str(path)]})
        for row in json_lines(path, warnings):
            if row.get("episode_instance") != uuid:
                raise ValueError(f"UUID/file mismatch in {path.name}")
            kind = row.get("record_type")
            if kind == "api_call":
                identity = (uuid, row.get("role"), row.get("call_index"))
                if identity in identities:
                    raise ValueError(f"Duplicate provider-attempt identity: {identity}")
                identities.add(identity)
                item["rows"].append(row)
            elif kind == "event":
                item["events"].append(row)
            elif kind == "request":
                item["requests"].append(row)
    for item in instances.values():
        pids = {row.get("pid") for row in [*item["rows"], *item["events"]] if type(row.get("pid")) is int}
        item["pid"] = next(iter(pids)) if len(pids) == 1 else None
        if len(pids) > 1:
            warnings.append(f"UUID {item['uuid']} spans multiple PIDs; mapping disabled")
        starts = [timestamp(row.get("recorded_at")) for row in item["events"] if row.get("event") == "instance_started"]
        item["started"] = min((value for value in starts if value is not None), default=None)
        item["reference_requests_known"] = [integer(row.get("input_tokens_counted")) for row in item["requests"]]
    return instances


def read_attempts(warnings):
    attempts = {}
    serial_batches = []
    for path in sorted(ROOT.rglob("batch.json")):
        batch = json_file(path, warnings)
        policy = batch.get("execution_policy") or batch.get("execution") or {}
        coordinator = batch.get("coordinator_pid")
        serial_pid = (coordinator if policy.get("mode") == "serial"
                      and policy.get("process_per_episode") is False
                      and type(coordinator) is int and coordinator > 0 else None)
        if serial_pid is not None:
            serial_batches.append((path.parent.resolve(), path, serial_pid))
        for number, row in enumerate(batch.get("episodes", []), 1):
            directory = row.get("record_directory")
            key = str(Path(directory).resolve()) if directory else f"{path}#episode-{number}"
            worker = row.get("worker_pid")
            pid_source = "worker_pid" if worker is not None else None
            if worker is None and serial_pid is not None:
                worker, pid_source = serial_pid, "serial_coordinator_pid"
            if key in attempts and attempts[key].get("worker_pid") not in (None, worker):
                raise ValueError(f"Conflicting worker PID for record {key}")
            attempts[key] = {"attempt_id": key, "batch_file": str(path), "record_directory": directory,
                             "worker_pid": worker, "pid_source": pid_source, "indexed_status": row.get("status"),
                             "config": row.get("config") or {}, "indexed_end_reason": row.get("end_reason"),
                             "case_id": row.get("case_id"), "task_id": row.get("task_id"),
                             "repetition": row.get("repetition"), "attempt": row.get("attempt")}
    # Live serial games also need an explicit containing serial batch as evidence.
    for path in sorted(ROOT.rglob("episode.txt")):
        directory = path.parent.resolve()
        key = str(directory)
        if key not in attempts:
            owners = [row for row in serial_batches if directory.is_relative_to(row[0])]
            serial = owners[0] if len(owners) == 1 else None
            attempts[key] = {"attempt_id": key, "record_directory": str(directory),
                             "batch_file": str(serial[1]) if serial else None,
                             "worker_pid": serial[2] if serial else None,
                             "pid_source": "serial_coordinator_pid" if serial else None,
                             "indexed_status": None, "config": {}}
    for attempt in attempts.values():
        directory = Path(attempt["record_directory"]) if attempt["record_directory"] else None
        attempt.update(valid_for_quota=False, evaluated_status=attempt.get("indexed_status") or "incomplete",
                       outcome="unfinished", started=None, ended=None, metrics={}, assistant_messages=None)
        attempt["seed"] = attempt["config"].get("seed")
        if directory is None or not (directory / "episode.txt").exists():
            continue
        try:
            metadata, _, end = parse_episode_text((directory / "episode.txt").read_text(encoding="utf-8"))
            evaluated = Evaluator.evaluate_episode(directory)
            attempt.update(valid_for_quota=episode_counts_for_quota(directory),
                           evaluated_status=evaluated["status"], outcome=evaluated["outcome"],
                           end_reason=evaluated.get("end_reason"), config=evaluated.get("config") or attempt["config"],
                           game_seconds=evaluated.get("game_time_seconds"), decisions=evaluated.get("decision_count"),
                           started=timestamp(metadata.get("started_at")), ended=timestamp((end or {}).get("ended_at")))
            attempt["metrics"] = json_file(directory / "metrics.json", warnings)
            session = json_file(directory / "session.json", warnings)
            attempt["assistant_messages"] = sum(row.get("role") == "assistant" for row in session.get("messages", []))
        except (OSError, ValueError, TypeError, KeyError) as error:
            attempt["record_error"] = type(error).__name__
        attempt["seed"] = attempt["config"].get("seed")
    return list(attempts.values())


def associate(attempts, instances):
    for attempt in attempts:
        candidates = [item for item in instances.values() if type(attempt.get("worker_pid")) is int
                      and item["pid"] == attempt["worker_pid"]]
        # Serial games share a PID, so start/end evidence is mandatory for closed
        # records. A missing boundary must never merge several games by PID alone.
        serial = attempt.get("pid_source") == "serial_coordinator_pid"
        closed = attempt.get("evaluated_status") in {"completed", "failed", "interrupted"}
        if attempt.get("started") is None or (closed and attempt.get("ended") is None):
            candidates = []
        # PID reuse is permitted, but the instance must lie in this episode's lifetime.
        if attempt.get("started") is not None:
            candidates = [item for item in candidates if item["started"] is not None and item["started"] >= attempt["started"]
                          and (attempt.get("ended") is None or item["started"] <= attempt["ended"])]
        attempt["mapping_candidates"] = [item["uuid"] for item in candidates]
        attempt["instance"] = candidates[0]["uuid"] if len(candidates) == 1 else None
        attempt["usage_mapping"] = (("unique_serial_coordinator_pid_and_lifetime" if serial else "unique_worker_pid_and_lifetime")
                                    if len(candidates) == 1 else "unknown_or_pending")
    claims = Counter(attempt["instance"] for attempt in attempts if attempt["instance"] is not None)
    for attempt in attempts:
        if attempt["instance"] is not None and claims[attempt["instance"]] > 1:
            attempt.update(instance=None, usage_mapping="ambiguous_instance_claimed_by_multiple_records")


def episode_report(attempt, instances):
    item = instances.get(attempt["instance"])
    result = {key: attempt.get(key) for key in ("attempt_id", "case_id", "task_id", "repetition", "attempt", "seed", "config", "config_matches_plan", "counts_toward_quota", "record_directory", "batch_file", "worker_pid", "pid_source", "indexed_status",
              "evaluated_status", "valid_for_quota", "outcome", "end_reason", "game_seconds", "decisions", "record_error",
              "usage_mapping", "mapping_candidates")}
    result["episode_instance"] = attempt["instance"]
    result["usage"] = by_role(item["rows"]) if item else None
    result["compactions"] = compaction_summary(item["events"]) if item else None
    main_ok = sum(row.get("role") == "main" and not row.get("error") for row in item["rows"]) if item else None
    metrics_ok = sum(row.get("status") == "ok" and row.get("role", "main") == "main"
                     for row in attempt["metrics"].get("model_calls", []))
    closed = attempt["evaluated_status"] in ("completed", "failed", "interrupted")
    result["archive_main_response_alignment"] = {
        "status": "unknown" if item is None else "pending" if not closed else "matched" if main_ok == metrics_ok == attempt["assistant_messages"] else "mismatch",
        "raw_successful_main_calls": main_ok, "metrics_successful_main_calls": metrics_ok,
        "archive_assistant_messages": attempt["assistant_messages"],
        "note": "Running snapshots may lag; compaction and initialization responses are separate from the gameplay session.",
    }
    result["source_files"] = item["files"] if item else []
    return result



def plan_and_classify(attempts):
    suite = BenchmarkSuite.load(ROOT / "suite.json")
    plan = suite.episode_plan()
    expected = {(row["case_id"], row["config"].seed): row["config"].to_dict() for row in plan}
    if len(expected) != len(plan):
        raise ValueError("Suite contains duplicate (case_id, seed) identities")
    cases = {row["case_id"]: {**suite.to_dict()["episode_defaults"], **row["episode"]}
             for row in suite.to_dict()["cases"]}
    for attempt in attempts:
        config = attempt.get("config") or {}
        case_id = attempt.get("case_id")
        if case_id not in cases:
            candidates = [name for name, fields in cases.items()
                          if all(config.get(key) == value for key, value in fields.items())]
            case_id = candidates[0] if len(candidates) == 1 else None
        attempt["case_id"] = case_id
        identity = (case_id, attempt.get("seed"))
        target = expected.get(identity)
        matches = target is not None and all(config.get(key) == value for key, value in target.items())
        attempt["config_matches_plan"] = matches
        attempt["counts_toward_quota"] = bool(attempt["valid_for_quota"] and matches)
    return suite, expected, cases


def identity_dict(identity):
    return {"case_id": identity[0], "seed": identity[1]}


def selected_rows(attempts, instances):
    ids = {attempt["instance"] for attempt in attempts if attempt.get("instance") is not None}
    return [row for uuid in ids for row in instances[uuid]["rows"]]


def group_report(attempts, instances, expected, *, all_rows=None):
    valid = [attempt for attempt in attempts if attempt["counts_toward_quota"]]
    counts = Counter((attempt["case_id"], attempt["seed"]) for attempt in valid)
    missing = sorted(set(expected) - set(counts), key=lambda key: (str(key[0]), key[1]))
    duplicates = [{**identity_dict(key), "records": count} for key, count in counts.items() if count > 1]
    ids = {attempt["instance"] for attempt in valid if attempt.get("instance") is not None}
    mapped = [attempt for attempt in valid if attempt.get("instance") is not None]
    rows = selected_rows(valid, instances)
    failed_attempts = [attempt for attempt in attempts if not attempt["valid_for_quota"]
                       and attempt["evaluated_status"] in ("failed", "interrupted")]
    raw = selected_rows(attempts, instances) if all_rows is None else all_rows
    successful_requests = by_role([row for row in raw if not row.get("error")])
    failed_requests = by_role([row for row in raw if row.get("error")])
    usage = by_role(rows)
    summary = compaction_summary([event for uuid in ids for event in instances[uuid]["events"]])
    totals = usage["total"]["tokens"]
    all_valid_mapped = len(mapped) == len(valid)
    complete_values = {key: totals[key]["total_if_all_reported"] if all_valid_mapped else None
                       for key in ("input", "output")}
    initialization_tokens = usage["initialization"]["tokens"]
    initialization_complete = {
        key: initialization_tokens[key]["total_if_all_reported"] if all_valid_mapped else None
        for key in ("input", "output")
    }
    seconds = sum(attempt.get("game_seconds") or 0 for attempt in valid)
    mapped_seconds = sum(attempt.get("game_seconds") or 0 for attempt in mapped)
    n = len(valid)
    outcomes = Counter(attempt["outcome"] for attempt in valid)
    averages = {
        "input_tokens_per_valid_game": complete_values["input"] / n if n and complete_values["input"] is not None else None,
        "output_tokens_per_valid_game": complete_values["output"] / n if n and complete_values["output"] is not None else None,
        "api_requests_per_valid_game": usage["total"]["calls"] / n if n and all_valid_mapped else None,
        "main_requests_per_valid_game": usage["main"]["calls"] / n if n and all_valid_mapped else None,
        "summary_attempts_per_valid_game": usage["compaction"]["calls"] / n if n and all_valid_mapped else None,
        "initialization_requests_per_valid_game": usage["initialization"]["calls"] / n if n and all_valid_mapped else None,
        "initialization_input_tokens_per_valid_game": initialization_complete["input"] / n if n and initialization_complete["input"] is not None else None,
        "initialization_output_tokens_per_valid_game": initialization_complete["output"] / n if n and initialization_complete["output"] is not None else None,
        "accepted_compactions_per_valid_game": summary["accepted"] / n if n and all_valid_mapped else None,
        "rejected_compactions_per_valid_game": summary["rejected"] / n if n and all_valid_mapped else None,
        "input_tokens_per_game_minute": complete_values["input"] / (seconds / 60) if seconds and complete_values["input"] is not None else None,
        "output_tokens_per_game_minute": complete_values["output"] / (seconds / 60) if seconds and complete_values["output"] is not None else None,
        "known_input_per_mapped_valid_game": totals["input"]["known_sum"] / len(mapped) if mapped else None,
        "known_output_per_mapped_valid_game": totals["output"]["known_sum"] / len(mapped) if mapped else None,
        "known_initialization_input_per_mapped_valid_game": initialization_tokens["input"]["known_sum"] / len(mapped) if mapped else None,
        "known_initialization_output_per_mapped_valid_game": initialization_tokens["output"]["known_sum"] / len(mapped) if mapped else None,
        "known_input_per_mapped_game_minute": totals["input"]["known_sum"] / (mapped_seconds / 60) if mapped_seconds else None,
        "known_output_per_mapped_game_minute": totals["output"]["known_sum"] / (mapped_seconds / 60) if mapped_seconds else None,
        "known_values_note": "Known-token ratios exclude missing usage and are lower bounds if any callback lacks usage; their denominator is mapped valid games only.",
    }
    return {
        "expected_games": len(expected), "valid_games": n, "unique_valid_identities": len(counts),
        "missing_identities": [identity_dict(key) for key in missing], "duplicate_valid_identities": duplicates,
        "outcome_counts": dict(outcomes), "win_rate": outcomes["victory"] / n if n else None,
        "attempts": len(attempts), "attempts_by_status": dict(Counter(a["evaluated_status"] for a in attempts)),
        "failed_attempts_by_end_reason": dict(Counter(
            a.get("end_reason") or a.get("indexed_end_reason") or "unknown" for a in failed_attempts
        )),
        "total_valid_game_seconds": seconds,
        "mean_valid_game_seconds": mean(a["game_seconds"] for a in valid) if valid else None,
        "mean_valid_decisions": mean(a["decisions"] for a in valid) if valid else None,
        "all_attempt_usage": by_role(raw),
        "successful_api_request_usage": successful_requests,
        "failed_api_request_usage": failed_requests,
        "additive_request_partition": {
            "successful_main": successful_requests["main"]["calls"],
            "successful_summary": successful_requests["compaction"]["calls"],
            "successful_initialization": successful_requests["initialization"]["calls"],
            "successful_other": successful_requests["other"]["calls"],
            "failed_provider_attempts": failed_requests["total"]["calls"],
            "total": len(raw),
            "note": "These five components add to total. Failed requests are already included in all_attempt_usage per-role counts; do not add that subset twice.",
        },
        "failed_game_attempt_usage": by_role(selected_rows(failed_attempts, instances)),
        "valid_game_usage": {"mapped_valid_games": len(mapped), "valid_games_with_unknown_usage": n - len(mapped),
                             "known_mapped_usage": usage},
        "valid_game_compactions": summary,
        "averages": averages,
    }


def csv_row(case_id, fields, group):
    usage = group["valid_game_usage"]["known_mapped_usage"]
    all_usage = group["all_attempt_usage"]
    avg = group["averages"]
    tokens = usage["total"]["tokens"]
    initialization_tokens = usage["initialization"]["tokens"]
    outcomes = group["outcome_counts"]
    compactions = group["valid_game_compactions"]
    return {
        "case_id": case_id, "difficulty": fields.get("opponent"), "style": fields.get("enemy_style"),
        "expected_games": group["expected_games"], "valid_games": group["valid_games"],
        "unique_valid_identities": group["unique_valid_identities"],
        "victories": outcomes.get("victory", 0), "defeats": outcomes.get("defeat", 0), "ties": outcomes.get("tie", 0),
        "win_rate": group["win_rate"], "attempts": group["attempts"],
        "mean_game_seconds": group["mean_valid_game_seconds"], "mean_decisions": group["mean_valid_decisions"],
        "mapped_valid_games": group["valid_game_usage"]["mapped_valid_games"],
        "valid_games_unknown_usage": group["valid_game_usage"]["valid_games_with_unknown_usage"],
        "valid_main_calls": usage["main"]["calls"], "valid_summary_calls": usage["compaction"]["calls"],
        "valid_initialization_calls": usage["initialization"]["calls"],
        "valid_total_calls": usage["total"]["calls"], "valid_failed_api_calls": usage["total"]["failed_calls"],
        "initialization_input_tokens_known": initialization_tokens["input"]["known_sum"],
        "initialization_input_tokens_complete": initialization_tokens["input"]["total_if_all_reported"],
        "initialization_input_missing_usage_calls": initialization_tokens["input"]["missing_calls"],
        "initialization_output_tokens_known": initialization_tokens["output"]["known_sum"],
        "initialization_output_tokens_complete": initialization_tokens["output"]["total_if_all_reported"],
        "initialization_output_missing_usage_calls": initialization_tokens["output"]["missing_calls"],
        "input_tokens_known": tokens["input"]["known_sum"], "input_tokens_complete": tokens["input"]["total_if_all_reported"],
        "input_missing_usage_calls": tokens["input"]["missing_calls"],
        "output_tokens_known": tokens["output"]["known_sum"], "output_tokens_complete": tokens["output"]["total_if_all_reported"],
        "output_missing_usage_calls": tokens["output"]["missing_calls"],
        "cache_read_known": tokens["cache_read"]["known_sum"], "cache_read_complete": tokens["cache_read"]["total_if_all_reported"],
        "cache_missing_calls": tokens["cache_read"]["missing_calls"],
        "mean_input_per_valid_game": avg["input_tokens_per_valid_game"],
        "mean_output_per_valid_game": avg["output_tokens_per_valid_game"],
        "mean_api_requests_per_valid_game": avg["api_requests_per_valid_game"],
        "mean_initialization_requests_per_valid_game": avg["initialization_requests_per_valid_game"],
        "mean_initialization_input_per_valid_game": avg["initialization_input_tokens_per_valid_game"],
        "mean_initialization_output_per_valid_game": avg["initialization_output_tokens_per_valid_game"],
        "mean_input_per_game_minute": avg["input_tokens_per_game_minute"],
        "mean_output_per_game_minute": avg["output_tokens_per_game_minute"],
        "known_input_per_mapped_valid_game": avg["known_input_per_mapped_valid_game"],
        "known_output_per_mapped_valid_game": avg["known_output_per_mapped_valid_game"],
        "summary_accepted": compactions["accepted"], "summary_rejected": compactions["rejected"],
        "all_attempt_calls": all_usage["total"]["calls"],
        "all_attempt_initialization_calls": all_usage["initialization"]["calls"],
        "all_attempt_input_known": all_usage["total"]["tokens"]["input"]["known_sum"],
        "all_attempt_output_known": all_usage["total"]["tokens"]["output"]["known_sum"],
        "all_attempt_failed_api_calls": all_usage["total"]["failed_calls"],
        "missing_seeds": ",".join(str(row["seed"]) for row in group["missing_identities"]),
        "duplicate_seeds": ",".join(str(row["seed"]) for row in group["duplicate_valid_identities"]),
    }


def atomic_json(path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def trim_details(value):
    """Raw evidence lives in audits; avoid embedding it repeatedly in summaries."""
    if isinstance(value, dict):
        return {key: trim_details(item) for key, item in value.items()
                if key not in {"events", "accepted_reference_before_tokens", "accepted_reference_after_tokens"}}
    if isinstance(value, list):
        return [trim_details(item) for item in value]
    return value


def main(argv=None):
    global ROOT
    parser = argparse.ArgumentParser(description="Aggregate this retained-history comparison arm offline; no model or game calls.")
    parser.add_argument("--record-dir", type=Path, required=True)
    parser.add_argument("--debug-report", action="store_true", help="Also export detailed per-episode analysis.json")
    parser.add_argument("--csv", action="store_true", help="Also export report.csv")
    args = parser.parse_args(argv)
    ROOT = args.record_dir.resolve()
    warnings = []
    report = {
        "schema_version": "1", "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "status": "running", "warnings": warnings,
        "costing": {"currency_pricing_applied": False, "self_hosted_gpu_cost": "not measured/priced"},
        "scope": "Cumulative actual returned API usage, including repeated input, initialization, all summary attempts and logged failed requests; not final transcript length counted once. In-flight callbacks are not yet recorded.",
        "quota_method": "Natural completed game_ended/time_limit via existing Evaluator/quota predicate, matching the suite config and unique (case_id, seed).",
        "mapping_method": "Positive worker PID and unique UUID whose instance_started is within the episode lifetime. Parallel coordinator PID is never a fallback; not-yet-indexed live workers stay unknown. Explicit serial mode retains the existing coordinator/lifetime path.",
        "cache_method": "Missing cache fields stay unknown, including CSV blank complete totals. Hit rate uses only the same prompt/cache-known sample; no price is applied.",
        "averages_method": "Valid-game token averages require all valid games mapped and all callback usage reported; otherwise complete means are null and separately labelled known mapped ratios are provided. Valid-game consumption includes failed API retries within those games.",
        "cell_usage_scope": "Case/difficulty/style all-attempt usage contains mapped attempts attributable to those cases. Unmapped live or orphan UUIDs are included in global all-attempt usage only until attributable.",
        "context_validation": "Successful main response counts are aligned to gameplay metrics/session; initialization and summary responses are excluded from that alignment. No repeated prefix encoding or semantic summary grading is performed by this usage aggregation.",
    }
    try:
        runstate = json_file(ROOT / "progress.json", warnings)
        protocol = json_file(ROOT / "protocol.json", warnings)
        report["runner_status"] = runstate.get("status", "awaiting_start")
        report["run_settings"] = {key: protocol.get(key) for key in (
            "backend", "skill", "suite_sha256", "agent_source_sha256", "terran_formation_modes",
            "model", "temperature", "thinking", "reasoning_effort", "direct_http", "trigger_tokens", "reference_counter",
            "keep_recent_completed_decisions", "summary_max_output_tokens",
            "max_parallel", "game_time_limit_seconds", "source_commit", "pregame_strategy", "initialization",
            "strategic_guidance", "strategic_guidance_sha256",
        )}
        instances = read_instances(warnings)
        attempts = read_attempts(warnings)
        suite, expected, cases = plan_and_classify(attempts)
        associate(attempts, instances)
        all_rows = [row for item in instances.values() for row in item["rows"]]
        preflight = json_file(ROOT / "preflight.json", warnings)
        preflight_rows = [{"role": "preflight", "usage": preflight.get("usage"),
                           "error": preflight.get("error"), "model_reported": preflight.get("model")}]
        if not preflight:
            preflight_rows = []
        report["preflight"] = {
            "source": "preflight.json", "excluded_from_game_totals_and_averages": True,
            "usage": usage_summary(preflight_rows),
        }
        shared_rows = []
        initialization = protocol.get("initialization")
        if isinstance(initialization, dict) and initialization.get("scope") == "run":
            source = "initialization/model_calls.jsonl"
            # One record per provider attempt, including retries. Keep no
            # generated strategy text, reasoning or tool output in the report.
            shared_rows = [{"usage": row.get("usage"), "error": bool(row.get("error")),
                            "model_reported": row.get("model_reported")}
                           for row in json_lines(ROOT / source, warnings)]
            report["shared_initialization"] = {
                "source": source, "excluded_from_game_totals_and_averages": True,
                "usage": usage_summary(shared_rows),
            }
        report["whole_experiment_usage_including_preflight"] = usage_summary(all_rows + shared_rows + preflight_rows)
        overall = group_report(attempts, instances, expected, all_rows=all_rows)
        valid = [a for a in attempts if a["counts_toward_quota"]]
        assigned = {a["instance"] for a in attempts if a.get("instance") is not None}
        unexpected = [a for a in attempts if a["valid_for_quota"] and not a["config_matches_plan"]]
        by_case = {case_id: {"config": fields, **group_report([a for a in attempts if a["case_id"] == case_id], instances,
                   {key: cfg for key, cfg in expected.items() if key[0] == case_id})} for case_id, fields in cases.items()}
        by_difficulty = {}
        by_style = {}
        for field, destination in (("opponent", by_difficulty), ("enemy_style", by_style)):
            values = list(dict.fromkeys(fields[field] for fields in cases.values()))
            for value in values:
                ids = {key for key, fields in cases.items() if fields[field] == value}
                destination[value] = group_report([a for a in attempts if a["case_id"] in ids], instances,
                    {key: cfg for key, cfg in expected.items() if key[0] in ids})
        episodes = [episode_report(a, instances) for a in sorted(attempts, key=lambda a: (str(a.get("case_id")), str(a.get("seed")), a["attempt_id"]))]
        mismatches = [row["attempt_id"] for row in episodes if row["valid_for_quota"] and row["archive_main_response_alignment"]["status"] == "mismatch"]
        unmapped = [{"episode_instance": uuid, "pid": item["pid"], "source_files": item["files"], "usage": by_role(item["rows"])}
                    for uuid, item in instances.items() if uuid not in assigned]
        report.update(overall)
        report.update(suite_id=suite.to_dict()["suite_id"], planned_cases=len(cases),
            expected_identities=[identity_dict(key) for key in expected],
            indexed_or_discovered_attempts=len(attempts), recorded_uuid_instances=len(instances),
            by_case=by_case, by_difficulty=by_difficulty, by_style=by_style,
            episodes=episodes, unmapped_instances=unmapped,
            unassigned_api_usage=by_role([row for uuid, item in instances.items() if uuid not in assigned for row in item["rows"]]),
            all_attempt_compactions=compaction_summary([event for item in instances.values() for event in item["events"]]),
            unexpected_valid_game_records=[a["attempt_id"] for a in unexpected],
            main_response_alignment_mismatches=mismatches)
        report["consistency_checks"] = {
            "per_case_valid_games_sum_matches_global": sum(g["valid_games"] for g in by_case.values()) == overall["valid_games"],
            "per_case_unique_identities_sum_matches_global": sum(g["unique_valid_identities"] for g in by_case.values()) == overall["unique_valid_identities"],
            "assigned_and_unassigned_request_counts_match_global":
                len(selected_rows(attempts, instances)) + report["unassigned_api_usage"]["total"]["calls"] == len(all_rows),
            "successful_and_failed_request_counts_match_global":
                report["successful_api_request_usage"]["total"]["calls"] + report["failed_api_request_usage"]["total"]["calls"] == len(all_rows),
            "all_planned_identities_present": not overall["missing_identities"],
            "all_valid_games_have_unique_usage_mapping": overall["valid_game_usage"]["valid_games_with_unknown_usage"] == 0,
            "no_duplicate_valid_identity": not overall["duplicate_valid_identities"],
            "no_unexpected_valid_game_config": not unexpected,
            "no_completed_main_response_alignment_mismatch": not mismatches,
        }
        if overall["duplicate_valid_identities"] or unexpected or mismatches:
            report["status"] = "needs_review"
        elif not overall["missing_identities"] and overall["valid_games"] == len(expected):
            report["status"] = "complete" if overall["valid_game_usage"]["valid_games_with_unknown_usage"] == 0 else "complete_games_usage_incomplete"
        else:
            report["status"] = "incomplete" if report["runner_status"] in ("failed", "interrupted", "completed") else "running"
        report["record_state"] = "awaiting_records" if not attempts and not instances else "quota_complete" if not overall["missing_identities"] else "quota_incomplete"
        concise = {key: value for key, value in report.items() if key not in ("episodes", "expected_identities", "unmapped_instances")}
        if args.debug_report:
            atomic_json(ROOT / "analysis.json", report)
        atomic_json(ROOT / "report.json", trim_details(concise))
        if args.csv:
            rows = [csv_row(case_id, fields, by_case[case_id]) for case_id, fields in cases.items()]
            target = ROOT / "report.csv"
            temp = target.with_suffix(".csv.tmp")
            with temp.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temp.replace(target)
    except (OSError, ValueError, TypeError, KeyError) as error:
        report.update(status="error", error=f"{type(error).__name__}: {error}")
        if args.debug_report:
            atomic_json(ROOT / "analysis.json", report)
        atomic_json(ROOT / "report.json", report)
    print(json.dumps({"status": report["status"], "valid_games": report.get("valid_games", 0),
        "expected_games": report.get("expected_games"), "outcomes": report.get("outcome_counts", {}),
        "missing_identities": len(report.get("missing_identities", [])),
        "duplicate_identities": len(report.get("duplicate_valid_identities", [])),
        "main_calls_all_attempts": report.get("all_attempt_usage", {}).get("main", {}).get("calls", 0),
        "summary_calls_all_attempts": report.get("all_attempt_usage", {}).get("compaction", {}).get("calls", 0),
        "initialization_calls_all_attempts": report.get("all_attempt_usage", {}).get("initialization", {}).get("calls", 0),
        "shared_initialization_calls": report.get("shared_initialization", {}).get("usage", {}).get("calls", 0),
        "failed_api_calls_all_attempts": report.get("all_attempt_usage", {}).get("total", {}).get("failed_calls", 0),
        "unmapped_instances": len(report.get("unmapped_instances", [])), "warnings": len(warnings), "error": report.get("error")}))
    return 1 if report["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
