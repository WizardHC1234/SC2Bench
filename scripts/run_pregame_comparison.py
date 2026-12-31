"""Run matched baseline and pregame-strategy suites sequentially.

Each child uses the existing benchmark rolling queue, quotas and disk-based
resume. Run this coordinator under nohup/tmux for an unattended server run.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.llm_agent.config import DEFAULT_MODEL, DEFAULT_TEMPERATURE
from agents.react_agent.benchmark import atomic_json, coordinator_lock
from agents.react_agent.benchmark_runtime import DEFAULT_PREGAME_MODEL, reasoning_options
from agents.react_agent.prompts import add_guidance_argument, guidance_settings
from agents.react_agent.token_counting import DEFAULT_TRIGGER_TOKENS, reference_counter_info
from agents.run_suite import agent_fingerprint, load_model
from sc2bench_env.benchmark import BenchmarkSuite
from sc2bench_env.recording.trajectory import source_fingerprints


def now():
    return datetime.now(timezone.utc).isoformat()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--record-dir", type=Path, required=True)
    result.add_argument("--config", type=Path, default=ROOT / "agents/config.json")
    result.add_argument("--model-key", default=DEFAULT_MODEL)
    result.add_argument("--pregame-model-key", default=DEFAULT_PREGAME_MODEL)
    result.add_argument("--suite", type=Path, default=ROOT / "benchmarks/kairos_tvt_200.json")
    result.add_argument("--tokenizer-dir", help=argparse.SUPPRESS)
    result.add_argument("--max-parallel", type=int, default=10)
    result.add_argument("--max-attempts-per-task", type=int, default=10)
    result.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    result.add_argument("--trigger-tokens", type=int, default=DEFAULT_TRIGGER_TOKENS)
    add_guidance_argument(result)
    result.add_argument("--keep-recent-decisions", type=int, default=4)
    result.add_argument("--summary-max-tokens", type=int, default=1600)
    result.add_argument("--max-tool-rounds", type=int, default=200)
    result.add_argument("--api-timeout", type=float, default=600)
    result.add_argument("--api-attempts", type=int, default=5)
    result.add_argument("--backend", choices=["sharpy", "fake"], default="sharpy")
    result.add_argument("--direct-http", action="store_true")
    result.add_argument("--debug-requests", action="store_true")
    result.add_argument("--dry-run", action="store_true")
    return result


def child_command(args, record_dir, *, pregame):
    """Share every setting; only the strategy condition differs between groups."""
    command = [sys.executable, "-m", "agents.react_agent.benchmark"]
    for flag, value in (
        ("config", args.config.resolve()), ("model-key", args.model_key),
        ("suite", args.suite.resolve()), ("record-dir", Path(record_dir).resolve()),
        ("max-parallel", args.max_parallel), ("max-attempts-per-task", args.max_attempts_per_task),
        ("temperature", args.temperature), ("trigger-tokens", args.trigger_tokens),
        ("keep-recent-decisions", args.keep_recent_decisions),
        ("summary-max-tokens", args.summary_max_tokens), ("max-tool-rounds", args.max_tool_rounds),
        ("api-timeout", args.api_timeout), ("api-attempts", args.api_attempts), ("backend", args.backend),
    ):
        command.extend(["--" + flag, str(value)])
    command.append("--debug-logs")
    if args.direct_http:
        command.append("--direct-http")
    if args.debug_requests:
        command.append("--debug-requests")
    command.append("--strategic-guidance" if args.strategic_guidance else "--no-strategic-guidance")
    if pregame:
        command.extend(["--pregame-model-key", args.pregame_model_key, "--pregame-strategy"])
    return command


def source_commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def code_fingerprints(*, strategic_guidance):
    """Capture relevant file contents, including edits not reflected in HEAD."""
    from agents.react_agent.initialization import metadata
    files = [Path(__file__), ROOT / "agents/run_suite.py", ROOT / "agents/llm_agent/config.py"]
    return {"platform_and_executor": source_fingerprints(),
            "agent": agent_fingerprint("agents.react_agent.compacting_agent.CompactingReActAgent"),
            "initialization": metadata(strategic_guidance=strategic_guidance),
            "entrypoints": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}


def model_identity(model):
    """Compare provider settings without recording credentials or endpoint text."""
    return {"model_name": model["model_name"],
            "api_url_sha256": hashlib.sha256(model["api_url"].encode()).hexdigest(),
            "is_reasoning": bool(model.get("is_reasoning", False)),
            "reasoning_effort": model.get("reasoning_effort")}


def validate_stage_inputs(args, state):
    if source_commit() != state["source_commit"]:
        raise RuntimeError("Source commit changed after the comparison was prepared")
    if code_fingerprints(strategic_guidance=args.strategic_guidance) != state["code_fingerprints"]:
        raise RuntimeError("Source files changed after the comparison was prepared")
    if model_identity(load_model(args.config, args.model_key)) != state["settings"]["model_configuration"]:
        raise RuntimeError("Selected model configuration changed after the comparison was prepared")
    if model_identity(load_model(args.config, args.pregame_model_key)) != state["settings"]["pregame_model_configuration"]:
        raise RuntimeError("Pre-game model configuration changed after the comparison was prepared")
    if BenchmarkSuite.load(args.suite).sha256 != state["settings"]["suite_sha256"]:
        raise RuntimeError("Benchmark suite changed after the comparison was prepared")


def completed_progress(directory, expected):
    path = Path(directory) / "progress.json"
    if not path.exists():
        return False
    progress = json.loads(path.read_text(encoding="utf-8"))
    return (progress.get("status") == "completed"
            and progress.get("valid_games") == expected
            and progress.get("expected_valid_games") == expected)


def stop_child(child):
    if child.poll() is not None:
        return
    # Let the benchmark's own interrupt cleanup stop its workers and SC2.
    child.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
    try:
        child.wait(timeout=120)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def interrupt(signum, frame):
    """Let SIGTERM use the same child cleanup path as Ctrl+C."""
    raise KeyboardInterrupt


def run(args, suite, model, planner):
    root = args.record_dir.resolve()
    digest = hashlib.sha256(str(root).encode()).hexdigest()[:10]
    log_dir = ROOT / "temp" / "pregame_comparison" / f"{root.name}_{digest}"
    expected = len(suite.episode_plan())
    settings = {
        "suite": str(args.suite.resolve()), "suite_sha256": suite.sha256,
        "expected_valid_games_per_group": expected, "total_expected_valid_games": 2 * expected,
        "config": str(args.config.resolve()), "model_key": args.model_key, "model": model["model_name"],
        "model_configuration": model_identity(model),
        "pregame_model_key": args.pregame_model_key, "pregame_model_configuration": model_identity(planner),
        "service_url_sha256": hashlib.sha256(model["api_url"].encode()).hexdigest(),
        "temperature": args.temperature, "thinking": False,
        **guidance_settings(args.strategic_guidance),
        "max_parallel": args.max_parallel, "groups_run_sequentially": True,
        "trigger_tokens": args.trigger_tokens, "keep_recent_decisions": args.keep_recent_decisions,
        "summary_max_tokens": args.summary_max_tokens, "max_tool_rounds": args.max_tool_rounds,
        "api_timeout": args.api_timeout, "api_attempts": args.api_attempts,
        "max_attempts_per_task": args.max_attempts_per_task, "max_decisions": suite.max_decisions,
        "reference_counter": reference_counter_info(), "backend": args.backend,
        "direct_http": args.direct_http, "debug_requests": args.debug_requests, "debug_logs": True,
    }
    stages = [{"name": name, "pregame_strategy": pregame, "status": "pending", "attempts": [],
               "record_dir": str(root / name),
               "command": child_command(args, root / name, pregame=pregame)}
              for name, pregame in [("baseline", False), ("pregame_strategy", True)]]
    state = {"schema_version": "1", "created_at": now(), "source_commit": source_commit(),
             "code_fingerprints": code_fingerprints(strategic_guidance=args.strategic_guidance),
             "settings": settings, "console_log_directory": str(log_dir), "stages": stages}
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return 0
    if root == log_dir or root in log_dir.parents:
        raise ValueError("Console logs must be outside the experiment record directory")
    root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest = root / "comparison.json"

    def message(text):
        line = f"{now()} {text}"
        print(line, flush=True)
        with (log_dir / "controller.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def save():
        state["updated_at"] = now()
        atomic_json(manifest, state)

    with coordinator_lock(root / "comparison.lock"):
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if (previous.get("settings") != settings or previous.get("source_commit") != state["source_commit"]
                    or previous.get("code_fingerprints") != state["code_fingerprints"]):
                raise ValueError("Existing comparison uses different settings or source commit; use a new record directory")
            if [{key: stage.get(key) for key in ("name", "record_dir", "command", "pregame_strategy")}
                    for stage in previous.get("stages", [])] != [
                    {key: stage[key] for key in ("name", "record_dir", "command", "pregame_strategy")}
                    for stage in stages]:
                raise ValueError("Existing comparison has a different stage plan")
            state = previous
        state.update(status="running", coordinator_pid=os.getpid(), resumed_at=now())
        state.pop("stopped_after", None)
        state.pop("ended_at", None)
        save()
        for stage in state["stages"]:
            if stage["status"] == "completed":
                if not completed_progress(stage["record_dir"], expected):
                    raise ValueError(f"Completed stage has inconsistent progress: {stage['name']}")
                message(f"Skipping completed group {stage['name']}")
                continue
            attempt = {"started_at": now(), "command": stage["command"], "child_pid": None,
                       "exit_status": None, "console_log": str(log_dir / f"{stage['name']}_{len(stage['attempts']) + 1}.log")}
            stage["attempts"].append(attempt)
            stage.update(status="running", child_pid=None, exit_status=None)
            save()
            child = None
            interrupted = False
            try:
                validate_stage_inputs(args, state)
                environment = dict(os.environ, TEMP=str(ROOT / "temp"), TMP=str(ROOT / "temp"), PYTHONUNBUFFERED="1")
                with Path(attempt["console_log"]).open("a", encoding="utf-8") as stream:
                    child = subprocess.Popen(
                        stage["command"], cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                        **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}),
                    )
                    attempt["child_pid"] = stage["child_pid"] = child.pid
                    save()
                    message(f"Started {stage['name']}: PID {child.pid}; log {attempt['console_log']}")
                    exit_status = child.wait()
            except KeyboardInterrupt:
                interrupted = True
                if child is not None:
                    stop_child(child)
                exit_status = 130
            except Exception as error:
                if child is not None:
                    stop_child(child)
                attempt["error"] = f"{type(error).__name__}: {error}"
                exit_status = 1
            attempt.update(ended_at=now(), exit_status=exit_status)
            try:
                complete = exit_status == 0 and completed_progress(stage["record_dir"], expected)
            except (OSError, ValueError, TypeError) as error:
                complete = False
                attempt["error"] = f"Invalid completion evidence: {type(error).__name__}: {error}"
            stage.update(status="completed" if complete else "interrupted" if interrupted else "failed",
                         exit_status=exit_status, ended_at=now())
            save()
            if not complete:
                state.update(status=stage["status"], stopped_after=stage["name"], ended_at=now())
                save()
                message(f"Stopped after {stage['name']}: exit={exit_status}, quota_complete={complete}; later group was not started")
                return 130 if interrupted else 1
            message(f"Completed {stage['name']}: {expected}/{expected} valid games")
        state.update(status="completed", ended_at=now())
        save()
        message("Both matched groups completed")
    return 0


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        from math import isfinite
        if (args.max_parallel < 1 or args.max_attempts_per_task < 1
                or args.trigger_tokens < 0 or args.keep_recent_decisions < 0
                or args.summary_max_tokens < 1 or args.max_tool_rounds < 1 or args.api_attempts < 1
                or not isfinite(args.api_timeout) or args.api_timeout <= 0
                or not isfinite(args.temperature) or args.temperature < 0):
            raise ValueError("Invalid parallelism, compaction, temperature or API budget")
        suite = BenchmarkSuite.load(args.suite)
        model = load_model(args.config, args.model_key)
        planner = load_model(args.config, args.pregame_model_key)
        if any(reasoning_options(m)["thinking_requested"] for m in (model, planner)):
            raise ValueError("This comparison requires a non-thinking model configuration")
        previous_sigterm = signal.signal(signal.SIGTERM, interrupt)
        try:
            return run(args, suite, model, planner)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
    except (OSError, ValueError, RuntimeError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
