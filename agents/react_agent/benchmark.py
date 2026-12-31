"""Run reproducible compacting ReAct benchmarks with a native rolling queue.

Only quota bookkeeping and retry insertion are experiment-specific. Worker
creation, episode execution, cancellation and process cleanup remain native.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, HERE):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from agents.run_suite import (
    agent_fingerprint, ensure_run_identity, episode_completed,
    episode_counts_for_quota, load_model,
)
from sc2bench_env.benchmark import BenchmarkSuite, Evaluator
from sc2bench_env.benchmark.parallel import run_parallel, serialize_factories
from sc2bench_env.benchmark.runner import _pid_is_alive, _platform_fingerprint
from sc2bench_env.recording.trajectory import collect_versions
from agents.react_agent.benchmark_runtime import (
    agent_factory as create_recorded_agent, backend_factory as create_backend, CLEAR_NOTE,
    DEFAULT_PREGAME_MODEL, planning_client, reasoning_options,
)
from agents.react_agent.token_counting import (
    DEFAULT_TRIGGER_TOKENS, ReferenceTokenCounter, reference_counter_info,
)
from agents.react_agent.agent import DEFAULT_TEMPERATURE
from agents.react_agent.prompts import add_guidance_argument, guidance_settings
from agents.llm_agent.config import DEFAULT_MODEL, parse_temperature
from agents.llm_agent.prompts import MAX_TOOL_ROUNDS as DEFAULT_TOOL_ROUNDS
from agents.llm_agent.skills import AVAILABLE_SKILLS, load_skill, skill_race
from agents.react_agent.compacting_agent import RECOVERY_INSTRUCTION, RECOVERY_SYSTEM, SUMMARY_INSTRUCTION



def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid4().hex}")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                        allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_skill_snapshot(directory, text, expected_sha256):
    """Retain the exact injected text; never replace a previous run snapshot."""
    path = Path(directory) / "skill.md"
    try:
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(text)
    except FileExistsError:
        pass
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("The existing skill.md snapshot does not match this run's skill")


@contextmanager
def coordinator_lock(path):
    """Exclusive creation prevents two coordinators using this output tree."""
    path = Path(path)
    token = uuid4().hex
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if _pid_is_alive(previous.get("pid")):
            raise RuntimeError(f"Experiment coordinator is already running (PID {previous['pid']})")
        # A stale lock is retained as evidence before the exclusive new create.
        path.rename(path.with_name(path.name + ".stale." + token))
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "created_at": now(), "token": token}, stream)
    try:
        yield
    finally:
        if path.exists():
            owner = json.loads(path.read_text(encoding="utf-8"))
            if owner.get("token") == token:
                path.unlink()


def config_key(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def make_tasks(suite):
    case_order = {case["case_id"]: index
                  for index, case in enumerate(suite.to_dict()["cases"])}
    tasks = sorted(suite.episode_plan(),
                   key=lambda row: (row["repetition"], case_order[row["case_id"]]))
    for task in tasks:
        seed = task["config"].seed
        if seed is None:
            raise ValueError("This experiment requires explicit game_seeds")
        task["seed"] = seed
        task["task_id"] = f"{task['case_id']}:seed={seed}"
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate case/seed task identity")
    if len({config_key(task["config"].to_dict()) for task in tasks}) != len(tasks):
        raise ValueError("Cases must have distinct full configurations and seeds")
    return tasks


def valid_record(row):
    directory = row.get("record_directory")
    return bool(episode_completed(row) and directory
                and episode_counts_for_quota(Path(directory)))


def previous_attempts(matches, tasks):
    """Reread artifacts; never count an index row alone as a valid result."""
    by_config = {config_key(task["config"].to_dict()): task for task in tasks}
    attempted = Counter()
    valid = {}
    indexed = set()
    for batch_path in sorted(Path(matches).glob("batch_*/batch.json")):
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        if batch.get("status") == "running" and _pid_is_alive(batch.get("coordinator_pid")):
            raise RuntimeError(f"Another batch coordinator is active: {batch_path}")
        for row in batch.get("episodes", []):
            task = by_config.get(config_key(row.get("config") or {}))
            if task is None:
                raise ValueError(f"Foreign configuration in experiment records: {batch_path}")
            task_id = task["task_id"]
            attempted[task_id] += 1
            directory = row.get("record_directory")
            if directory:
                directory = Path(directory).resolve()
                indexed.add(directory)
                actual = Evaluator.evaluate_episode(directory)
                actual["record_directory"] = str(directory)
                if config_key(actual.get("config") or {}) != config_key(task["config"].to_dict()):
                    raise ValueError(f"Episode config does not match batch index: {directory}")
                if valid_record(actual):
                    if task_id in valid:
                        raise ValueError(f"Duplicate valid task on disk: {task_id}")
                    valid[task_id] = {**row, **actual, "record_directory": str(directory)}
    # A coordinator can exit after an artifact closes but before indexing it.
    for marker in sorted(Path(matches).glob("batch_*/episodes/*/episode.txt")):
        directory = marker.parent.resolve()
        if directory in indexed:
            continue
        actual = Evaluator.evaluate_episode(directory)
        actual["record_directory"] = str(directory)
        task = by_config.get(config_key(actual.get("config") or {}))
        if task is None:
            raise ValueError(f"Foreign unindexed episode: {directory}")
        task_id = task["task_id"]
        attempted[task_id] += 1
        if valid_record(actual):
            if task_id in valid:
                raise ValueError(f"Duplicate valid task on disk: {task_id}")
            valid[task_id] = {**actual, "record_directory": str(directory),
                              "case_id": task["case_id"], "seed": task["seed"],
                              "task_id": task_id, "recovered_unindexed_artifact": True}
    return attempted, valid


class RetryLimitReached(RuntimeError):
    pass


class SweepProgress:
    """Bookkeeping callback around run_parallel; it does not own any workers."""

    def __init__(self, tasks, suite, batch, batch_file, *, max_attempts,
                 attempted=None, valid=None, quota_check=valid_record, persist=True):
        self.tasks = tasks
        self.suite = suite
        self.batch = batch
        self.batch_file = Path(batch_file)
        self.max_attempts = max_attempts
        self.attempted = Counter(attempted or {})
        self.valid = dict(valid or {})
        self.quota_check = quota_check
        self.persist = persist
        self.stopping = False
        self.configs = []
        self.jobs = []
        self.finished_indices = set()
        for task in tasks:
            if task["task_id"] not in self.valid:
                self.enqueue(task)

    def enqueue(self, task):
        task_id = task["task_id"]
        if self.attempted[task_id] >= self.max_attempts:
            raise RetryLimitReached(f"Task exhausted {self.max_attempts} attempts: {task_id}")
        self.attempted[task_id] += 1
        job = {key: task[key] for key in ("task_id", "case_id", "seed", "repetition")}
        job["attempt"] = self.attempted[task_id]
        self.configs.append(task["config"])
        self.jobs.append(job)
        self.batch["planned_configs"].append(task["config"].to_dict())
        self.batch["planned_tasks"].append(dict(job))

    def snapshot(self):
        rows = list(self.valid.values())
        cases = {}
        for case in self.suite.to_dict()["cases"]:
            case_id = case["case_id"]
            expected = [task for task in self.tasks if task["case_id"] == case_id]
            completed = [self.valid[task["task_id"]] for task in expected
                         if task["task_id"] in self.valid]
            cases[case_id] = {"expected": len(expected), "valid_games": len(completed),
                              "missing_seeds": [task["seed"] for task in expected
                                                if task["task_id"] not in self.valid],
                              "aggregate": Evaluator.summarize(completed)}
        return {"updated_at": now(), "status": self.batch["status"],
                "coordinator_pid": os.getpid(), "expected_valid_games": len(self.tasks),
                "valid_games": len(self.valid), "attempts_completed_this_batch": len(self.finished_indices),
                "attempts_planned_this_batch": len(self.configs),
                "aggregate": Evaluator.summarize(rows), "cases": cases,
                "batch_file": str(self.batch_file),
                "missing_task_ids": [task["task_id"] for task in self.tasks
                                     if task["task_id"] not in self.valid]}

    def save(self):
        rows = self.batch["episodes"]
        self.batch["aggregate"] = Evaluator.summarize(rows)
        self.batch["metrics"] = Evaluator.measure(rows)
        self.batch["termination_counts"] = Evaluator.termination_counts(rows)
        self.batch["game_versions"] = list(dict.fromkeys(
            row.get("runtime_versions", {}).get("game_version") for row in rows
            if row.get("runtime_versions", {}).get("game_version")))
        if self.persist:
            atomic_json(self.batch_file, self.batch)
            state = self.snapshot()
            atomic_json(HERE / "progress.json", state)


    def on_result(self, index, row):
        if index in self.finished_indices:
            raise ValueError(f"Duplicate worker callback index {index}")
        job = self.jobs[index - 1]
        config = self.configs[index - 1].to_dict()
        if row.get("config") != config:
            raise ValueError(f"Worker configuration changed for {job['task_id']}")
        row = {**row, **job, "index": index, "decision_mode": "blocking"}
        self.finished_indices.add(index)
        self.batch["episodes"].append(row)
        self.batch["episodes"].sort(key=lambda value: value["index"])
        accepted = self.quota_check(row)
        if accepted:
            if job["task_id"] in self.valid:
                raise ValueError(f"Duplicate valid task: {job['task_id']}")
            self.valid[job["task_id"]] = row
        # Native run_parallel calls us during its cancellation finally block.
        # Its active exception is visible here; never schedule retry work then.
        cancelling = self.stopping or sys.exc_info()[0] is not None
        if row.get("end_reason") == "caller_interrupted":
            cancelling = self.stopping = True
        limit_error = None
        if not accepted and not cancelling:
            task = next(task for task in self.tasks if task["task_id"] == job["task_id"])
            try:
                self.enqueue(task)
            except RetryLimitReached as error:
                self.stopping = True
                self.batch["status"] = "failed"
                self.batch["error_type"] = type(error).__name__
                self.batch["error"] = str(error)
                limit_error = error
        self.save()
        label = "VALID" if accepted else "NOT VALID"
        print(f"{label} {job['task_id']} attempt={job['attempt']} "
              f"result={row.get('outcome')} end={row.get('end_reason')} "
              f"quota={len(self.valid)}/{len(self.tasks)} queued={len(self.configs)}", flush=True)
        if limit_error is not None:
            raise limit_error


def main(argv=None):
    global HERE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "agents/config.json")
    parser.add_argument("--model-key", default=None)
    parser.add_argument("--suite", type=Path, default=ROOT / "benchmarks/react_example.json")
    parser.add_argument("--max-parallel", type=int, default=5)
    parser.add_argument("--max-attempts-per-task", type=int, default=10)
    parser.add_argument("--record-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", help=argparse.SUPPRESS)
    parser.add_argument("--temperature", type=parse_temperature, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--trigger-tokens", type=int, default=DEFAULT_TRIGGER_TOKENS)
    parser.add_argument("--keep-recent-decisions", type=int, default=4)
    parser.add_argument("--summary-max-tokens", type=int, default=1600)
    parser.add_argument("--max-tool-rounds", type=int, default=DEFAULT_TOOL_ROUNDS)
    parser.add_argument("--skill", choices=(*AVAILABLE_SKILLS, "none"), default="none",
                        help="Use a built-in strategic reference throughout each game")
    parser.add_argument("--pregame-strategy", action="store_true",
                        help="Generate one shared strategy before the run and reuse it for all games and retries")
    parser.add_argument("--pregame-model-key", help=f"Strategy generator (default: {DEFAULT_PREGAME_MODEL})")
    parser.add_argument("--pregame-thinking", action="store_true",
                        help="Request thinking during strategy generation only, leaving gameplay settings unchanged")
    add_guidance_argument(parser)
    parser.add_argument("--api-timeout", type=float, default=600)
    parser.add_argument("--api-attempts", type=int, default=5)
    parser.add_argument("--backend", choices=["sharpy", "fake"], default="sharpy")
    parser.add_argument("--terran-formation", choices=["legacy", "roles"], default=None,
                        help="Override the suite's approach formation for any race (historical option name)")
    parser.add_argument("--direct-http", action="store_true", help="Bypass proxy settings")
    parser.add_argument("--debug-logs", action="store_true", default=True,
                        help="Keep readable log.txt transcripts (enabled by default)")
    parser.add_argument("--debug-requests", action="store_true", help="Save per-request context hashes")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.max_parallel < 1 or args.max_attempts_per_task < 1:
        parser.error("Parallelism and attempt limit must be positive")
    if args.pregame_strategy and args.skill != "none":
        parser.error("--pregame-strategy and --skill cannot be combined")
    if args.pregame_thinking and not args.pregame_strategy:
        parser.error("--pregame-thinking requires --pregame-strategy")
    if args.pregame_model_key and not args.pregame_strategy:
        parser.error("--pregame-model-key requires --pregame-strategy")
    try:
        suite = BenchmarkSuite.load(args.suite).with_overrides(terran_formation=args.terran_formation)
        tasks = make_tasks(suite)
        loaded_skill = load_skill(args.skill)
        if loaded_skill and any(task["config"].race != skill_race(loaded_skill[0]) for task in tasks):
            raise ValueError(f"{loaded_skill[0]} requires every episode to use race {skill_race(loaded_skill[0])}")
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.model_key is None:
        args.model_key = json.loads(args.config.read_text(encoding="utf-8-sig")).get("default_model_key", DEFAULT_MODEL)
    model = dict(load_model(args.config, args.model_key))
    temperature = args.temperature
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
        parser.error("temperature must be a finite nonnegative number")
    model["temperature"] = temperature if model.get("send_temperature", True) else None
    try:
        reasoning = reasoning_options(model)
    except ValueError as error:
        parser.error(str(error))
    if (args.trigger_tokens < 0 or args.keep_recent_decisions < 0
            or args.summary_max_tokens < 1 or args.max_tool_rounds < 1
            or args.api_attempts < 1 or not 0 < args.api_timeout < float("inf")):
        parser.error("Invalid compaction, tool or API budget")
    HERE = args.record_dir.resolve()
    try:
        ReferenceTokenCounter()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    TRIGGER_TOKENS, KEEP_RECENT_DECISIONS = args.trigger_tokens, args.keep_recent_decisions
    SUMMARY_MAX_TOKENS, MAX_TOOL_ROUNDS = args.summary_max_tokens, args.max_tool_rounds
    public_maps = {task["config"].map_name for task in tasks}
    formation_modes = sorted({task["config"].terran_formation for task in tasks})
    public_map_name = next(iter(public_maps)) if len(public_maps) == 1 else None
    skill_settings = {"skill": loaded_skill[0] if loaded_skill else "none",
                      **guidance_settings(args.strategic_guidance)}
    if loaded_skill:
        skill_settings.update(
            skill_sha256=hashlib.sha256(loaded_skill[1].encode("utf-8")).hexdigest(),
            skill_source=f"agents/llm_agent/skills/{loaded_skill[0]}.md",
            skill_snapshot="skill.md",
        )
    options = dict(record_dir=str(HERE),
                   trigger_tokens=TRIGGER_TOKENS, keep_recent_decisions=KEEP_RECENT_DECISIONS,
                   summary_max_tokens=SUMMARY_MAX_TOKENS, max_tool_rounds=MAX_TOOL_ROUNDS,
                   api_timeout=args.api_timeout, api_attempts=args.api_attempts,
                   debug_logs=args.debug_logs, debug_requests=args.debug_requests,
                   backend=args.backend, direct_http=args.direct_http, temp_dir=str(ROOT / "temp"),
                   pregame_strategy=args.pregame_strategy, pregame_thinking=args.pregame_thinking,
                   public_map_name=public_map_name,
                   strategic_guidance=args.strategic_guidance)
    options.update(reasoning)
    options.update(skill_name=skill_settings["skill"], skill_sha256=skill_settings.get("skill_sha256"))
    from agents.react_agent.initialization import metadata as initialization_metadata
    initialization = pregame_model = None
    if args.pregame_strategy:
        from agents.react_agent.initialization.shared import prepare_run_policy, public_openings
        planner_key = args.pregame_model_key or DEFAULT_PREGAME_MODEL
        try:
            openings = public_openings([task["config"] for task in tasks])
            pregame_model = dict(load_model(args.config, planner_key), temperature=temperature)
            planner_reasoning = reasoning_options(pregame_model)
        except ValueError as error:
            parser.error(f"Pre-game model: {error}")
        initialization = initialization_metadata(race=openings[0].race,
            strategic_guidance=args.strategic_guidance, model_name=pregame_model["model_name"],
            thinking_requested=args.pregame_thinking or planner_reasoning["thinking_requested"])
        initialization.update(scope="run", model_key=planner_key, temperature=temperature,
                              maps=[c.map_name for c in openings],
                              reasoning_effort=planner_reasoning["reasoning_effort"],
                              service_url_sha256=hashlib.sha256(pregame_model["api_url"].encode()).hexdigest())
    if args.dry_run:
        print(json.dumps({"suite_id": suite.to_dict()["suite_id"], "expected_valid_games": len(tasks),
                          "case_count": len(suite.to_dict()["cases"]), "max_parallel": args.max_parallel,
                          "backend": args.backend,
                          "schedule": "repetition_major; native rolling queue; failed task appended unchanged",
                          "max_attempts_per_task": args.max_attempts_per_task,
                          "model": model["model_name"], "temperature": model["temperature"],
                          "thinking": reasoning["thinking_requested"], "reasoning_effort": reasoning["reasoning_effort"],
                          "reference_counter": reference_counter_info(),
                          "trigger_tokens": TRIGGER_TOKENS, "keep_recent_decisions": KEEP_RECENT_DECISIONS,
                          "summary_max_tokens": SUMMARY_MAX_TOKENS, "max_tool_rounds": MAX_TOOL_ROUNDS,
                          "pregame_strategy": args.pregame_strategy, "initialization": initialization,
                          "terran_formation_modes": formation_modes,
                          **skill_settings,
                          "initialization_public_map_name": public_map_name,
                          "first_tasks": [{key: task[key] for key in ("task_id", "repetition", "seed")}
                                          for task in tasks[:6]]}, indent=2))
        return 0

    HERE.mkdir(parents=True, exist_ok=True)
    import psutil

    matches = HERE / "matches"
    metadata = {"name": "react_agent", "version": "1", "kind": "llm", "model": model["model_name"],
                "implementation": "agents.react_agent.compacting_agent.CompactingReActAgent",
                "model_requested": model["model_name"], "settings": {
                    "backend": args.backend,
                    "temperature": model["temperature"], "thinking": reasoning["thinking_requested"],
                    "reasoning_effort": reasoning["reasoning_effort"], "direct_http": args.direct_http, "skill": skill_settings["skill"],
                    "conversation_mode": "full_session", "api_timeout": args.api_timeout, "max_api_attempts": args.api_attempts,
                    "api_retry_delay_seconds": 1, "max_consecutive_rejections": 3,
                    "compaction_trigger_tokens": TRIGGER_TOKENS, "compaction_enabled": bool(TRIGGER_TOKENS),
                    "keep_recent_completed_decisions": KEEP_RECENT_DECISIONS,
                    "summary_target_tokens": [1000, 1400], "summary_max_output_tokens": SUMMARY_MAX_TOKENS, "max_tool_rounds": MAX_TOOL_ROUNDS,
                    "summary_token_budget_scope": "Completion tokens, including provider reasoning when applicable",
                    "max_decisions": suite.max_decisions, "clear_mode_usage_note": CLEAR_NOTE,
                    "terran_formation_modes": formation_modes,
                    "reference_counter": reference_counter_info(),
                    "pregame_strategy": args.pregame_strategy, "initialization": initialization,
                    "initialization_public_map_name": public_map_name,
                    "summary_model": "same configured model", "summary_prompt": "brief faithful summary; exact action status, quantity scope, units, evidence priority and no added advice"}}
    metadata["settings"].update(skill_settings)
    metadata["agent_source_sha256"] = agent_fingerprint(metadata["implementation"])

    def agent_factory():
        return create_recorded_agent(model, options)

    def backend_factory():
        return create_backend(options)


    with coordinator_lock(HERE / "run.lock"):
        existing_suite = HERE / "suite.json"
        if existing_suite.exists() and BenchmarkSuite.load(existing_suite).sha256 != suite.sha256:
            raise ValueError("Record directory belongs to a different suite")
        metadata["settings"].update(debug_logs=args.debug_logs, debug_requests=args.debug_requests)
        ensure_run_identity(matches, suite, metadata, service_url=model["api_url"])
        if loaded_skill:
            save_skill_snapshot(HERE, loaded_skill[1], skill_settings["skill_sha256"])
        attempted, valid = previous_attempts(matches, tasks)
        if args.pregame_strategy:
            prior = HERE / "protocol.json"
            expected = None
            if prior.exists():
                expected = json.loads(prior.read_text(encoding="utf-8"))["initialization"]["policy_sha256"]
            if attempted and not expected:
                raise ValueError("Existing attempts have no verified shared policy")
            frozen = prepare_run_policy(
                HERE, openings, backend_factory, planning_client(pregame_model, options),
                expected_sha256=expected, model_name=initialization["model"],
                api_attempts=args.api_attempts, verbose=args.debug_logs,
                strategic_guidance=args.strategic_guidance, thinking_requested=initialization["thinking_requested"])
            initialization["policy_sha256"] = frozen["sha256"]
            options["shared_policy"] = frozen
        atomic_json(HERE / "process.json", {
            "coordinator_pid": os.getpid(), "coordinator_create_time": psutil.Process(os.getpid()).create_time(),
            "started_at": now(), "command": sys.argv, "workspace": str(ROOT),
        })
        atomic_json(existing_suite, suite.to_dict())
        atomic_json(HERE / "protocol.json", {
            "backend": args.backend, "suite_sha256": suite.sha256,
            "agent_source_sha256": metadata["agent_source_sha256"],
            "model": model["model_name"], "temperature": model["temperature"],
            "thinking": reasoning["thinking_requested"], "reasoning_effort": reasoning["reasoning_effort"],
            "direct_http": args.direct_http, "trigger_tokens": TRIGGER_TOKENS,
            "terran_formation_modes": formation_modes,
            "keep_recent_completed_decisions": KEEP_RECENT_DECISIONS,
            "summary_max_output_tokens": SUMMARY_MAX_TOKENS, "max_parallel": args.max_parallel,
            "reference_counter": reference_counter_info(),
            "source_fingerprints": __import__("sc2bench_env.recording.trajectory", fromlist=["source_fingerprints"]).source_fingerprints(),
            "summary_system_source": "gameplay",
            "summary_instruction": SUMMARY_INSTRUCTION.format(max_tokens=SUMMARY_MAX_TOKENS),
            "summary_truncation_recovery": {"system": RECOVERY_SYSTEM, "instruction": RECOVERY_INSTRUCTION},
            "debug_logs": args.debug_logs, "debug_requests": args.debug_requests,
            "pregame_strategy": args.pregame_strategy, "initialization": initialization,
            **skill_settings,
            "initialization_public_map_name": public_map_name,
        })
        started = datetime.now(timezone.utc)
        batch_id = uuid4().hex
        batch_dir = matches / f"batch_{started.strftime('%y%m%d_%H%M%S')}_{batch_id[:8]}"
        episode_dir = batch_dir / "episodes"
        episode_dir.mkdir(parents=True)
        batch = {"schema_version": "0.4", "batch_id": batch_id, "started_at": started.isoformat(),
                 "coordinator_pid": os.getpid(), "status": "running", "max_decisions": suite.max_decisions,
                 "agent_metadata": metadata, "suite": {"specification": suite.to_dict(),
                 "sha256": suite.sha256, "episode_count": len(tasks)},
                 "platform_versions": collect_versions(), "platform_source_sha256": _platform_fingerprint(),
                 "output_paths": {"record_dir": str(matches), "batch_dir": str(batch_dir),
                                  "batch_file": str(batch_dir / "batch.json")},
                 "execution_policy": {"order": "repetition_major", "mode": "parallel", "max_parallel": args.max_parallel,
                    "process_per_episode": True, "fresh_agent_per_episode": True,
                    "result_order": "attempt_planned_order", "automatic_episode_reruns": True,
                    "max_attempts_per_task": args.max_attempts_per_task, "decision_mode": "blocking",
                    "time_limit_outcome": "tie", "decision_limit_status": "interrupted",
                    "agent_call_failed_status": "interrupted", "backend_error_status": "failed"},
                 "planned_configs": [], "planned_tasks": [], "episodes": [],
                 "resumed_valid_task_ids": sorted(valid), "resumed_attempt_counts": dict(attempted)}
        progress = None
        try:
            progress = SweepProgress(tasks, suite, batch, batch_dir / "batch.json",
                                      max_attempts=args.max_attempts_per_task, attempted=attempted, valid=valid)
            progress.save()
            if progress.configs:
                payload = serialize_factories(backend_factory, agent_factory)
                run_parallel(progress.configs, payload, episode_dir, suite.max_decisions,
                             args.max_parallel, progress.on_result, record_console=args.debug_logs)
            batch["status"] = "completed" if len(progress.valid) == len(tasks) else "interrupted"
        except BaseException as error:
            batch["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
            batch["error_type"] = type(error).__name__
            batch["error"] = str(error)
            if progress is not None:
                progress.stopping = True
            print(f"Sweep {batch['status']}: {type(error).__name__}: {error}", flush=True)
        finally:
            batch["ended_at"] = now()
            if progress is not None:
                progress.save()
            else:
                atomic_json(batch_dir / "batch.json", batch)
                atomic_json(HERE / "progress.json", {"status": batch["status"], "error": batch.get("error"),
                                                      "coordinator_pid": os.getpid(), "updated_at": now()})
        from agents.react_agent.benchmark_report import main as analyze
        analyze(["--record-dir", str(HERE)])
        return 0 if batch["status"] == "completed" else 130 if batch["status"] == "interrupted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
