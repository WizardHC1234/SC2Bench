"""Run four context configurations through the existing rolling benchmark queue."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.llm_agent.config import DEFAULT_MODEL, DEFAULT_TEMPERATURE
from agents.react_agent.benchmark import atomic_json, coordinator_lock
from agents.react_agent.prompts import add_guidance_argument, guidance_settings
from agents.react_agent.token_counting import DEFAULT_TRIGGER_TOKENS, reference_counter_info
from sc2bench_env.benchmark import BenchmarkSuite

VARIANTS = (("24k", 24576), ("32k", 32768), ("48k", DEFAULT_TRIGGER_TOKENS), ("full", 0))


def now():
    return datetime.now(timezone.utc).isoformat()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "agents/config.json")
    parser.add_argument("--model-key", default=DEFAULT_MODEL)
    parser.add_argument("--suite", type=Path, default=ROOT / "benchmarks/kairos_tvt_context_100.json")
    parser.add_argument("--record-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", help=argparse.SUPPRESS)
    parser.add_argument("--max-parallel", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--summary-max-tokens", type=int, default=1600)
    add_guidance_argument(parser)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    suite = BenchmarkSuite.load(args.suite)
    directory = args.record_dir.resolve()
    settings = {
        "workspace": str(ROOT), "suite": str(args.suite.resolve()), "suite_sha256": suite.sha256,
        "model_key": args.model_key, "temperature": args.temperature,
        **guidance_settings(args.strategic_guidance),
        "max_parallel": args.max_parallel, "configuration_order": [name for name, _ in VARIANTS],
        "variants": dict(VARIANTS), "keep_recent_completed_decisions": 4,
        "summary_max_output_tokens": args.summary_max_tokens, "reference_counter": reference_counter_info(),
        "expected_games_per_configuration": len(suite.episode_plan()),
        "expected_games_total": len(VARIANTS) * len(suite.episode_plan()),
        "token_usage": "Actual returned usage; main and compaction separately, including rejected summaries.",
        "scheduling": "Configurations run sequentially; each uses the existing native rolling queue.",
    }
    commands = {}
    for name, threshold in VARIANTS:
        commands[name] = [
            sys.executable, "-u", str(ROOT / "scripts/run_react_benchmark.py"),
            "--config", str(args.config.resolve()), "--model-key", args.model_key,
            "--suite", str(args.suite.resolve()), "--record-dir", str(directory / name),
            "--temperature", str(args.temperature), "--max-parallel", str(args.max_parallel),
            "--trigger-tokens", str(threshold), "--keep-recent-decisions", "4",
            "--summary-max-tokens", str(args.summary_max_tokens), "--max-tool-rounds", "200",
            "--max-attempts-per-task", "10", "--api-timeout", "600", "--api-attempts", "5",
            "--direct-http",
        ]
        commands[name].append("--strategic-guidance" if args.strategic_guidance else "--no-strategic-guidance")
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        for command in commands.values():
            subprocess.run(command + ["--dry-run"], cwd=ROOT, check=True)
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "comparison.json"
    with coordinator_lock(directory / "comparison.lock"):
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "settings": settings, "created_at": now(), "stages": {},
        }
        if state["settings"] != settings:
            raise ValueError("Existing comparison settings do not match this run")
        state.update(status="running", updated_at=now())
        atomic_json(path, state)
        for name, command in commands.items():
            stage = state["stages"].get(name, {})
            if stage.get("status") == "completed":
                continue
            stage.update(status="running", started_at=now(), command=command)
            state["stages"][name] = stage
            atomic_json(path, state)
            print(json.dumps({"configuration": name, "status": "running", "time": now()}), flush=True)
            with (directory / f"{name}.log").open("ab") as log:
                result = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
            stage.update(exit_status=result.returncode, ended_at=now(),
                         status="completed" if result.returncode == 0 else "failed")
            state.update(status="running" if result.returncode == 0 else "failed", updated_at=now())
            atomic_json(path, state)
            if result.returncode:
                return result.returncode
        state.update(status="completed", ended_at=now())
        atomic_json(path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
