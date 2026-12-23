"""Run a public benchmark suite with the native ReAct agent.

Uses the same case quota and resume rules as agents/run_suite.py.
The model comes from agents/config.json via --model-key.

    python scripts/run_react_suite.py --dry-run
    python scripts/run_react_suite.py --suite benchmarks/react_example.json --quiet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.react_agent import ReActAgent
from agents.react_agent.cli import compaction_options
from agents.react_agent.compacting_agent import CompactingReActAgent
from agents.react_agent.token_counting import (
    ReferenceTokenCounter, add_trigger_argument, reference_counter_info, resolve_trigger,
)
from agents.react_agent.agent import DEFAULT_TEMPERATURE
from agents.react_agent.prompts import add_guidance_argument, guidance_settings
from agents.llm_agent.agent import CONVERSATION_MODES
from agents.llm_agent.client import make_llm_call
from agents.llm_agent.config import DEFAULT_MODEL, parse_temperature, positive_float, positive_int
from agents.llm_agent.prompts import MAX_TOOL_ROUNDS
from agents.run_suite import (
    LAUNCH_ATTEMPTS,
    episode_completed,
    game_started,
    load_model,
    nonnegative_float,
    agent_fingerprint,
    ensure_run_identity,
    remaining_case_suite,
)
from sc2bench_env.benchmark import BenchmarkRunner, BenchmarkSuite, Evaluator
from sc2bench_env.paths import resolve_record_dir


DEFAULT_CONFIG = ROOT / "agents" / "config.json"
DEFAULT_SUITE = ROOT / "benchmarks" / "react_example.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-key", default=None)
    parser.add_argument("--temperature", type=parse_temperature, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE,
                        help="benchmark suite (default: benchmarks/react_example.json)")
    parser.add_argument("--record-dir", type=Path, default=Path("records/react_agent/example"))
    parser.add_argument("--max-parallel", type=positive_int, default=4)
    parser.add_argument("--api-timeout", type=positive_float, default=180)
    parser.add_argument("--api-attempts", type=positive_int, default=3)
    parser.add_argument("--api-retry-delay", type=nonnegative_float, default=1)
    parser.add_argument("--max-rejections", type=positive_int, default=3)
    parser.add_argument("--max-tool-rounds", type=positive_int, default=MAX_TOOL_ROUNDS,
                        help="model replies per decision (default: %(default)s)")
    parser.add_argument("--conversation-mode", choices=CONVERSATION_MODES, default="full_session")
    parser.add_argument("--backend", choices=("sharpy", "fake"), default="sharpy")
    parser.add_argument("--quiet", action="store_true")
    add_trigger_argument(parser)
    add_guidance_argument(parser)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    trigger = resolve_trigger(parser, args)
    agent_type = CompactingReActAgent if trigger else ReActAgent
    implementation = ("agents.react_agent.compacting_agent.CompactingReActAgent"
                      if trigger else "agents.react_agent.ReActAgent")
    try:
        if args.model_key is None:
            args.model_key = json.loads(args.config.read_text(encoding="utf-8-sig")).get(
                "default_model_key", DEFAULT_MODEL)
        model = load_model(args.config, args.model_key)
        suite = BenchmarkSuite.load(args.suite)
        if trigger:
            ReferenceTokenCounter()
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    thinking = bool(model.get("is_reasoning"))
    temperature = args.temperature
    root = resolve_record_dir(args.record_dir)
    if args.dry_run:
        print(json.dumps({
            "agent": implementation, "trigger_tokens": trigger,
            "reference_counter": reference_counter_info() if trigger else None,
            "suite": str(args.suite.resolve()),
            "suite_id": suite.to_dict()["suite_id"],
            "episode_count": len(suite.episode_plan()),
            "model_name": model["model_name"],
            **guidance_settings(args.strategic_guidance),
            "temperature": temperature,
            "thinking": thinking,
            "conversation_mode": args.conversation_mode,
            "max_parallel": args.max_parallel,
            "max_decisions": suite.to_dict()["max_decisions"],
            "max_tool_rounds": args.max_tool_rounds,
            "backend": args.backend,
            "record_dir": str(root),
        }, ensure_ascii=False, indent=2))
        return 0

    def agent_factory():
        call_llm = make_llm_call(
            api_key=model["api_key"],
            base_url=model["api_url"],
            model=model["model_name"],
            timeout=args.api_timeout,
            temperature=float(temperature),
            thinking=thinking,
            preserve_think_tags=True,
        )
        return agent_type(
            call_llm,
            thinking_requested=thinking,
            max_api_attempts=args.api_attempts,
            api_retry_delay_seconds=args.api_retry_delay,
            max_consecutive_rejections=args.max_rejections,
            max_tool_rounds=args.max_tool_rounds,
            verbose=not args.quiet,
            skill_name="none",
            strategic_guidance=args.strategic_guidance,
            conversation_mode=args.conversation_mode,
            **compaction_options(call_llm, trigger),
        )

    metadata = {
        "name": "react_agent",
        "version": "1",
        "model": model["model_name"],
        "kind": "llm",
        "implementation": implementation,
        "model_requested": model["model_name"],
        "settings": {
            "compaction_trigger_tokens": trigger,
            "reference_counter": reference_counter_info() if trigger else None,
            "skill": "none", "thinking": thinking, "temperature": temperature,
            **guidance_settings(args.strategic_guidance),
            "conversation_mode": args.conversation_mode,
            "api_timeout": args.api_timeout, "max_api_attempts": args.api_attempts,
            "api_retry_delay_seconds": args.api_retry_delay,
            "max_consecutive_rejections": args.max_rejections,
            "max_tool_rounds": args.max_tool_rounds,
            "max_decisions": suite.to_dict()["max_decisions"],
        },
    }
    metadata["agent_source_sha256"] = agent_fingerprint(metadata["implementation"])
    try:
        ensure_run_identity(root, suite, metadata, service_url=model["api_url"])
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        f"react_agent model={model['model_name']} parallel={args.max_parallel} "
        f"episodes={len(suite.episode_plan())}",
        flush=True,
    )
    episodes = []
    data = suite.to_dict()
    try:
        for case in data["cases"]:
            planned = data["repetitions"]
            cell_dir = root / case["case_id"]
            remaining = remaining_case_suite(data, case, cell_dir)
            already = planned - (remaining.to_dict()["repetitions"] if remaining else 0)
            if already >= planned:
                print(f"{case['case_id']}: {already} completed, skip.", flush=True)
                continue
            print(f"{case['case_id']}: {already} completed, scheduling {planned - already}.", flush=True)
            finished = []
            stagnant = 0
            previous = already
            for attempt in range(1, LAUNCH_ATTEMPTS + planned):
                one = remaining_case_suite(data, case, cell_dir)
                if one is None:
                    break
                need = one.to_dict()["repetitions"]
                already = planned - need
                batch = BenchmarkRunner(
                    backend_factory=lambda: args.backend,
                    record_dir=cell_dir,
                ).run(one, agent_factory, agent_metadata=metadata, max_parallel=args.max_parallel)
                fresh_ok = [row for row in batch["episodes"] if episode_completed(row)]
                fresh_bad = [row for row in batch["episodes"] if game_started(row) and not episode_completed(row)]
                finished.extend(fresh_ok)
                remaining = remaining_case_suite(data, case, cell_dir)
                already = planned - (remaining.to_dict()["repetitions"] if remaining else 0)
                if fresh_bad:
                    print(f"{case['case_id']}: {len(fresh_bad)} started but did not complete; rescheduling ({attempt}).", flush=True)
                missed = need - len(fresh_ok) - len(fresh_bad)
                if missed:
                    print(f"{case['case_id']}: {missed} did not start (attempt {attempt}).", flush=True)
                if already <= previous:
                    stagnant += 1
                else:
                    stagnant = 0
                previous = already
                if already >= planned:
                    break
                if stagnant >= LAUNCH_ATTEMPTS:
                    print(f"{case['case_id']}: still short {planned - already} after {stagnant} rounds with no new completions.", flush=True)
                    break
            episodes.extend(finished)
    except KeyboardInterrupt:
        print("Interrupted; completed episode records remain.", flush=True)
        return 130
    print(f"Aggregate: {Evaluator.summarize(episodes)}", flush=True)
    print(f"Termination counts: {Evaluator.termination_counts(episodes)}", flush=True)
    complete = all(remaining_case_suite(data, c, root / c["case_id"]) is None for c in data["cases"])
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
