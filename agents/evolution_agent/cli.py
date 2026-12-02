"""Local entry point; defaults to the project's existing model configuration."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from agents.llm_agent.client import make_llm_call
from agents.llm_agent.config import (
    DEFAULT_TEMPERATURE, llm_api_key, llm_base_url, llm_model,
    parse_temperature, positive_float, positive_int,
)
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.opponents import BUILTIN_OPPONENTS, ENEMY_STYLES, normalize_opponent, normalize_enemy_style
from sc2bench_env.interface.races import ENEMY_RACES, SUPPORTED_OWN_RACES
from sc2bench_env.recording.text_replay import export_match

from .loop import INITIAL_POLICY, run_loop


def main(argv=None):
    parser = argparse.ArgumentParser(description="SC2Bench local play-analysis-policy-update loop")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Convert an existing episode into postgame text evidence")
    export.add_argument("episode", type=Path)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--sample-step", type=positive_int, default=112, help="SC2 loops between snapshots (112 = 5 game seconds)")
    run = commands.add_parser("run", help="N policy updates and N+1 real games with the same model")
    run.add_argument("--output", type=Path, default=None, help="New isolated run directory; must not already exist")
    run.add_argument("--iterations", type=int, default=1)
    run.add_argument("--race", choices=SUPPORTED_OWN_RACES, default="terran")
    run.add_argument("--enemy-race", choices=ENEMY_RACES, default="terran")
    run.add_argument("--opponent", type=normalize_opponent, choices=BUILTIN_OPPONENTS, default="easy")
    run.add_argument("--enemy-style", type=normalize_enemy_style, choices=ENEMY_STYLES, default="random")
    run.add_argument("--map", default="KairosJunctionLE")
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--game-time-limit", type=positive_float, default=1800)
    run.add_argument("--sample-step", type=positive_int, default=112)
    run.add_argument("--max-stage-calls", type=positive_int, default=24)
    run.add_argument("--max-stage-tools", type=positive_int, default=96)
    run.add_argument("--max-decisions", type=positive_int, default=500)
    run.add_argument("--max-tool-rounds", type=positive_int, default=24)
    run.add_argument("--initial-policy", type=Path, default=None)
    run.add_argument("--api-timeout", type=positive_float, default=120)
    run.add_argument("--model-key", default=None)
    run.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    run.add_argument("--temperature", type=parse_temperature, default=None)
    run.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None)
    run.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "export":
        path = export_match(args.episode, args.output, sample_step=args.sample_step)
        print(f"match={path}", flush=True)
        return 0
    if args.iterations < 0:
        parser.error("--iterations must be >= 0")
    model_config = None
    if args.model_key:
        from agents.run_suite import load_model
        model_config = load_model(args.config, args.model_key)
    model_name = model_config["model_name"] if model_config else llm_model()
    temperature = parse_temperature(str(args.temperature if args.temperature is not None else
                                        model_config.get("temperature", DEFAULT_TEMPERATURE) if model_config else DEFAULT_TEMPERATURE))
    thinking = (args.thinking if args.thinking is not None else
                bool(model_config.get("is_reasoning", False)) if model_config else False)
    call = make_llm_call(api_key=model_config["api_key"] if model_config else llm_api_key(),
                         base_url=model_config["api_url"] if model_config else llm_base_url(),
                         model=model_name, timeout=args.api_timeout, temperature=temperature,
                         thinking=thinking, preserve_think_tags=True)
    config = EpisodeConfig(race=args.race, enemy_race=args.enemy_race, map_name=args.map,
                           opponent=args.opponent, enemy_style=args.enemy_style, seed=args.seed,
                           blocking_decisions=True, game_time_limit_seconds=args.game_time_limit)
    output = args.output or Path("records/evolution") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result = run_loop(call, config, output, model=model_name, iterations=args.iterations,
                      sample_step=args.sample_step, max_stage_calls=args.max_stage_calls,
                      max_stage_tools=args.max_stage_tools, max_decisions=args.max_decisions,
                      max_tool_rounds=args.max_tool_rounds, thinking=thinking, temperature=temperature,
                      verbose=args.verbose, initial_policy=(args.initial_policy.read_text(encoding="utf-8")
                                                            if args.initial_policy else INITIAL_POLICY))
    print(f"status={result['status']} games={len(result['games'])} updates={len(result['updates'])} output={output.resolve()}", flush=True)
    return 0
