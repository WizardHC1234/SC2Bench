"""两个独立的 ReAct Agent 对战，各自按 advance 指定的时间决策。

    python examples/llm_vs_llm.py --dry-run
    python examples/llm_vs_llm.py --model deepseek-v4.1-flash --opponent-model other-model --seed 1

两边可以是不同的模型、地址和 skill。run_versus 也接受任意两个可调用对象，不要求同一个类。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from sc2bench_env.interface.races import SUPPORTED_OWN_RACES
from sc2bench_env.versus.match import valid_versus_outcome
from sc2bench_env import EpisodeConfig
from agents.llm_agent.config import env_setting
from agents.react_agent.versus import DEFAULT_BUDGET, play_match

if __package__:
    from . import agent_integration as agent_module
else:
    import agent_integration as agent_module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=agent_module.DEFAULT_MODEL)
    parser.add_argument("--opponent-model", default=None)
    parser.add_argument(
        "--api-base-url", default=agent_module.DEFAULT_API_BASE_URL)
    parser.add_argument("--opponent-api-base-url", default=None)
    parser.add_argument(
        "--race", choices=SUPPORTED_OWN_RACES, default="terran")
    parser.add_argument(
        "--enemy-race", choices=SUPPORTED_OWN_RACES, default="terran")
    parser.add_argument("--map", default="KairosJunctionLE")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--terran-formation", choices=("legacy", "roles"), default="legacy")
    parser.add_argument("--game-time-limit",
                        type=agent_module.positive_float, default=1800)
    parser.add_argument("--max-decisions",
                        type=agent_module.positive_int, default=500)
    parser.add_argument("--max-rejections",
                        type=agent_module.positive_int, default=DEFAULT_BUDGET["max_consecutive_rejections"])
    parser.add_argument("--max-tool-rounds",
                        type=agent_module.positive_int,
                        default=DEFAULT_BUDGET["max_tool_rounds"])
    parser.add_argument("--skill", default="none")
    parser.add_argument("--opponent-skill", default="none")
    parser.add_argument("--temperature", type=agent_module.parse_temperature,
                        default=agent_module.DEFAULT_TEMPERATURE)
    parser.add_argument("--opponent-temperature",
                        type=agent_module.parse_temperature, default=None)
    parser.add_argument(
        "--api-timeout", type=agent_module.positive_float, default=DEFAULT_BUDGET["api_timeout"])
    parser.add_argument(
        "--api-attempts", type=agent_module.positive_int, default=DEFAULT_BUDGET["api_attempts"])
    parser.add_argument("--api-retry-delay",
                        type=agent_module.nonnegative_float, default=DEFAULT_BUDGET["api_retry_delay_seconds"])
    parser.add_argument(
        "--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--record-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.realtime:
        parser.error("Versus matches pause the game clock during decisions. Omit --realtime.")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    config = EpisodeConfig(
        race=args.race, enemy_race=args.enemy_race, map_name=args.map,
        game_time_limit_seconds=args.game_time_limit, blocking_decisions=True,
        realtime=args.realtime, seed=args.seed, terran_formation=args.terran_formation,
    )
    if not args.model.strip() or not args.map.strip():
        parser.error("model and map must not be empty")
    opponent_model = args.opponent_model or args.model
    opponent_url = args.opponent_api_base_url or args.api_base_url
    opponent_temperature = args.temperature if args.opponent_temperature is None else args.opponent_temperature
    options = dict(DEFAULT_BUDGET, native_thinking=args.thinking,
                   api_timeout=args.api_timeout, api_attempts=args.api_attempts,
                   api_retry_delay_seconds=args.api_retry_delay,
                   max_consecutive_rejections=args.max_rejections, max_tool_rounds=args.max_tool_rounds)
    if args.dry_run:
        from sc2bench_env.paths import resolve_record_dir
        print(json.dumps({
            "episode": config.to_dict(),
            "opponent_mode": "agent",
            "agents": [
                {"model": args.model, "skill": args.skill},
                {"model": opponent_model, "skill": args.opponent_skill},
            ],
            "max_tool_rounds": args.max_tool_rounds,
            "budget": options,
            "record_dir": str(resolve_record_dir(args.record_dir)),
            "execution": "versus",
        }, ensure_ascii=False, indent=2))
        return 0
    other_key = env_setting("LLM_OPPONENT_API_KEY")
    if opponent_url.rstrip("/") != args.api_base_url.rstrip("/") and not other_key:
        parser.error("Set LLM_OPPONENT_API_KEY for a separate opponent endpoint")
    try:
        key = agent_module.llm_api_key()
        models = (
            dict(api_key=key, api_url=args.api_base_url, model_name=args.model, temperature=args.temperature),
            dict(api_key=other_key or key, api_url=opponent_url,
                 model_name=opponent_model, temperature=opponent_temperature),
        )
        info = play_match(
            config, models, record_dir=args.record_dir, options=options,
            skills=(args.skill, args.opponent_skill),
            max_decisions=args.max_decisions, verbose=not args.quiet,
        )
    except ValueError:
        parser.error("Check the model and match configuration")
    except KeyboardInterrupt:
        return 130
    players = info.get("players") or []
    for row in players:
        print(
            f"player={row['player']} result={row['result']} end_reason={row['end_reason']}",
            flush=True,
        )
    return 0 if valid_versus_outcome(info) else 1


if __name__ == "__main__":
    raise SystemExit(main())
