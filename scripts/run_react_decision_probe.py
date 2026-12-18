"""One real episode with a decision-summary prompt; reuse the native runner."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


DECISION_REQUIREMENT = (
    'Before issuing tools, include a brief Decision statement in message content '
    'specifying only the actions in this reply. Include targets, quantities and '
    'timing where relevant. Issue the corresponding native tool calls in the same '
    'reply. If information is needed first, state what you will query and call '
    'those query tools. Keep the Decision statement to one or two sentences.'
)


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model-key', default='qwen4-35b-a3b')
    parser.add_argument('--race', choices=('terran', 'protoss', 'zerg'), default='protoss')
    parser.add_argument('--record-dir', type=Path, required=True)
    parser.add_argument('--tokenizer-dir', help=argparse.SUPPRESS)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    source = args.source_root.resolve()
    for directory in (source, source / 'src', source / 'dependencies/sharpy-sc2',
                      source / 'dependencies/sc2-pathlib'):
        sys.path.insert(0, str(directory))
    from agents.run_suite import load_model
    from agents.react_agent.benchmark_runtime import agent_factory, backend_factory, CLEAR_NOTE
    from agents.react_agent.token_counting import DEFAULT_TRIGGER_TOKENS, ReferenceTokenCounter, reference_counter_info
    from sc2bench_env.benchmark.runner import BenchmarkRunner
    from sc2bench_env.interface.config import EpisodeConfig

    model = dict(load_model(args.config, args.model_key))
    model.update(temperature=0.2, is_reasoning=False)
    model.pop('reasoning_effort', None)
    output = args.record_dir.resolve()
    config = EpisodeConfig(race=args.race, enemy_race=args.race, opponent='mediumhard',
                           enemy_style='power', map_name='KairosJunctionLE', seed=1,
                           blocking_decisions=True, realtime=False,
                           game_time_limit_seconds=1800, terran_formation='legacy')
    ReferenceTokenCounter()
    settings = dict(reference_counter=reference_counter_info(), temperature=0.2, thinking=False, skill='none', pregame_strategy=False,
                    trigger_tokens=DEFAULT_TRIGGER_TOKENS, keep_recent_decisions=4, summary_max_tokens=1600,
                    max_tool_rounds=200, max_decisions=500, api_timeout=600, api_attempts=5,
                    max_parallel=1, episodes=1, automatic_episode_reruns=False,
                    decision_requirement=DECISION_REQUIREMENT,
                    decision_requirement_placement='current_observation_tail',
                    format_enforcement=False, clear_mode_usage_note=CLEAR_NOTE)
    protocol = {'model': model['model_name'], 'config': config.to_dict(), 'settings': settings,
                'record_dir': str(output), 'source_root': str(source),
                'runner_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.dry_run:
        print(json.dumps(protocol, ensure_ascii=False, indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'pilot.json').exists():
        raise RuntimeError('This diagnostic record directory is already in use')
    options = dict(record_dir=str(output),
                   trigger_tokens=DEFAULT_TRIGGER_TOKENS, keep_recent_decisions=4, summary_max_tokens=1600,
                   max_tool_rounds=200, api_timeout=600, api_attempts=5,
                   debug_logs=False, debug_requests=False, backend='sharpy', direct_http=True,
                   temp_dir=str(source.parent / 'decision_live/temp'),
                   pregame_strategy=False, public_map_name=config.map_name, skill_name='none')

    def make_agent():
        agent = agent_factory(model, options)
        append_input = agent._append_turn_input

        def append_with_requirement(request):
            append_input(request)
            message = agent.messages[-1]
            if message.get('role') != 'user' or not message.get('content', '').startswith('[Current Observation]'):
                raise RuntimeError('Expected the native current observation')
            message['content'] += '\n\n[Response requirement]\n' + DECISION_REQUIREMENT

        agent._append_turn_input = append_with_requirement
        native_call = agent.call_llm

        def recorded_call(messages, tools=None):
            response = native_call(messages, tools=tools)
            fields = ('content', 'raw_content', 'reasoning', 'tool_calls', 'usage',
                      'finish_reason', 'error', 'http_status', 'latency_seconds', 'model')
            row = {'recorded_at': now(), 'decision_index': agent._decision_index,
                   'game_time_seconds': agent._game_time_seconds,
                   **{key: response.get(key) for key in fields}}
            with (output / 'model_responses.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            return response

        agent.call_llm = recorded_call
        return agent

    state = {'status': 'running', 'pid': os.getpid(), 'started_at': now(), **protocol}
    (output / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
    (output / 'pilot.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    runner = BenchmarkRunner(backend_factory=lambda: backend_factory(options),
                             record_dir=output / 'matches', record_console=True)
    try:
        batch = runner.run([config], make_agent, max_decisions=500, max_parallel=1,
                           agent_metadata={'name': 'react_decision_statement_probe', 'version': '1',
                                           'model': model['model_name'], 'kind': 'llm',
                                           'settings': settings})
        episode = (batch.get('episodes') or [{}])[0]
        valid_game = (episode.get('status') == 'completed'
                      and episode.get('end_reason') in {'game_ended', 'time_limit'})
        state.update(status='completed' if valid_game else episode.get('status', 'failed'),
                     batch_status=batch['status'], episode_status=episode.get('status'),
                     end_reason=episode.get('end_reason'), outcome=episode.get('outcome'),
                     batch_file=str(runner.batch_file), aggregate=batch.get('aggregate'), ended_at=now())
        (output / 'pilot.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps({k: state[k] for k in ('status', 'batch_file', 'aggregate')}, ensure_ascii=False), flush=True)
        return 0 if valid_game else 1
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error_type=type(error).__name__, ended_at=now())
        (output / 'pilot.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        raise


if __name__ == '__main__':
    raise SystemExit(main())
