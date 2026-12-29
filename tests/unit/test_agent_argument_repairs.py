"""Provider encoding recovery retains intent, validation and original evidence."""
import json
from copy import deepcopy

import pytest
from agents.llm_agent.client import _parse_tool_calls
from agents.llm_agent.tools import tool_schemas
from agents.llm_agent.agent import _model_call
from agents.react_agent import create_agent
from agents.llm_agent.cli import run_episode
from sc2bench_env import Environment, EpisodeConfig
from sc2bench_env.interface.tools import tool_specs, validate_tool_arguments


def parse(name, arguments, race='terran'):
    item = {'id': 'call', 'function': {'name': name, 'arguments': arguments}}
    original = deepcopy(item)
    result = _parse_tool_calls({'tool_calls': [item]}, tool_schemas(race))[0]
    assert item == original and result['raw'] == original
    return result


@pytest.mark.parametrize('value', ['["zone_1", "zone_15"]', '[\\"zone_1\\", \\"zone_15\\"]',
                                  '```json\n["zone_1", "zone_15"]\n```'])
def test_route_array_transport_encodings_are_repaired(value):
    result = parse('scout', json.dumps({'route': value}))
    assert result['arguments'] == {'route': ['zone_1', 'zone_15']}
    assert result['argument_repairs']['paths'] == ['$.route']


@pytest.mark.parametrize('wrap', [lambda s: '```json\n' + s + '\n```', json.dumps,
                                lambda s: s[:-1] + ',}'])
def test_outer_object_encodings_are_repaired(wrap):
    result = parse('train', wrap('{"target":"marine","count":2}'))
    assert result['arguments'] == {'target': 'marine', 'count': 2}
    assert result['argument_repairs']


def test_units_object_is_repaired_without_changing_names_or_counts():
    result = parse('dispatch_group', json.dumps({'source': 'group_0', 'order': 'attack',
                                                'target': 'zone_15', 'units': '{"marine":3}'}))
    assert result['arguments']['units'] == {'marine': 3}


@pytest.mark.parametrize('value', ['all', '"all"', 'null', 'true', '3', 'prefix ["zone_1"]'])
def test_scalar_strings_and_prose_are_not_inferred(value):
    result = parse('scout', json.dumps({'route': value}))
    assert result['arguments']['route'] == value
    assert 'argument_repairs' not in result


def test_damaged_or_ambiguous_json_is_left_invalid():
    result = parse('train', '{"target":"marine","count":')
    assert '_raw' in result['arguments']
    result = parse('train', '{"target":"marine","count":"2 units"}')
    assert result['arguments']['count'] == '2 units'
    result = parse('build', '{"target":"marine,}"}')
    assert result['arguments']['target'] == 'marine,}'


@pytest.mark.parametrize('race,unit', [('terran', 'marine'), ('protoss', 'zealot'), ('zerg', 'roach')])
def test_numeric_arguments_follow_the_offered_schema(race, unit):
    for name, args in [('train', {'target': unit}), ('cancel', {'target_action': 'train', 'target': unit})]:
        result = parse(name, json.dumps({**args, 'count': '2'}), race)
        assert result['arguments'] == {**args, 'count': 2}
        assert result['argument_repairs']['paths'] == ['$.count']
    for name in ('dispatch_group', 'reinforce_group'):
        args = {'units': {unit: '3'}, 'source': 'group_0'}
        result = parse(name, args, race)
        assert result['arguments'] == {'units': {unit: 3}, 'source': 'group_0'}
        assert result['argument_repairs']['paths'] == ['$.units.' + unit]
    assert parse('advance', '{"seconds":" 2.5 "}', race)['arguments'] == {'seconds': 2.5}
    assert parse('advance', '{"seconds":"30"}', race)['arguments'] == {'seconds': 30}
    assert parse('advance', '{"seconds":"3e1"}', race)['arguments'] == {'seconds': 30}


@pytest.mark.parametrize('name,args', [
    ('train', {'target': 'marine', 'count': '1.5'}),
    ('train', {'target': 'marine', 'count': '2.0'}),
    ('train', {'target': 'marine', 'count': '0'}),
    ('advance', {'seconds': '-1'}), ('advance', {'seconds': '0'}),
    ('advance', {'seconds': 'NaN'}), ('advance', {'seconds': 'Infinity'}),
    ('advance', {'seconds': '1e999'}), ('advance', {'seconds': '30s'}),
    ('advance', {'seconds': '1e-999'}), ('advance', {'seconds': '30.0000000000000001'}),
    ('advance', {'seconds': True}), ('advance', {}),
])
def test_numeric_repair_keeps_invalid_requests_invalid(name, args):
    spec = next(s for s in tool_specs('terran') if s.name == name)
    assert validate_tool_arguments(spec, parse(name, args)['arguments']) is not None


def test_numeric_repair_preserves_identifiers_and_unknown_fields():
    args = {'target': '123', 'count': 2, 'extra': '30'}
    result = parse('train', args)
    assert result['arguments'] == args and 'argument_repairs' not in result
    assert parse('unknown', {'seconds': '30'})['arguments'] == {'seconds': '30'}


@pytest.mark.parametrize('calls', [None, ['bad'], {'name': 'train'}])
def test_bad_tool_envelopes_do_not_break_call_accounting(calls):
    assert _model_call({'tool_calls': calls})['status'] == 'ok'


def test_repaired_actions_and_original_arguments_are_recorded(tmp_path):
    results = iter([parse('scout', '{"route":"[\\"zone_1\\"]"}'),
                    parse('advance', '{"seconds":"5"}')])
    agent = create_agent(call_llm=lambda messages, **kwargs: {'content': '', 'model': 'test',
        'tool_calls': [next(results)]}, verbose=False)
    env = Environment('fake', record_dir=tmp_path)
    try:
        info = run_episode(env, agent, EpisodeConfig(game_time_limit_seconds=5))
        path = env.record_path
    finally:
        env.close()
    assert info['end_reason'] == 'time_limit'
    metrics = json.loads((path/'metrics.json').read_text(encoding='utf-8'))
    repairs = metrics['model_calls'][0]['tool_argument_repairs']
    assert repairs[0]['original_arguments'] == '{"route":"[\\"zone_1\\"]"}'
    assert repairs[0]['repaired_arguments'] == {'route': ['zone_1']}
    advance = metrics['model_calls'][1]['tool_argument_repairs'][0]
    assert advance['original_arguments'] == '{"seconds":"5"}'
    assert advance['repaired_arguments'] == {'seconds': 5}


def test_repeat_queries_get_frozen_state_reminder_without_automatic_actions(tmp_path):
    seen = []
    names = iter(['query_army_state', 'query_army_state', 'advance'])
    def provider(messages, **kwargs):
        seen.append(deepcopy(messages))
        name = next(names)
        return {'content': '', 'tool_calls': [{'id': str(len(seen)), 'name': name,
                 'arguments': {'seconds': 5} if name == 'advance' else {}}]}
    env = Environment('fake', record_dir=tmp_path)
    try:
        run_episode(env, create_agent(call_llm=provider, verbose=False),
                    EpisodeConfig(game_time_limit_seconds=5))
    finally:
        env.close()
    assert seen[2][-1]['content'] == 'query_army_state already answered at 00:00. No new data until advance.'
    assert seen[2][-3]['content'] == seen[1][-1]['content']
    assert seen[1][-1]['content'] not in seen[2][-1]['content']
    assert all('dispatch_group' not in m.get('content', '') for m in seen[2] if m['role'] == 'tool')


def test_query_receipt_keeps_changed_results_and_other_zones():
    from agents.react_agent.agent import query_receipt
    from sc2bench_env.interface.tools import ToolCall, ToolResult
    seen = {}
    a = ToolCall("query_zone_state", {"zone_ids": ["zone_1"]})
    b = ToolCall("query_zone_state", {"zone_ids": ["zone_2"]})
    ok = ToolResult(status="ok", data={})
    assert query_receipt(seen, a, ok, "clear") == "clear"
    assert query_receipt(seen, b, ok, "clear") == "clear"
    assert query_receipt(seen, a, ok, "occupied") == "occupied"
    assert query_receipt(seen, a, ok, "occupied") == "query_zone_state already answered. Same result."
    assert query_receipt({}, a, ok, "occupied") == "occupied"
