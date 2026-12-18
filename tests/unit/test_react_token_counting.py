"""The same reference input must trigger compaction on every model."""
import json

import pytest
import tiktoken

from agents.react_agent.compacting_agent import CompactingReActAgent
from agents.react_agent.token_counting import DEFAULT_TRIGGER_TOKENS, ReferenceTokenCounter


@pytest.mark.parametrize("args", [["--trigger-tokens", "0"], ["--conversation-mode", "per_decision"]])
def test_explicit_uncompressed_modes_still_use_the_plain_agent(args, capsys):
    from agents.react_agent.cli import main
    assert main(["--dry-run", *args]) == 0
    settings = json.loads(capsys.readouterr().out)
    assert settings["trigger_tokens"] == 0
    assert settings["reference_counter"] is None
    assert settings["agent"] == "agents.react_agent.ReActAgent"


def test_reference_encoding_includes_tools_and_literal_special_token_text():
    counter = ReferenceTokenCounter()
    messages = [
        {"role": "system", "content": "SC2"},
        {"role": "user", "content": "矿物 <|endoftext|>"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "train", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "Unstarted: 1"},
    ]
    tools = [{"type": "function", "function": {"name": "train"}}]
    encoded = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"))
    expected = len(tiktoken.get_encoding("o200k_base").encode(encoded, disallowed_special=()))
    assert counter(messages, tools) == expected
    assert counter(messages, []) < expected
    assert counter(messages, [dict(reversed(list(tools[0].items())))]) == expected


@pytest.mark.parametrize("size,expected", [(49151, False), (49152, True), (49153, True)])
def test_real_o200k_threshold_at_decision_start(size, expected):
    counter = ReferenceTokenCounter()
    tools = [{"type": "function", "function": {"name": "advance"}}]
    summaries = []

    def summarize(messages, tools):
        assert not tools
        summaries.append(messages)
        return {"content": "Earlier decision."}

    agent = CompactingReActAgent(
        lambda messages, tools: messages, summarize_llm=summarize, trigger_tokens=DEFAULT_TRIGGER_TOKENS,
        token_counter=counter, keep_recent_decisions=4, audit_dir=None, skill_name="none", verbose=False,
    )
    agent.messages = [{"role": "system", "content": "SC2"}]
    for i in range(6):
        agent.messages.append({"role": "user", "content": f"[Current Observation] {i}"})
        if i < 5:
            agent.messages.append({"role": "assistant", "content": "Plan"})
    agent.messages[2]["content"] += " x" * (size - counter(agent.messages, tools))
    assert counter(agent.messages, tools) == size
    agent._check_compaction = True
    sent = agent._invoke_llm(tools)
    assert bool(summaries) is expected
    assert sent[-9:] == agent.messages[-9:]
    assert (len(sent) < len(agent.messages)) is expected
