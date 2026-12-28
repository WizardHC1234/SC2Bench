"""Run one two-player match with the same agents used in the AI benchmark."""
from __future__ import annotations

from pathlib import Path

from agents.react_agent.benchmark import atomic_json
from agents.react_agent.benchmark_runtime import PROJECT, agent_factory, startup_lock
from agents.react_agent.token_counting import DEFAULT_TRIGGER_TOKENS
from sc2bench_env.paths import resolve_record_dir
from sc2bench_env.versus import VersusMatch, run_versus
from sc2bench_env.versus.match import valid_versus_outcome


DEFAULT_BUDGET = dict(
    trigger_tokens=DEFAULT_TRIGGER_TOKENS, keep_recent_decisions=4,
    summary_max_tokens=1600, max_tool_rounds=200, api_timeout=600, api_attempts=5,
    api_retry_delay_seconds=1, max_consecutive_rejections=3, strategic_guidance=False,
)


class _Match(VersusMatch):
    def reset(self, config):
        # Only serialize SC2 startup. Ongoing matches use independent processes.
        temp = PROJECT / "temp"
        temp.mkdir(exist_ok=True)
        with startup_lock(temp):
            return super().reset(config)


def play_match(config, models, *, record_dir, options=None, skills=("none", "none"),
               max_decisions=500, backend="sharpy", verbose=False, cancel_event=None):
    """Each seat owns its client, history, audit ID, tools and compaction budget."""
    if len(models) != 2 or len(skills) != 2:
        raise ValueError("A versus match requires two seats")
    root = resolve_record_dir(record_dir)
    settings = {**DEFAULT_BUDGET, **(options or {}), "record_dir": str(root), "debug_logs": verbose}
    agents = [agent_factory(model, {**settings, "skill_name": skill})
              for model, skill in zip(models, skills)]
    cls = _Match if backend == "sharpy" else VersusMatch
    match = cls(backend=backend, record_dir=root)
    try:
        info = run_versus(match, *agents, config, max_decisions=max_decisions,
                          verbose=verbose, cancel_event=cancel_event)
    finally:
        match.close()
    seats = [
        {"player": i, "model_key": model.get("key", model["model_name"]),
         "model_name": model["model_name"], "temperature": model["temperature"],
         "skill": skills[i], "instance": agents[i].episode_instance,
         "reasoning_effort": model.get("reasoning_effort")}
        for i, model in enumerate(models)
    ]
    atomic_json(Path(info["record_dir"]) / "match.json", {
        "players": seats, "max_decisions": max_decisions,
        "settings": {**{k: settings[k] for k in DEFAULT_BUDGET},
                     "native_thinking": bool(settings.get("native_thinking"))},
        "valid_result": valid_versus_outcome(info),
    })
    return info
