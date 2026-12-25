"""ReAct gameplay instructions and tool presentation for native and MCP clients."""
from __future__ import annotations

import json
from dataclasses import replace

from sc2bench_env.interface.observation_text import time_clock
from sc2bench_env.interface.platform_prompt import default_prompt_parts
from sc2bench_env.interface.platform_rules import DECISION_SNAPSHOT_RULES, PLANNING_RULES


STRATEGIC_GUIDANCE = """- Development. Weigh the future gains from workers, expansion, production facilities and upgrades against the forces you can field before the next likely engagement.
- Scouting. Use evidence of enemy expansion, technology and troop movements to adapt your plan. Consider how recent and complete that information is.
- Combat. Compare the forces each side can bring to the objective, accounting for unit matchups, defensive positions and reinforcement times. Reassess after losses on either side."""


REACT_INTERACTION = (
    f"{DECISION_SNAPSHOT_RULES}\n"
    "- You may call multiple queries and actions in one reply. Review the returned results and adjust your plan as needed. "
    "After reviewing the plan, call advance alone in a separate reply, even if some goals must wait or no new actions are needed."
)
REACT_GUIDANCE = (
    "At each decision step, assess the current observation, recent actions and feedback. "
    f"{PLANNING_RULES} "
    "Before the first tool call, briefly state your intended action and its rationale. "
    "Use native tool calls for actions."
)
DECISION_REMINDER = "Before calling tools, summarize your decision and why in one sentence."
ADVANCE_DESCRIPTION = (
    "Submit all staged actions and advance the game by up to the specified duration. "
    "Call advance as the only tool in a reply after reviewing the current plan. "
    "Consider how quickly the situation may change when choosing the interval. "
    "Shorter intervals allow earlier responses to enemy contact, losses, and reinforcement needs."
)


def react_prompt_parts(race: str, *, strategic_guidance: bool = False):
    return replace(
        default_prompt_parts(race, role="You are an expert StarCraft II player"),
        tool_interaction=REACT_INTERACTION,
        strategic_guidance=STRATEGIC_GUIDANCE if strategic_guidance else "",
        decision_guidance=REACT_GUIDANCE,
    )


def query_receipt(seen, call, result, rendered):
    """Only abbreviate identical successful reads within the current decision."""
    if result.status != "ok" or not call.name.startswith("query_"):
        return rendered
    key = (call.name, json.dumps(call.arguments, sort_keys=True))
    if seen.get(key) == rendered:
        timestamp = (result.data or {}).get("as_of_game_time")
        if timestamp is None:
            return f"{call.name} already answered. Same result."
        return f"{call.name} already answered at {time_clock(timestamp)}. No new data until advance."
    seen[key] = rendered
    return rendered
