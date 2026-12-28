"""Zero-shot native-tool adaptation of the author's ReAct interaction loop."""
import argparse
from dataclasses import replace
import hashlib

from agents.llm_agent.tools import tool_schemas
from sc2bench_env.interface.platform_prompt import default_prompt_parts
from sc2bench_env.adapters.llm.react import (
    ADVANCE_DESCRIPTION, REACT_GUIDANCE, REACT_INTERACTION,
    STRATEGIC_GUIDANCE, react_prompt_parts,
)


_INVESTMENT = "- Investment. Expansions, production facilities and upgrades take time to pay off. Weigh their future benefits against the units you could field before the next likely engagement."
_SCOUTING_AND_COMBAT = """- Scouting. Use scouting to check enemy expansion, technology and troop movements. Consider how much of the map you have seen and how recently. An empty route may still lead to a defended position.
- Attack and defense. Compare the forces each side can bring to the objective, including unit matchups, defensive positions and reinforcements. Reassess opportunities after a battle."""

PLANNING_GUIDANCE = f"{_INVESTMENT}\n{_SCOUTING_AND_COMBAT}"


def add_guidance_argument(parser):
    parser.add_argument("--strategic-guidance", action=argparse.BooleanOptionalAction, default=False,
                        help="Include general strategic guidance in planning and gameplay (default: disabled)")


def guidance_settings(enabled, *, text=STRATEGIC_GUIDANCE):
    return {"strategic_guidance": enabled,
            "strategic_guidance_sha256": hashlib.sha256(text.encode()).hexdigest() if enabled else None}


ADVANCE_REMINDER = (
    "Last step, advance was rejected because it was bundled with other calls. "
    "Keep advance separate from every action and query."
)
POLICY_GUIDANCE = (
    "Follow the strategy below as your primary plan throughout the match. "
    "At each decision, compare the current observation and pending orders with the plan's "
    "goals for this stage. Prioritize actions that close gaps, including missing prerequisites. "
    "Verify the stated conditions before committing to an attack. "
    "Adjust the plan when the observed situation requires it, and resume it when feasible."
)
NO_TOOLS = (
    "No tool was called. Game time and orders are unchanged. "
    "Use a tool to continue, or call advance alone when ready."
)
REPEATED_READS = (
    "The last two replies repeated earlier queries. Use the results above to choose your next action. "
    "If your plan is ready, call advance alone."
)


def gameplay_tool_schemas(specs):
    schemas = tool_schemas(specs)
    for tool in schemas:
        function = tool["function"]
        if function["name"] == "advance":
            function["description"] = ADVANCE_DESCRIPTION
    return schemas


def planning_prompt_parts(race: str, *, strategic_guidance: bool = False):
    return replace(
        default_prompt_parts(race, role="During play, you will be"),
        tool_interaction=REACT_INTERACTION,
        strategic_guidance=PLANNING_GUIDANCE if strategic_guidance else "",
    )
