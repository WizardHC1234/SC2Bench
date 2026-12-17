"""Zero-shot native-tool adaptation of the author's ReAct interaction loop."""
import argparse
from dataclasses import replace
import hashlib

from sc2bench_env.interface.platform_prompt import default_prompt_parts


_INVESTMENT = "- Investment. Expansions, production facilities and upgrades take time to pay off. Weigh their future benefits against the units you could field before the next likely engagement."
_SCOUTING_AND_COMBAT = """- Scouting. Use scouting to check enemy expansion, technology and troop movements. Consider how much of the map you have seen and how recently. An empty route may still lead to a defended position.
- Attack and defense. Compare the forces each side can bring to the objective, including unit matchups, defensive positions and reinforcements. Reassess opportunities after a battle."""

PLANNING_GUIDANCE = f"{_INVESTMENT}\n{_SCOUTING_AND_COMBAT}"
STRATEGIC_GUIDANCE = """- Development. Weigh the future gains from workers, expansion, production facilities and upgrades against the forces you can field before the next likely engagement.
- Scouting. Use evidence of enemy expansion, technology and troop movements to adapt your plan. Consider how recent and complete that information is.
- Combat. Compare the forces each side can bring to the objective, accounting for unit matchups, defensive positions and reinforcement times. Reassess after losses on either side."""


def add_guidance_argument(parser):
    parser.add_argument("--strategic-guidance", action=argparse.BooleanOptionalAction, default=False,
                        help="Include general strategic guidance in planning and gameplay (default: disabled)")


def guidance_settings(enabled, *, text=STRATEGIC_GUIDANCE):
    return {"strategic_guidance": enabled,
            "strategic_guidance_sha256": hashlib.sha256(text.encode()).hexdigest() if enabled else None}


REACT_GUIDANCE = (
    "Reason about the current observation, interaction history and tool results when deciding what to do "
    "next. You may reason before acting, or act directly when the next action is clear. Any reasoning in "
    "message content MUST be enclosed within <think> and </think> tags. Use native tool calls for actions."
)
POLICY_GUIDANCE = (
    "Follow the strategy below as your primary plan throughout the match. "
    "At each decision, compare the current observation and pending orders with the plan's "
    "goals for this stage. Prioritize actions that close gaps, including missing prerequisites. "
    "Verify the stated conditions before committing to an attack. "
    "Adjust the plan when the observed situation requires it, and resume it when feasible."
)
NO_TOOLS = (
    "The reply contained neither analysis nor a tool call. "
    "Continue from the current observation."
)


def planning_prompt_parts(race: str, *, strategic_guidance: bool = False):
    return replace(
        default_prompt_parts(race, role="During play, you will be"),
        strategic_guidance=PLANNING_GUIDANCE if strategic_guidance else "",
    )


def react_prompt_parts(race: str, *, strategic_guidance: bool = False):
    return replace(
        default_prompt_parts(race, role="You are an expert StarCraft II player"),
        strategic_guidance=STRATEGIC_GUIDANCE if strategic_guidance else "",
        decision_guidance=REACT_GUIDANCE,
    )
