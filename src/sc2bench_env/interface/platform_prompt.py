"""Neutral prompt modules. Harnesses may replace a part without copying the rest."""
from __future__ import annotations


from dataclasses import dataclass

from sc2bench_env.interface.platform_rules import (
    AGENT_GUIDANCE,
    ARMY_RULES,
    CONTROL_RULES,
    EXECUTION_RULES,
    GAME_BACKGROUND,
    GAME_RULES,
    INTERACTION_RULES,
    PLANNING_RULES,
    PROTOSS_CONTROL_RULES,
    PROTOSS_GAME_RULES,
    PROTOSS_ROLE_RULES,
    ROLE_RULES,
    ZERG_CONTROL_RULES,
    ZERG_GAME_RULES,
    ZERG_ROLE_RULES,
)
from sc2bench_env.interface.races import require_supported_own_race


@dataclass(frozen=True)
class PromptParts:
    role_and_objective: str
    game_rules: str
    observation_rules: str
    tool_interaction: str
    execution_rules: str
    decision_guidance: str
    strategic_guidance: str = ""


def default_prompt_parts(
    race: str = "terran", *, role: str = "You are an autonomous StarCraft II agent",
) -> PromptParts:
    """Platform contract with a replaceable player role and decision guidance.

    Sections 1–5 and the user-message decision request are the platform
    contract. decision_guidance is default advice a harness may replace.
    """
    require_supported_own_race(race)
    from sc2bench_env.catalog.knowledge import bound_snapshot
    from sc2bench_env.catalog.registry import render_observation_guide

    game_version = bound_snapshot()["manifest"]["game_version"]
    if race == "protoss":
        objective = PROTOSS_ROLE_RULES
        execution = PROTOSS_CONTROL_RULES + "\n" + PLANNING_RULES + "\n" + EXECUTION_RULES + "\n" + ARMY_RULES
        game = PROTOSS_GAME_RULES
    elif race == "zerg":
        objective = ZERG_ROLE_RULES
        execution = ZERG_CONTROL_RULES + "\n" + PLANNING_RULES + "\n" + EXECUTION_RULES + "\n" + ARMY_RULES
        game = ZERG_GAME_RULES
    else:
        objective = ROLE_RULES
        execution = CONTROL_RULES + "\n" + PLANNING_RULES + "\n" + EXECUTION_RULES + "\n" + ARMY_RULES
        game = GAME_RULES
    return PromptParts(
        role_and_objective=(
            f"{role} controlling {race} through SC2Bench.\n"
            f"{objective.strip()}\nGame version: StarCraft II {game_version}."
        ),
        game_rules=GAME_BACKGROUND.strip() + "\n\n" + game.strip(),
        observation_rules=render_observation_guide().strip(),
        tool_interaction=INTERACTION_RULES.strip(),
        execution_rules=execution.strip(),
        decision_guidance=AGENT_GUIDANCE.strip(),
    )


def render_prompt(parts: PromptParts) -> str:
    sections = [
        ("1. Role and objective", parts.role_and_objective),
        ("2. Game basics", parts.game_rules),
        ("3. Reading Observation", parts.observation_rules),
        ("4. Tool interaction", parts.tool_interaction),
        ("5. Platform execution model", parts.execution_rules),
    ]
    if parts.strategic_guidance:
        sections.append(("6. Strategic guidance", parts.strategic_guidance))
    sections.append((f"{len(sections) + 1}. Decision guidance", parts.decision_guidance))
    return "\n\n".join(f"{heading}\n{body.rstrip()}" for heading, body in sections) + "\n"


def prompt_part_hashes(parts: PromptParts) -> dict[str, str]:
    import hashlib

    hashes = {
        name: hashlib.sha256(getattr(parts, name).encode("utf-8")).hexdigest()
        for name in (
            "role_and_objective", "game_rules", "observation_rules",
            "tool_interaction", "execution_rules", "decision_guidance",
        )
    }
    if parts.strategic_guidance:
        hashes["strategic_guidance"] = hashlib.sha256(parts.strategic_guidance.encode("utf-8")).hexdigest()
    return hashes
