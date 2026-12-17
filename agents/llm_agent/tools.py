"""Example provider conversion from platform ToolSpec to OpenAI-style function tools."""
from __future__ import annotations


from typing import Any, Sequence

from sc2bench_env.interface.decision_rules import army_order_argument_schema
from sc2bench_env.interface.tools import ToolSpec, tool_specs


CLEAR_NOTE = (
    "Specify a target zone for ordinary attacks. Use mode=clear only for final cleanup "
    "to find surviving structures after the enemy's main positions have been eliminated."
)


def _model_parameters(spec: ToolSpec) -> dict[str, Any]:
    """Factor shared fields out of the two stock army orders for the model only."""
    params = dict(spec.parameters)
    if spec.name not in {"dispatch_group", "attack_group"}:
        return params
    # Preserve custom schemas. The platform validator still uses complete branches.
    if params != army_order_argument_schema(spec.name):
        return params
    params["oneOf"] = [{"required": ["target"]}, {"required": ["mode"]}]
    if spec.name == "dispatch_group":
        # Only attacks may omit a target and use clear mode.
        params["not"] = {"required": ["mode"], "properties": {"order": {"enum": ["defend"]}}}
    return params


def tool_schemas(source: str | Sequence[ToolSpec] = "terran", *, race: str | None = None) -> list[dict[str, Any]]:
    """Convert the specs the platform offered. A race string is only a test convenience."""
    if race is not None:
        source = race
    specs = tool_specs(source) if isinstance(source, str) else source
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": (f"{spec.description} {CLEAR_NOTE}"
                                if spec.name in {"dispatch_group", "attack_group"} else spec.description),
                "parameters": _model_parameters(spec),
            },
        }
        for spec in specs
    ]
