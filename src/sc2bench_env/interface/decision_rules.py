"""Single-source decision field rules for Schema + parser.

Owns required / optional / forbidden fields for each action verb.
`decision_json_schema()` and `parse_decision()` both consume these definitions
so they cannot drift apart.
"""
from __future__ import annotations


import math
import re
from dataclasses import dataclass
from difflib import get_close_matches
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from sc2bench_env.interface.races import require_supported_own_race


def _unsupported_name(kind: str, name: str, choices: Sequence[str]) -> str:
    candidates = get_close_matches(name, list(choices), n=3)
    suffix = f"; closest valid: {', '.join(candidates)}" if candidates else ""
    return f"unsupported {kind} {name!r}{suffix}"

COMBAT_STYLES: Tuple[str, ...] = ("attack", "defend", "clear")
# Canonical runtime verbs after public ToolCall names have been normalized.
# Public names such as attack_group and retreat_group live in tools.ACTION_TOOLS.
INTERNAL_ACTION_VERBS: Tuple[str, ...] = (
    "build",
    "train",
    "research",
    "cancel",
    "scan",
    "call_mule",
    "supply_drop",
    "chrono_boost",
    "inject_larva",
    "spawn_creep_tumor",
    "scout",
    "morph_townhall",
    "combat",
    "merge_groups",
    "retreat",
    "advance",
)
# Compatibility alias for callers that consume the normalized runtime contract.
ACTION_VERBS = INTERNAL_ACTION_VERBS

from sc2bench_env.catalog.registry import decision_examples, dispatchable_unit_names, known_target_names

ZONE_PATTERN = r"^zone_[A-Za-z0-9_]+$"
# Town hall object ids: townhall_<n>, stable for the session.
STRUCTURE_ID_PATTERN = r"^townhall_[A-Za-z0-9_]+$"
GROUP_PATTERN = r"^group_[1-9][0-9]*$"
ANY_GROUP_PATTERN = r"^group_(?:0|[1-9][0-9]*)$"

# Model JSON must never include these keys on any entry.
GLOBAL_FORBIDDEN_FIELDS: Tuple[str, ...] = ("action_id",)


@dataclass(frozen=True)
class VerbFieldRule:
    """Allowlisted fields for one action verb (besides discriminant `action`)."""

    verb: str
    required: Tuple[str, ...] = ()
    optional: Tuple[str, ...] = ()

    @property
    def allowed(self) -> frozenset[str]:
        return frozenset(("action",) + self.required + self.optional)


INTERNAL_VERB_FIELD_RULES: Dict[str, VerbFieldRule] = {
    "build": VerbFieldRule("build", required=("target",)),
    "train": VerbFieldRule("train", required=("target", "count")),
    "research": VerbFieldRule("research", required=("target",)),
    "cancel": VerbFieldRule(
        "cancel", required=("target_action", "target"), optional=("count",)
    ),
    "scan": VerbFieldRule("scan", required=("target",)),
    "call_mule": VerbFieldRule("call_mule"),
    "supply_drop": VerbFieldRule("supply_drop"),
    "chrono_boost": VerbFieldRule("chrono_boost"),
    "inject_larva": VerbFieldRule("inject_larva"),
    "spawn_creep_tumor": VerbFieldRule("spawn_creep_tumor"),
    "scout": VerbFieldRule("scout", required=("route",)),
    "morph_townhall": VerbFieldRule("morph_townhall", required=("target", "to")),
    "combat": VerbFieldRule(
        "combat", optional=("style", "target", "units", "group", "source", "destination")
    ),
    "merge_groups": VerbFieldRule("merge_groups", required=("destination", "sources")),
    "retreat": VerbFieldRule("retreat", required=("group",), optional=("method", "target")),
    "advance": VerbFieldRule("advance", required=("seconds",)),
}
# Compatibility alias. This table intentionally describes internal entries,
# not the public tool surface.
VERB_FIELD_RULES = INTERNAL_VERB_FIELD_RULES


class DecisionSchemaError(ValueError):
    """Raised when a decision fails shared Schema/field rules."""


def _unknown_keys(raw: Mapping[str, Any], allowed: Iterable[str]) -> List[str]:
    allowed_set = set(allowed)
    return sorted(str(key) for key in raw.keys() if key not in allowed_set)


def reject_forbidden_global_fields(raw: Mapping[str, Any], *, where: str) -> None:
    for key in GLOBAL_FORBIDDEN_FIELDS:
        if key in raw:
            raise DecisionSchemaError(
                f"{where}: {key} is harness-only; use Environment.step(retry_ids=...)"
            )


def reject_unknown_fields(raw: Mapping[str, Any], rule: VerbFieldRule) -> None:
    unknown = _unknown_keys(raw, rule.allowed)
    if unknown:
        raise DecisionSchemaError(
            f"{rule.verb} rejects unknown fields {unknown}; allowed={sorted(rule.allowed)}"
        )


def require_fields(raw: Mapping[str, Any], rule: VerbFieldRule) -> None:
    missing = [name for name in rule.required if name not in raw]
    if missing:
        raise DecisionSchemaError(f"{rule.verb} missing required fields {missing}")


def validate_entry_fields(raw: Mapping[str, Any], *, index: int, race: str = "terran") -> str:
    """Validate one already-parsed internal entry; return its action verb."""
    try:
        require_supported_own_race(race)
    except ValueError as exc:
        raise DecisionSchemaError(str(exc)) from exc
    if not isinstance(raw, Mapping):
        raise DecisionSchemaError(f"entry[{index}] must be an object")
    reject_forbidden_global_fields(raw, where=f"entry[{index}]")
    verb = str(raw.get("action") or "").strip().lower()
    internal = raw
    if verb == "wait":
        raise DecisionSchemaError(
            "wait is no longer supported; end with "
            '{"name":"advance","arguments":{"seconds":<positive_number>}}'
        )
    rule = VERB_FIELD_RULES.get(verb)
    if rule is None:
        raise DecisionSchemaError(_unsupported_name(
            "action", verb, ACTION_VERBS,
        ))
    reject_unknown_fields(internal, rule)
    require_fields(internal, rule)
    _validate_entry_values(internal, verb=verb, index=index, race=race)
    return verb


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_entry_values(raw: Mapping[str, Any], *, verb: str, index: int, race: str) -> None:
    where = f"entry[{index}]"
    if verb == "build":
        target = raw.get("target")
        if not isinstance(target, str) or not target.strip():
            raise DecisionSchemaError(f"{where}.target must be a non-empty string")
        count = raw.get("count")
        if count is not None and (
            not isinstance(count, int) or isinstance(count, bool) or count < 1
        ):
            raise DecisionSchemaError(
                f"{where}.count must be a positive integer when provided"
            )
        normalized = target.strip().lower()
        if normalized in {"orbital_command", "planetary_fortress"}:
            raise DecisionSchemaError(
                f"use morph_townhall with a structures[].id to morph {normalized}; "
                'example: {"name":"morph_townhall","arguments":{"target":"townhall_0","to":"orbital_command"}}'
            )
        if normalized in {"lair", "hive"}:
            raise DecisionSchemaError(
                f"use morph_townhall with a structures[].id to morph {normalized}; "
                '{"name":"morph_townhall","arguments":{"target":"townhall_0","to":"lair"}}'
            )
        if normalized not in known_target_names("build", race=race):
            raise DecisionSchemaError(_unsupported_name(
                "build target", normalized, known_target_names("build", race=race),
            ))
    elif verb == "train":
        target = raw.get("target")
        count = raw.get("count")
        if not isinstance(target, str) or not target.strip():
            raise DecisionSchemaError(f"{where}.target must be a non-empty string")
        if not _is_positive_int(count):
            raise DecisionSchemaError(f"{where}.count must be a positive integer")
        normalized = target.strip().lower()
        if normalized not in known_target_names("train", race=race):
            raise DecisionSchemaError(_unsupported_name(
                "train target", normalized, known_target_names("train", race=race),
            ))
    elif verb == "research":
        target = raw.get("target")
        if not isinstance(target, str) or not target.strip():
            raise DecisionSchemaError(f"{where}.target must be a non-empty string")
        normalized = target.strip().lower()
        if normalized not in known_target_names("research", race=race):
            raise DecisionSchemaError(_unsupported_name(
                "research target", normalized,
                known_target_names("research", race=race),
            ))
    elif verb == "cancel":
        target_action = raw.get("target_action")
        target = raw.get("target")
        if not isinstance(target_action, str) or target_action.strip().lower() not in {
            "build",
            "train",
            "research",
            "morph_townhall",
        }:
            raise DecisionSchemaError(
                f"{where}.target_action must be build, train, research, or morph_townhall"
            )
        if not isinstance(target, str) or not target.strip():
            raise DecisionSchemaError(f"{where}.target must be a non-empty string")
    elif verb == "scan":
        target = raw.get("target")
        if not isinstance(target, str) or not re.match(ZONE_PATTERN, target.strip().lower()):
            raise DecisionSchemaError(f"{where}.target must be a zone_id")
    elif verb == "scout":
        route = raw.get("route")
        if route == "all":
            return
        if not isinstance(route, Sequence) or isinstance(route, (str, bytes)) or not route:
            raise DecisionSchemaError(
                f'{where}.route must be a non-empty JSON array of zone_ids, or the string "all"; '
                'pass the array directly, not a quoted JSON-encoded array'
            )
        for item in route:
            if not isinstance(item, str) or not re.match(ZONE_PATTERN, item.strip().lower()):
                raise DecisionSchemaError(f"{where}.route items must be zone_ids")
    elif verb == "morph_townhall":
        target = raw.get("target")
        to = raw.get("to")
        if not isinstance(target, str) or not re.match(STRUCTURE_ID_PATTERN, target.strip()):
            raise DecisionSchemaError(
                f"{where}.target must be a structures[].id such as townhall_0"
            )
        if not isinstance(to, str) or to.strip().lower() not in known_target_names("morph_townhall", race=race):
            raise DecisionSchemaError(
                f"{where}.to must be one of {list(known_target_names('morph_townhall', race=race))}"
            )
    elif verb == "retreat":
        if not isinstance(raw.get("group"), str) or not re.fullmatch(GROUP_PATTERN, raw["group"]):
            raise DecisionSchemaError(f"{where}.group must reference an outbound group such as group_1, not group_0; use the full quoted ID, not a numeric index; received {raw.get('group')!r}")
        method = raw.get("method", "move")
        if "target" in raw:
            if not isinstance(raw["target"], str) or not re.fullmatch(ZONE_PATTERN, raw["target"]):
                raise DecisionSchemaError(f"{where}.target must be a zone_id")
            if method == "recall":
                raise DecisionSchemaError(f"{where}.method recall returns home and takes no target")
        if method not in {"move", "recall"}:
            raise DecisionSchemaError(f"{where}.method must be move or recall")
        if method == "recall" and race != "protoss":
            raise DecisionSchemaError(f"{where}.method recall is only available for protoss")
    elif verb == "combat":
        style = raw.get("style")
        target = raw.get("target")
        units = raw.get("units")
        has_group = "group" in raw
        has_units = "units" in raw
        has_order = "style" in raw or "target" in raw
        source = raw.get("source")
        destination = raw.get("destination")
        is_transfer = destination is not None
        if is_transfer:
            if not (source is not None and destination is not None and has_units):
                raise DecisionSchemaError(
                    f"{where}: a transfer requires source, destination and units"
                )
            if has_group or has_order:
                raise DecisionSchemaError(
                    f"{where}: a transfer uses only source, destination and units"
                )
        elif has_group and has_units:
            if has_order:
                raise DecisionSchemaError(f"{where}: reinforcement uses only group and units")
        elif has_group:
            if not ("style" in raw and ("target" in raw or style == "clear")):
                raise DecisionSchemaError(f"{where}: retargeting requires style, target and group")
        elif has_units:
            if not ("style" in raw and ("target" in raw or style == "clear")):
                raise DecisionSchemaError(f"{where}: creating a group requires style, target and units")
        else:
            raise DecisionSchemaError(f"{where}: combat must create, retarget or reinforce a group")
        if has_group and (
            not isinstance(raw["group"], str)
            or not re.fullmatch(GROUP_PATTERN, raw["group"])
        ):
            raise DecisionSchemaError(f"{where}.group must reference an outbound group such as group_1, not group_0; use the full quoted ID, not a numeric index; received {raw['group']!r}")
        if source is not None and (
            not isinstance(source, str)
            or not re.fullmatch(ANY_GROUP_PATTERN, source)
        ):
            raise DecisionSchemaError(
                f"{where}.source must be group_0 or an outbound group ID"
            )
        if destination is not None and (
            not isinstance(destination, str)
            or not re.fullmatch(ANY_GROUP_PATTERN, destination)
        ):
            raise DecisionSchemaError(
                f"{where}.destination must be group_0 or an outbound group ID"
            )
        if has_order:
            if not isinstance(style, str) or style.strip().lower() not in COMBAT_STYLES:
                raise DecisionSchemaError(f"{where}.style must be one of {list(COMBAT_STYLES)}")
            if style == "clear" and "target" in raw:
                raise DecisionSchemaError(f"{where}: clear mode does not take a target")
            if style != "clear" and (not isinstance(target, str) or not re.match(ZONE_PATTERN, target.strip().lower())):
                raise DecisionSchemaError(f"{where}.target must be a zone_id string copied from Observation, not a numeric index; received {target!r}")
        if not isinstance(units, Mapping) or not units:
            if has_group and not has_units:
                return
            raise DecisionSchemaError(f"{where}.units must be a non-empty object")
        allowed_units = set(dispatchable_unit_names(race=race))
        for unit_name, count in units.items():
            if not isinstance(unit_name, str) or unit_name.strip().lower() not in allowed_units:
                raise DecisionSchemaError(
                    f"{where}.units keys must be dispatchable units; "
                    f"got {unit_name!r}"
                )
            if not _is_positive_int(count):
                raise DecisionSchemaError(
                    f"{where}.units[{unit_name!r}] must be a positive integer"
                )
    elif verb == "merge_groups":
        destination = raw.get("destination")
        sources = raw.get("sources")
        if not isinstance(destination, str) or not re.fullmatch(GROUP_PATTERN, destination):
            raise DecisionSchemaError(f"{where}.destination must be an outbound group ID")
        if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or not sources:
            raise DecisionSchemaError(f"{where}.sources must be a non-empty array of outbound group IDs")
        if len(set(sources)) != len(sources):
            raise DecisionSchemaError(f"{where}.sources must not contain duplicates")
        for source in sources:
            if not isinstance(source, str) or not re.fullmatch(GROUP_PATTERN, source):
                raise DecisionSchemaError(f"{where}.sources must contain outbound group IDs")
            if source == destination:
                raise DecisionSchemaError(f"{where}.sources must not include destination")
    elif verb == "advance":
        seconds = raw.get("seconds")
        if not _is_number(seconds) or seconds <= 0:
            raise DecisionSchemaError(f"{where}.seconds must be a positive number")


def validate_batch_shape(raw_actions: Sequence[Mapping[str, Any]] | None, *, race: str = "terran") -> None:
    """Batch-level rules that JSON Schema items alone cannot express."""
    if raw_actions is None:
        raise DecisionSchemaError("decision must be a JSON array ending with advance")
    if not isinstance(raw_actions, Sequence) or isinstance(raw_actions, (str, bytes)):
        raise DecisionSchemaError("decision must be a JSON array")
    if len(raw_actions) < 1:
        raise DecisionSchemaError("decision must include a trailing advance")

    verbs: List[str] = []
    for index, entry in enumerate(raw_actions):
        verbs.append(validate_entry_fields(entry, index=index, race=race))

    if verbs[-1] != "advance":
        raise DecisionSchemaError("decision must end with exactly one advance action")
    if any(verb == "advance" for verb in verbs[:-1]):
        raise DecisionSchemaError("advance is only allowed as the final decision entry")


def _string_enum(values: Sequence[str]) -> Dict[str, Any]:
    return {"type": "string", "enum": list(values)}


def _zone_string() -> Dict[str, Any]:
    return {"type": "string", "pattern": ZONE_PATTERN}


def _structure_id_string() -> Dict[str, Any]:
    return {"type": "string", "pattern": STRUCTURE_ID_PATTERN}


def action_tool_argument_schema(verb: str) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Compact argument schema for one Action Tool. No catalog enums."""
    rule = VERB_FIELD_RULES[verb]
    properties: Dict[str, Any] = {
        "build": {"target": {"type": "string"}},
        "train": {
            "target": {"type": "string"},
            "count": {"type": "integer", "minimum": 1},
        },
        "research": {"target": {"type": "string"}},
        "cancel": {
            "target_action": {"type": "string", "enum": ["build", "train", "research", "morph_townhall"]},
            "target": {"type": "string"},
            "count": {"type": "integer", "minimum": 1},
        },
        "scan": {"target": {"type": "string"}},
        "call_mule": {},
        "supply_drop": {},
        "chrono_boost": {},
        "inject_larva": {},
        "spawn_creep_tumor": {},
        "scout": {
            "route": {
                # Some XML tool parsers default missing top-level type to
                # string without consulting oneOf. Keep the equivalent type
                # union explicit so route arrays survive provider conversion.
                "type": ["array", "string"],
                "description": 'An ordered array of zone IDs or the string "all".',
                "oneOf": [
                    {"type": "string", "const": "all"},
                    {"type": "array", "minItems": 1, "items": {"type": "string"}},
                ],
            }
        },
        "morph_townhall": {
            "target": {"type": "string", "description": "town hall id from Observation, such as townhall_0"},
            "to": {"type": "string", "description": "morph name"},
        },
        "combat": {
            "style": {"type": "string", "enum": list(COMBAT_STYLES)},
            "target": {"type": "string"},
            "units": {
                "type": "object",
                "description": "free unit name to count, dispatched from group_0",
                "additionalProperties": {"type": "integer", "minimum": 1},
            },
            "group": {"type": "string", "description": "existing outbound group ID"},
        },
        "merge_groups": {
            "destination": {"type": "string", "description": "outbound group that keeps its ID and order"},
            "sources": {
                "type": "array", "minItems": 1, "uniqueItems": True,
                "items": {"type": "string"},
            },
        },
        "retreat": {
            "target": _zone_string(),
            "group": {"type": "string", "description": "existing outbound group ID"},
            "method": {"type": "string", "enum": ["move", "recall"], "description": "move, or recall on Protoss"},
        },
        "advance": {"seconds": {"type": "number", "exclusiveMinimum": 0}},
    }[verb]
    return properties, rule.required


def _tool_call_object_schema(
    verb: str,
    *,
    properties: Dict[str, Any],
    required: Sequence[str],
) -> Dict[str, Any]:
    return {
        "type": "object",
        "required": ["name", "arguments"],
        "properties": {
            "name": {"type": "string", "const": verb},
            "arguments": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
        "additionalProperties": False,
    }


def army_order_argument_schema(name: str) -> Dict[str, Any]:
    """Shared public schema for a fixed objective or continuous map clearing."""
    target = {"type": "string", "pattern": ZONE_PATTERN,
              "description": "zone_id from Observation; omit in clear mode"}
    if name == "dispatch_group":
        common = {
            "source": {"type": "string", "pattern": ANY_GROUP_PATTERN},
            "units": {"type": "object", "minProperties": 1,
                      "additionalProperties": {"type": "integer", "minimum": 1}},
            "order": {"type": "string", "enum": ["attack", "defend"]},
        }
    else:
        common = {"group": {"type": "string", "pattern": GROUP_PATTERN}}
    fixed = {"type": "object", "properties": {**common, "target": target},
             "required": [*common, "target"], "additionalProperties": False}
    clearing = {**common, "mode": {"type": "string", "enum": ["clear"],
                                   "description": "continuously search for and attack enemy structures"}}
    if name == "dispatch_group":
        clearing["order"] = {"type": "string", "enum": ["attack"]}
    return {
        "type": "object", "properties": {**common, "target": target, "mode": clearing["mode"]},
        "required": list(common), "additionalProperties": False,
        "oneOf": [fixed, {"type": "object", "properties": clearing,
                          "required": list(clearing), "additionalProperties": False}],
    }


def decision_json_schema(*, race: str = "terran") -> Dict[str, Any]:
    """Platform-owned JSON Schema for one NormalizedToolCall array (draft-07)."""
    require_supported_own_race(race)
    build_targets = list(known_target_names("build", race=race))
    train_targets = list(known_target_names("train", race=race))
    research_targets = list(known_target_names("research", race=race))
    morph_targets = list(known_target_names("morph_townhall", race=race))

    item_schemas = [
        _tool_call_object_schema(
            "build",
            properties={"target": _string_enum(build_targets)},
            required=("target",),
        ),
        _tool_call_object_schema(
            "train",
            properties={
                "target": _string_enum(train_targets),
                "count": {"type": "integer", "minimum": 1},
            },
            required=("target", "count"),
        ),
        _tool_call_object_schema(
            "research",
            properties={"target": _string_enum(research_targets)},
            required=("target",),
        ),
        _tool_call_object_schema(
            "cancel",
            properties={
                "target_action": {
                    "type": "string",
                    "enum": ["build", "train", "research", "morph_townhall"],
                },
                "target": {"type": "string", "minLength": 1},
                "count": {"type": "integer", "minimum": 1},
            },
            required=("target_action", "target"),
        ),
        _tool_call_object_schema(
            "scan",
            properties={"target": _zone_string()},
            required=("target",),
        ),
        _tool_call_object_schema("call_mule", properties={}, required=()),
        _tool_call_object_schema("supply_drop", properties={}, required=()),
        _tool_call_object_schema("chrono_boost", properties={}, required=()),
        _tool_call_object_schema("inject_larva", properties={}, required=()),
        _tool_call_object_schema("spawn_creep_tumor", properties={}, required=()),
        _tool_call_object_schema(
            "scout",
            properties={
                "route": {"oneOf": [
                    {"type": "string", "const": "all"},
                    {"type": "array", "minItems": 1, "items": _zone_string()},
                ]}
            },
            required=("route",),
        ),
        _tool_call_object_schema(
            "morph_townhall",
            properties={
                "target": _structure_id_string(),
                "to": _string_enum(morph_targets),
            },
            required=("target", "to"),
        ),
        _tool_call_object_schema(
            "retreat_group",
            properties={
                "target": _zone_string(),
                "group": {"type": "string", "pattern": GROUP_PATTERN},
                "method": {"type": "string", "enum": ["move", "recall"]},
            },
            required=("group",),
        ),
        _tool_call_object_schema(
            "dispatch_group",
            properties={
                "source": {"type": "string", "pattern": ANY_GROUP_PATTERN},
                "units": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": {"type": "integer", "minimum": 1},
                },
                "order": {"type": "string", "enum": list(COMBAT_STYLES)},
                "target": _zone_string(),
            },
            required=("source", "units", "order", "target"),
        ),
        _tool_call_object_schema(
            "attack_group",
            properties={
                "group": {"type": "string", "pattern": GROUP_PATTERN},
                "target": _zone_string(),
            },
            required=("group", "target"),
        ),
        _tool_call_object_schema(
            "defend_group",
            properties={
                "group": {"type": "string", "pattern": GROUP_PATTERN},
                "target": _zone_string(),
            },
            required=("group", "target"),
        ),
        _tool_call_object_schema(
            "reinforce_group",
            properties={
                "source": {"type": "string", "pattern": ANY_GROUP_PATTERN},
                "destination": {"type": "string", "pattern": ANY_GROUP_PATTERN},
                "units": {
                    "type": "object", "minProperties": 1,
                    "additionalProperties": {"type": "integer", "minimum": 1},
                },
            },
            required=("source", "destination", "units"),
        ),
        _tool_call_object_schema(
            "merge_groups",
            properties={
                "destination": {"type": "string", "pattern": GROUP_PATTERN},
                "sources": {
                    "type": "array", "minItems": 1, "uniqueItems": True,
                    "items": {"type": "string", "pattern": GROUP_PATTERN},
                },
            },
            required=("destination", "sources"),
        ),
        _tool_call_object_schema(
            "advance",
            properties={"seconds": {"type": "number", "exclusiveMinimum": 0}},
            required=("seconds",),
        ),
    ]
    item_schemas = [
        schema for schema in item_schemas
        if schema["properties"]["name"]["const"] not in {
            "scan", "call_mule", "supply_drop", "chrono_boost", "inject_larva", "spawn_creep_tumor", "morph_townhall",
        }
        or known_target_names(schema["properties"]["name"]["const"], race=race)
    ]

    for schema in item_schemas:
        name = schema["properties"]["name"]["const"]
        if name in {"dispatch_group", "attack_group"}:
            schema["properties"]["arguments"] = army_order_argument_schema(name)

    return {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "SC2BenchDecision",
        "type": "array",
        "minItems": 1,
        "items": {"oneOf": item_schemas},
        "examples": list(decision_examples(race=race)),
        "x-sc2bench-batch-rules": {
            "trailing_advance_required": True,
            "advance_only_at_end": True,
            "action_id_forbidden_in_model_json": True,
            "retry_ids_via": "Environment.step(..., retry_ids=[...])",
        },
        "x-sc2bench-targets": {
            "build": build_targets,
            "train": train_targets,
            "research": research_targets,
            "morph_townhall.to": morph_targets,
        },
    }


def schema_accepts_entry(raw: Mapping[str, Any], *, race: str = "terran") -> Optional[str]:
    """Return None if entry matches field rules; else an error message.

    Used by consistency tests. Semantic catalog checks still live in the parser.
    """
    try:
        validate_entry_fields(raw, index=0, race=race)
        return None
    except DecisionSchemaError as exc:
        return str(exc)
