"""Explicit input compatibility; the catalog/schema remain canonical-only."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from types import MappingProxyType
from typing import Any, Mapping

from sc2bench_env.catalog.registry import known_target_names
from sc2bench_env.interface.races import require_supported_own_race


# Add only reviewed, unambiguous aliases. Never guess from spelling similarity.
TARGET_ALIASES = MappingProxyType({
    "research": MappingProxyType({"stim_pack": "stimpack"}),
})


RACE_TARGET_ALIASES = MappingProxyType({
    "terran": TARGET_ALIASES,
    # ``warpgate`` remains the canonical build target.  Only research uses
    # the underscored catalog name, so this compatibility must stay verb-local.
    "protoss": MappingProxyType({
        "research": MappingProxyType({"warpgate": "warp_gate"}),
    }),
})


_SEPARATORS = str.maketrans("", "", "_- ")


@lru_cache(maxsize=32)
def _target_spellings(names: tuple[str, ...]) -> Mapping[str, str]:
    """Cache by the actual names, which can vary across game versions."""
    compact = {name: name.translate(_SEPARATORS) for name in names}
    counts = Counter(compact.values())
    return {key: name for name, key in compact.items() if counts[key] == 1}


def _catalog_name(names: tuple[str, ...], spelling: str) -> str:
    key = spelling.strip().lower().translate(_SEPARATORS)
    return _target_spellings(names).get(key, spelling)


def formatting_only(change: Mapping[str, Any]) -> bool:
    """Keep legacy spelling audits out of model-facing corrections."""
    return change.get("field") == "target" and (
        str(change.get("original")).strip().lower().translate(_SEPARATORS)
        == str(change.get("canonical")).translate(_SEPARATORS)
    )


def normalize_target_aliases(
    raw: Mapping[str, Any], *, index: int = 0, race: str = "terran",
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Copy an entry and resolve registered aliases without changing its fields."""
    require_supported_own_race(race)
    aliases = RACE_TARGET_ALIASES.get(race, {})
    entry = dict(raw)
    action = entry.get("action")
    if action == "scout" and entry.get("route") == ["all"]:
        entry["route"] = "all"
        return entry, ({
            "entry_index": index,
            "name": "scout",
            "field": "route",
            "original": ["all"],
            "canonical": "all",
        },)

    # Public army tools have one clear responsibility each.  Runtime and
    # Sharpy continue to consume the established combat/retreat tasks.
    units = entry.get("units")
    if action in {"dispatch_group", "reinforce_group", "combat"} and isinstance(units, Mapping):
        names = known_target_names("train", race=race)
        normalized = {
            _catalog_name(names, name) if isinstance(name, str) else name: count
            for name, count in units.items()
        }
        # Preserve colliding keys for validation instead of dropping a count.
        if len(normalized) == len(units):
            entry["units"] = normalized
    if action == "dispatch_group":
        entry["action"] = "combat"
        entry["style"] = entry.pop("order", None)
        if entry.pop("mode", None) == "clear":
            entry["style"] = "clear"
        return entry, ()
    if action in {"attack_group", "defend_group"}:
        entry["action"] = "combat"
        entry["style"] = "attack" if action == "attack_group" else "defend"
        if action == "attack_group" and entry.pop("mode", None) == "clear":
            entry["style"] = "clear"
        return entry, ()
    if action == "reinforce_group":
        entry["action"] = "combat"
        return entry, ()
    if action == "retreat_group":
        entry["action"] = "retreat"
        return entry, ()

    target = entry.get("target")
    if not isinstance(action, str) or not isinstance(target, str):
        return entry, ()
    action = action.strip().lower()
    verb = action
    if action == "cancel":
        target_action = entry.get("target_action")
        if not isinstance(target_action, str):
            return entry, ()
        verb = target_action.strip().lower()
    # Keep historical alias metadata for recordings. Ordinary formatting
    # variants are already captured by the raw and parsed calls.
    canonical = aliases.get(verb, {}).get(target.strip().lower())
    if canonical is None:
        if verb in {"build", "train", "research"}:
            entry["target"] = _catalog_name(known_target_names(verb, race=race), target)
        return entry, ()
    entry["target"] = canonical
    change = {"entry_index": index, "name": action, "field": "target",
              "original": target, "canonical": canonical}
    if action == "cancel":
        change["target_action"] = verb
    return entry, (change,)
