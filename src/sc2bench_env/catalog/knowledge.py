"""Load one client snapshot and answer static knowledge questions.

Numbers come from the snapshot. The overlay supplies labels, platform behavior
and attack targets for forms whose client data lacks standard attack stats.
"""
from __future__ import annotations


import json
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[3] / "data" / "sc2"
_MISSING = (
    "life", "shields", "energy", "weapon_name", "minimum_range",
    "target_restrictions", "movement_layer",
)


def _read(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _data_root() -> Path:
    return _ROOT


@lru_cache(maxsize=1)
def _platform() -> Dict[str, Any]:
    path = _data_root() / "common" / "platform_behavior.json"
    if not path.is_file():
        raise RuntimeError(f"Platform behavior overlay is missing: {path}")
    return _read(path)


@lru_cache(maxsize=1)
def _aliases() -> Dict[str, Any]:
    path = _data_root() / "common" / "aliases.json"
    if not path.is_file():
        raise RuntimeError(f"Knowledge aliases are missing: {path}")
    return _read(path)


@lru_cache(maxsize=None)
def _snapshot(folder: str) -> Dict[str, Any]:
    root = _data_root() / "snapshots" / folder
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Knowledge snapshot is missing: {root}")
    manifest = _read(manifest_path)
    units = list(_read(root / "units.json").get("units") or [])
    units.extend(_read(root / "buildings.json").get("buildings") or [])
    upgrades = list(_read(root / "upgrades.json").get("upgrades") or [])
    by_id = {int(row["unit_id"]): row for row in units}
    by_name = {str(row["name"]).upper(): row for row in units}
    upgrades_by_name = {str(row["name"]).upper(): row for row in upgrades}
    return {
        "folder": folder,
        "manifest": manifest,
        "by_id": by_id,
        "by_name": by_name,
        "upgrades_by_name": upgrades_by_name,
    }


def _profile(name: str) -> Dict[str, Any]:
    path = _data_root() / "profiles" / name
    if not path.is_file():
        raise RuntimeError(f"Knowledge profile is missing: {path}")
    return _read(path)


_ACTIVE_SNAPSHOT: ContextVar[Optional[Dict[str, Any]]] = ContextVar(
    "sc2bench_active_snapshot", default=None,
)


def _default_snapshot() -> Dict[str, Any]:
    """Offline default. A live session replaces this on its own thread."""
    profile = _profile("windows_retail.json")
    folder = profile.get("snapshot_dir")
    if not folder:
        raise RuntimeError("The Windows retail profile has no extracted snapshot.")
    snapshot = dict(_snapshot(str(folder)))
    if profile.get("profile_id"):
        snapshot["profile_id"] = profile["profile_id"]
    return snapshot


def bound_snapshot() -> Dict[str, Any]:
    """The snapshot for this thread. Unset threads keep the Windows default."""
    current = _ACTIVE_SNAPSHOT.get()
    return current if current is not None else _default_snapshot()


def activate_game_data(snapshot: Dict[str, Any]) -> None:
    """Bind one immutable snapshot to the calling thread."""
    _ACTIVE_SNAPSHOT.set(snapshot)


def clear_game_data() -> None:
    _ACTIVE_SNAPSHOT.set(None)


@contextmanager
def game_data(snapshot: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Keep two versions in one process from reading each other's numbers."""
    token = _ACTIVE_SNAPSHOT.set(snapshot)
    try:
        yield snapshot
    finally:
        _ACTIVE_SNAPSHOT.reset(token)


def list_manifests() -> List[Dict[str, Any]]:
    root = _data_root() / "snapshots"
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.glob("*/manifest.json")):
        found.append(_read(path))
    return found


def require_snapshot_match(*, game_version: str, data_version: str, base_build: int) -> Dict[str, Any]:
    """Refuse a live client that does not match a stored snapshot."""
    for manifest in list_manifests():
        if (
            str(manifest.get("game_version")) == str(game_version)
            and str(manifest.get("data_version")) == str(data_version)
            and int(manifest.get("base_build") or -1) == int(base_build)
            and str(manifest.get("ruleset") or "native") == "native"
        ):
            folder = f"{game_version}_{data_version}"
            snapshot = dict(_snapshot(folder))
            profile_id = _profile_id_for_folder(folder)
            if profile_id:
                snapshot["profile_id"] = profile_id
            return snapshot
    raise RuntimeError(
        "Installed client "
        f"{game_version} data {data_version} build {base_build} "
        "has no knowledge snapshot. Formal games stop instead of using another version's numbers."
    )


def _profile_id_for_folder(folder: str) -> Optional[str]:
    root = _data_root() / "profiles"
    if not root.is_dir():
        return None
    for path in sorted(root.glob("*.json")):
        profile = _read(path)
        if str(profile.get("snapshot_dir") or "") == folder:
            return profile.get("profile_id")
    return None


def record_fields() -> Dict[str, Any]:
    snapshot = bound_snapshot()
    manifest = snapshot["manifest"]
    return {
        "knowledge_profile_id": snapshot.get("profile_id"),
        "knowledge_game_version": manifest.get("game_version"),
        "knowledge_base_build": manifest.get("base_build"),
        "knowledge_data_version": manifest.get("data_version"),
        "knowledge_ruleset": manifest.get("ruleset"),
        "knowledge_schema_version": manifest.get("schema_version"),
        "knowledge_snapshot_hash": manifest.get("snapshot_hash"),
    }


def _forms(race: str, name: str) -> List[Dict[str, Any]]:
    snapshot = bound_snapshot()
    wanted = str(name or "").strip().lower()
    mapping = ((_aliases().get("units") or {}).get(race) or {})
    rows = []
    for proto, canonical in mapping.items():
        if str(canonical) != wanted:
            continue
        row = snapshot["by_name"].get(str(proto).upper())
        if row is not None:
            rows.append(row)
    primary_name = (((_aliases().get("primary_forms") or {}).get(race) or {}).get(wanted))
    if primary_name:
        row = snapshot["by_name"].get(str(primary_name).upper())
        if row is not None and all(existing.get("unit_id") != row.get("unit_id") for existing in rows):
            rows.append(row)
    return rows


def primary_unit(race: str, name: str) -> Optional[Dict[str, Any]]:
    forms = _forms(race, name)
    if not forms:
        return None
    wanted = str(name or "").strip().lower()
    primary_name = (((_aliases().get("primary_forms") or {}).get(race) or {}).get(wanted))
    if primary_name:
        for row in forms:
            if str(row.get("name") or "").upper() == str(primary_name).upper():
                return row
    return forms[0]


def _snake(name: str) -> str:
    import re

    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name or "")).replace(" ", "_").lower()


@lru_cache(maxsize=4)
def _ability_links(folder: str) -> frozenset:
    path = _data_root() / "snapshots" / folder / "abilities.json"
    if not path.is_file():
        return frozenset()
    rows = _read(path).get("abilities") or []
    return frozenset(
        str(row.get("link_name") or "")
        for row in rows
        if row.get("available") and row.get("link_name")
    )


def snapshot_has_ability(link_name: str) -> bool:
    return str(link_name) in _ability_links(str(bound_snapshot()["folder"]))


def upgrade_row(race: str, name: str) -> Optional[Dict[str, Any]]:
    wanted = str(name or "").strip().lower()
    snapshot = bound_snapshot()
    # Native 4.10 retains a Hydralisk Den placeholder (ability 1286).
    # Sharpy disables it. Only newer clients have the Lurker Den research (3710).
    if (race == "zerg" and wanted == "lurker_range"
            and snapshot["manifest"]["game_version"] == "4.10.0.75689"):
        return None
    for row in snapshot["upgrades_by_name"].values():
        if _snake(row.get("name")) == wanted:
            return row
    mapping = ((_aliases().get("upgrades") or {}).get(race) or {})
    for proto, canonical in mapping.items():
        if str(canonical) == wanted:
            row = snapshot["upgrades_by_name"].get(str(proto).upper())
            if row is not None:
                return row
    return None


def food_provided(race: str, name: str) -> int:
    row = primary_unit(race, name)
    correction = (_platform().get("food_provided_corrections") or {}).get(name)
    version = str((bound_snapshot().get("manifest") or {}).get("game_version") or "")
    # Corrections are version-scoped. 5.0.16.97563 live games open at 8/13 for
    # both a Command Center and a Nexus, so that version uses ResponseData.
    if (
        correction is not None
        and str(correction.get("version") or "") == version
        and version
    ):
        return int(correction["value"])
    if row is None or row.get("food_provided") is None:
        raise RuntimeError(f"No client food_provided for {race} {name}")
    return int(row["food_provided"])


def opening_supply_cap(race: str) -> int:
    if race == "zerg":
        return food_provided("zerg", "hatchery") + food_provided("zerg", "overlord")
    if race == "protoss":
        return food_provided("protoss", "nexus")
    return food_provided("terran", "command_center")


def apply_action_numbers(spec: Any, race: str) -> Any:
    """Apply the active game's costs, timings and version-specific requirements."""
    from dataclasses import replace

    if spec.name == "archon" and spec.action == "train":
        # Both snapshots report Archon build_time 0 and mineral_incremental 175.
        # Those figures are the two templar combined, not the merge. Ability 1766
        # is ArchonWarp on 4.10 and 5.0.16, so the channel time is shared.
        return replace(spec, minerals=0, vespene=0, supply=0)
    if spec.name == "warpgate" and spec.action == "build":
        row = bound_snapshot()["by_name"].get("WARPGATE")
        if row is None:
            return spec
        return _apply_cost_correction(replace(
            spec,
            minerals=int(row.get("mineral_incremental") or 0),
            vespene=int(row.get("vespene_incremental") or 0),
            supply=0,
            base_time_seconds=int(round(float(row.get("build_time_seconds") or 0))),
        ), race)
    if spec.name == "transport_overlord" and spec.action == "train":
        row = bound_snapshot()["by_name"].get("OVERLORDTRANSPORT")
        if row is None:
            return spec
        return replace(
            spec,
            minerals=int(row.get("mineral_incremental") or 0),
            vespene=int(row.get("vespene_incremental") or 0),
            supply=0,
            base_time_seconds=int(round(float(row.get("build_time_seconds") or 0))),
        )
    if spec.action == "research":
        row = upgrade_row(race, spec.name)
        if row is None:
            return spec
        # In 4.10 the Fusion Core unlocks the upgrade on the Starport Tech
        # Lab. Issuing the research on the Fusion Core returns NotSupported.
        if (race == "terran" and spec.name == "advanced_ballistics"
                and bound_snapshot()["manifest"]["game_version"] == "4.10.0.75689"):
            spec = replace(spec, produced_at="starport_techlab",
                           prerequisites=("starport_techlab", "fusion_core"))
        updated = replace(
            spec,
            minerals=int(row["mineral_cost"]),
            vespene=int(row["vespene_cost"]),
            base_time_seconds=int(round(float(row["research_time_seconds"]))),
        )
        return spec if updated == spec else updated
    if spec.action not in {"train", "build", "morph_townhall"}:
        return spec
    row = primary_unit(race, spec.name)
    if row is None:
        return spec
    minerals, vespene, supply = _action_cost(spec, race, row)
    seconds = row["build_time_seconds"]
    updated = replace(
        spec,
        minerals=minerals,
        vespene=vespene,
        supply=supply,
        base_time_seconds=int(round(float(seconds))),
    )
    updated = _apply_cost_correction(updated, race)
    return spec if updated == spec else updated


def _apply_cost_correction(spec: Any, race: str) -> Any:
    """A correction applies only to the snapshot version it was measured on."""
    from dataclasses import replace

    corrected = ((_platform().get("action_cost_corrections") or {}).get(race) or {}).get(spec.name) or {}
    version = str((bound_snapshot().get("manifest") or {}).get("game_version") or "")
    if not corrected or str(corrected.get("version") or "") not in {"", version}:
        return spec
    fields = {}
    if "minerals" in corrected:
        fields["minerals"] = int(corrected["minerals"])
    if "vespene" in corrected:
        fields["vespene"] = int(corrected["vespene"])
    if "supply" in corrected:
        fields["supply"] = int(corrected["supply"])
    if "time_seconds" in corrected:
        fields["base_time_seconds"] = int(round(float(corrected["time_seconds"])))
    if not fields:
        return spec
    return replace(spec, **fields)


def _action_cost(spec: Any, race: str, row: Mapping[str, Any]) -> tuple:
    """Button cost. Full unit totals are reduced by the morph source."""
    source = _morph_source_row(spec, race)
    if _template_alias(row):
        minerals = int(row["mineral_cost"])
        vespene = int(row["vespene_cost"])
    elif row.get("tech_alias"):
        minerals = int(row["mineral_incremental"])
        vespene = int(row["vespene_incremental"])
    elif source is not None:
        minerals = int(row["mineral_incremental"]) - int(source["mineral_incremental"])
        vespene = int(row["vespene_incremental"]) - int(source["vespene_incremental"])
    else:
        minerals = int(row["mineral_incremental"])
        vespene = int(row["vespene_incremental"])
    supply = spec.supply
    food = row.get("food_required")
    if food is not None:
        if source is not None and source.get("food_required") is not None:
            delta = float(food) - float(source['food_required'])
            if delta.is_integer():
                supply = max(0, int(delta))
        elif float(food).is_integer():
            supply = int(float(food))
    return max(minerals, 0), max(vespene, 0), supply


def _template_alias(row: Mapping[str, Any]) -> bool:
    aliases = row.get("tech_alias") or []
    if not aliases:
        return False
    by_id = bound_snapshot()["by_id"]
    return any(float((by_id.get(int(item)) or {}).get("build_time_seconds") or 0) < 1 for item in aliases)


def _morph_source_row(spec: Any, race: str) -> Optional[Dict[str, Any]]:
    source_name = spec.morph_from
    if not source_name and spec.action == "train":
        source_name = spec.produced_at
    if not source_name:
        return None
    source = primary_unit(race, source_name)
    if source is None or source.get("is_structure"):
        return None
    return source


def _movement(proto: str, is_structure: bool) -> str:
    overlay = _platform()
    name = str(proto or "").upper()
    if name in set(overlay.get("air_proto_names") or []):
        return "air"
    if is_structure:
        return "not_applicable"
    if name in set(overlay.get("ground_proto_names") or []):
        return "ground"
    if "BURROWED" in name:
        return "ground"
    return "unknown"


def _roles(name: str, forms: Sequence[Mapping[str, Any]] = (), race: str = "") -> List[str]:
    found = [
        role for role, names in (_platform().get("roles") or {}).items()
        if name in set(names or [])
    ]
    is_structure = bool(forms) and all(bool(item.get("is_structure")) for item in forms)
    is_unit = bool(forms) and not is_structure
    has_weapon = any(bool(item.get("weapons")) for item in forms)
    if is_unit and has_weapon and "worker" not in found and "combat" not in found:
        found.append("combat")
    return found or ["unknown"]


def _observable(name: str, race: str = "") -> Optional[Dict[str, Any]]:
    row = (_platform().get("observable_only") or {}).get(name)
    if not isinstance(row, Mapping):
        return None
    owner = row.get("race")
    if race and owner and owner != race:
        return None
    return dict(row)


def _behavior_text(name: str) -> str:
    raw = (_platform().get("unit_platform_behavior") or {}).get(name)
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping):
        return str(raw.get("text") or "")
    return ""


def _runtime_row(unit_id: int) -> Optional[Dict[str, Any]]:
    stats = _runtime_stats()
    if not stats:
        return None
    return (stats.get("units") or {}).get(str(int(unit_id)))


def _runtime_stats() -> Optional[Dict[str, Any]]:
    snapshot = bound_snapshot()
    payload = _runtime_stats_for_folder(str(snapshot["folder"]))
    if payload is None:
        return None
    manifest = snapshot["manifest"]
    if (
        str(payload.get("game_version")) != str(manifest.get("game_version"))
        or str(payload.get("data_version")) != str(manifest.get("data_version"))
        or int(payload.get("base_build") or -1) != int(manifest.get("base_build") or -2)
    ):
        raise RuntimeError(
            "Runtime stat snapshot does not match the bound client snapshot. "
            "Refusing to mix health, shields or energy from another version."
        )
    return payload


@lru_cache(maxsize=None)
def _runtime_stats_for_folder(folder: str) -> Optional[Dict[str, Any]]:
    path = _data_root() / "snapshots" / folder / "runtime_stats.json"
    if not path.is_file():
        return None
    return _read(path)


def _weapon_text(weapon: Mapping[str, Any]) -> str:
    speed = float(weapon.get("speed") or 0)
    damage = float(weapon.get("damage") or 0)
    attacks = int(weapon.get("attacks") or 0)
    dps = "unknown" if speed <= 0 else round(damage * attacks / speed, 2)
    bonuses = weapon.get("bonuses") or []
    bonus_text = ", ".join(
        f"+{item.get('bonus')} vs {item.get('attribute')}" for item in bonuses
    ) or "none"
    return (
        f"targets {weapon.get('targets')}, damage {weapon.get('damage')}, "
        f"attacks {weapon.get('attacks')}, range {_weapon_number(weapon.get('range'))}, "
        f"period {_weapon_number(weapon.get('speed'))}, bonus {bonus_text}, "
        f"base_dps {dps} (no armor, upgrades, splash or spells)"
    )


def _weapon_number(value):
    return round(value, 3) if isinstance(value, float) else value


def _can_attack(weapons: Sequence[Mapping[str, Any]]) -> str:
    targets = {str(item.get("targets")) for item in weapons}
    ground = "Ground" in targets or "Any" in targets
    air = "Air" in targets or "Any" in targets
    if ground and air:
        return "ground_and_air"
    if ground:
        return "ground"
    if air:
        return "air"
    return "none"


def _form_text(row: Mapping[str, Any]) -> Dict[str, Any]:
    weapons = list(row.get("weapons") or [])
    # Resolve the exact form first: a moving Widow Mine cannot fire.
    form = {
        "proto_name": row.get("name"),
        "unit_id": row.get("unit_id"),
        "movement_layer": _movement(str(row.get("name") or ""), bool(row.get("is_structure"))),
        "can_attack": _can_attack(weapons),
        "weapons": [_weapon_text(item) for item in weapons],
        "armor": row.get("armor") if row.get("armor") is not None else "unknown",
        "movement_speed": row.get("movement_speed") if row.get("movement_speed") is not None else "unknown",
        "sight_range": row.get("sight_range") if row.get("sight_range") is not None else "unknown",
        "attributes": list(row.get("attributes") or []),
    }
    if not weapons:
        fallback = _platform().get("attack_target_fallbacks", {}).get(row.get("name"))
        if fallback:
            form["can_attack"] = fallback["can_attack"]
            if fallback.get("attack_note"):
                form["attack_note"] = fallback["attack_note"]
        else:
            form["weapons"] = ["none"]
    return form


def _vital(value: Any) -> Any:
    if value is None:
        return "unknown"
    if float(value) == 0:
        return "none"
    return value


def attach(payload: Dict[str, Any], race: str, name: str) -> Dict[str, Any]:
    """Add client combat fields. Missing protobuf fields stay unknown until runtime stats exist."""
    row = primary_unit(race, name)
    forms = _forms(race, name)
    observed = _observable(name, race)
    behavior = _behavior_text(name)
    payload["availability"] = "observable_only" if observed else "controllable"
    payload["roles"] = _roles(name, forms, race)
    runtime = _runtime_row(int(row["unit_id"])) if row is not None else None
    payload["health"] = "unknown" if runtime is None else _vital(runtime.get("health_max"))
    payload["shields"] = "unknown" if runtime is None else _vital(runtime.get("shield_max"))
    payload["energy_max"] = "unknown" if runtime is None else _vital(runtime.get("energy_max"))
    payload["platform_behavior"] = (observed or {}).get("platform_behavior") or behavior or "not_applicable"
    if row is None:
        payload["forms"] = []
        payload["client_food_required"] = "unknown"
        return payload
    payload["client_food_required"] = row.get("food_required")
    payload["food_provided"] = food_provided(race, name)
    payload["client_time_seconds"] = row.get("build_time_seconds")
    payload["sight_range"] = row.get("sight_range")
    payload["armor"] = row.get("armor")
    payload["movement_speed"] = "not_applicable" if row.get("is_structure") else row.get("movement_speed")
    payload["attributes"] = list(row.get("attributes") or [])
    payload["forms"] = [_form_text(item) for item in forms]
    attacks = {form["can_attack"] for form in payload["forms"]}
    payload["can_attack"] = next(iter(attacks)) if len(attacks) == 1 else "varies_by_form"
    if behavior and len(payload["forms"]) > 1:
        payload["form_note"] = behavior
    return payload
