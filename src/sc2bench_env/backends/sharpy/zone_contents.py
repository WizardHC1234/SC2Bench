"""Compact, fog-safe contents for the platform Zone observation."""
from __future__ import annotations


import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional


_DEPLOYED_FORMS = {
    "SIEGETANKSIEGED": "sieged tanks", "LIBERATORAG": "anti-ground liberators",
    "LURKERMPBURROWED": "burrowed lurkers", "WARPPRISMPHASING": "phasing prisms",
}


def empty_contents() -> Dict[str, Dict[str, int]]:
    """Return the stable public shape used by every Zone row."""
    return {"units": {}, "buildings": {}}


def normalized_unit_name(unit: Any, adapter: Any) -> str:
    """Use the race adapter when possible, with a cross-race display fallback."""
    type_id = getattr(unit, "type_id", None)
    raw = str(getattr(type_id, "name", "") or "")
    # The production adapter treats both forms as Gateway producers.
    # Zone inventories, like Infrastructure, report the actual structure.
    if raw == "WARPGATE":
        return "warpgate"
    normalize = getattr(adapter, "normalize_unit_name", None)
    name = normalize(raw) if callable(normalize) else None
    if name:
        return str(name)

    # python-sc2's Unit.name is game-data-backed and contains word boundaries
    # for enemy-race entities (for example "Photon Cannon").  Keep the raw ID
    # fallback for lightweight tests and unknown future units.
    display = str(getattr(unit, "name", "") or raw)
    display = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", display)
    return re.sub(r"[^a-zA-Z0-9]+", "_", display).strip("_").lower() or "unknown"


def is_currently_visible_enemy(unit: Any) -> bool:
    """True only for current evidence, never Sharpy fog memory or snapshots."""
    return (
        bool(getattr(unit, "is_visible", False))
        and not bool(getattr(unit, "is_memory", False))
        and not bool(getattr(unit, "is_snapshot", False))
        and not bool(getattr(unit, "is_hallucination", False))
        and float(getattr(unit, "health", 1) or 0) > 0
    )


def is_brief_enemy_contact(unit: Any) -> bool:
    """A live unit reported by the player's SC2 client on a fogged tile.

    python-sc2 also calls these snapshots based on the terrain visibility
    grid. Never treat a protocol Snapshot, a blip or old Sharpy memory as
    a contact, and never grant current vision or targeting from this signal.
    """
    raw = getattr(unit, "_proto", None)
    return (
        raw is not None
        and raw.alliance == 4  # Enemy
        and raw.display_type == 1  # Visible, not Snapshot/Hidden/Placeholder
        and raw.cloak in (2, 3)  # CloakedDetected or NotCloaked
        and not raw.is_blip and not raw.is_hallucination
        and raw.health > 0 and raw.tag > 0
        and not unit.is_memory and unit.is_snapshot
        and not (unit.is_structure and getattr(unit, "is_flying", False))
    )


def summarize_entities(
    entities: Iterable[Any],
    adapter: Any,
    *,
    include_loaded_passengers: bool = False,
    own: bool = False,
) -> Dict[str, Dict[str, int]]:
    """Count entity types once and separate mobile units from structures."""
    result = empty_contents()
    seen_tags = set()

    def add(entity: Any) -> None:
        # Warp-ins appear on the map before joining the living army. The
        # production view already reports them. Keep partial buildings visible.
        if (own and not getattr(entity, "is_structure", False)
                and getattr(entity, "build_progress", 1) < 1):
            return
        tag = getattr(entity, "tag", None)
        if tag is not None:
            tag = int(tag)
            if tag in seen_tags:
                return
            seen_tags.add(tag)
        group = "buildings" if bool(getattr(entity, "is_structure", False)) else "units"
        name = normalized_unit_name(entity, adapter)
        result[group][name] = result[group].get(name, 0) + 1
        if own and group == "buildings" and getattr(entity, "build_progress", 1) < 1:
            pending = result.setdefault("under_construction", {})
            pending[name] = pending.get(name, 0) + 1

    source = list(entities or [])
    for entity in source:
        add(entity)
    if include_loaded_passengers:
        for transport in source:
            for passenger in list(getattr(transport, "passengers", None) or []):
                add(passenger)

    result["units"] = dict(sorted(result["units"].items()))
    result["buildings"] = dict(sorted(result["buildings"].items()))
    if own:
        result.setdefault("under_construction", {})
    return result


@dataclass
class _EnemySighting:
    tag: int
    zone_id: str
    name: str
    is_structure: bool
    position: Any
    seen_at: float


@dataclass
class ZoneEnemyTracker:
    """Episode-local last sightings, independent of Sharpy's memory units.

    A record is invalidated when its last known position is currently visible
    and the same tag is absent.  This means the history describes the last
    observed position, not a claim that the enemy still exists elsewhere.
    """

    _records: Dict[int, _EnemySighting] = field(default_factory=dict)
    _contacts: Dict[int, _EnemySighting] = field(default_factory=dict)
    _visible_tags: set[int] = field(default_factory=set)
    _losses: Dict[int, _EnemySighting] = field(default_factory=dict)

    def begin_interval(self) -> None:
        """Keep fleeting evidence through every read of the same decision."""
        self._contacts.clear()
        self._losses.clear()

    def reset(self) -> None:
        self._records.clear()
        self._visible_tags.clear()
        self.begin_interval()

    def structure_sightings(self):
        """Last observed structures, never inferred opponent state."""
        return tuple(record for record in self._records.values() if record.is_structure)

    def observe(
        self,
        *,
        ai: Any,
        adapter: Any,
        visible_by_zone: Mapping[str, Iterable[Any]],
        now: Optional[float] = None,
    ) -> Dict[str, Dict[str, Any]]:
        timestamp = float(getattr(ai, "time", 0.0) if now is None else now)
        current_by_zone: Dict[str, list[Any]] = {
            str(zone_id): [] for zone_id in visible_by_zone
        }
        current_tags = set()

        # Native deaths have no location. Only attribute a loss to an enemy
        # the player could see on the preceding frame, at its last position.
        dead = getattr(getattr(ai, "state", None), "dead_units", ()) or ()
        for tag in self._visible_tags.intersection(dead):
            self._losses[tag] = self._records.pop(tag)
            self._contacts.pop(tag, None)

        for zone_id, entities in visible_by_zone.items():
            for entity in entities or []:
                visible = is_currently_visible_enemy(entity)
                if not visible and not is_brief_enemy_contact(entity):
                    continue
                raw_tag = getattr(entity, "tag", None)
                tag = int(raw_tag) if raw_tag is not None else id(entity)
                if tag in current_tags or tag in self._losses:
                    continue
                sighting = _EnemySighting(
                    tag=tag,
                    zone_id=str(zone_id),
                    name=normalized_unit_name(entity, adapter),
                    is_structure=bool(getattr(entity, "is_structure", False)),
                    position=getattr(entity, "position", entity),
                    seen_at=timestamp,
                )
                if not sighting.is_structure:
                    self._contacts[tag] = sighting
                if visible:
                    current_tags.add(tag)
                    current_by_zone[str(zone_id)].append(entity)
                # A building's edge can be seen while its center tile is in fog.
                # Retain the protocol sighting as history only in that case.
                if visible or sighting.is_structure:
                    self._records[tag] = sighting
                else:
                    # A new contact supersedes an older location for the same
                    # unit, but cannot establish a new persistent position.
                    self._records.pop(tag, None)

        self._visible_tags = current_tags
        is_visible = getattr(ai, "is_visible", None)
        if callable(is_visible):
            for tag, record in list(self._records.items()):
                if tag in current_tags:
                    continue
                try:
                    position_visible = bool(is_visible(record.position))
                except Exception:
                    position_visible = False
                if position_visible:
                    del self._records[tag]

        output: Dict[str, Dict[str, Any]] = {}
        for zone_id, entities in current_by_zone.items():
            visible = summarize_entities(entities, adapter)
            for entity in entities:
                form = _DEPLOYED_FORMS.get(getattr(getattr(entity, "type_id", None), "name", None))
                if form:
                    forms = visible.setdefault("deployed", {})
                    forms[form] = forms.get(form, 0) + 1
            output[zone_id] = {
                "visible_enemy_contents": visible,
                "last_seen_enemy_contents": empty_contents(),
                "enemy_information_age_seconds": None,
            }

        for record in self._losses.values():
            if record.zone_id in output:
                losses = output[record.zone_id].setdefault("observed_enemy_losses", {})
                losses[record.name] = losses.get(record.name, 0) + 1

        ages: Dict[str, list[float]] = {zone_id: [] for zone_id in current_by_zone}
        for tag, record in self._records.items():
            if tag in current_tags or record.zone_id not in output:
                continue
            group = "buildings" if record.is_structure else "units"
            history = output[record.zone_id]["last_seen_enemy_contents"][group]
            history[record.name] = history.get(record.name, 0) + 1
            ages[record.zone_id].append(max(0.0, timestamp - record.seen_at))

        for zone_id, values in output.items():
            for group in ("units", "buildings"):
                history = values["last_seen_enemy_contents"][group]
                values["last_seen_enemy_contents"][group] = dict(sorted(history.items()))
            if ages[zone_id]:
                # One scalar keeps the row compact.  The oldest represented
                # sighting is the conservative freshness signal for the group.
                values["enemy_information_age_seconds"] = round(max(ages[zone_id]), 1)
        # Report distinct contacts once, at the most recent zone per tag.
        # Ordinary visible/last-seen entries already cover most sightings.
        for tag, record in self._contacts.items():
            if tag in self._records or record.zone_id not in output:
                continue
            contacts = output[record.zone_id].setdefault("recent_enemy_contacts", {})
            item = contacts.setdefault(record.name, {"count": 0, "last_seen_seconds_ago": None})
            item["count"] += 1
            age = round(max(0.0, timestamp - record.seen_at), 1)
            previous = item["last_seen_seconds_ago"]
            item["last_seen_seconds_ago"] = age if previous is None else min(previous, age)
        return output
