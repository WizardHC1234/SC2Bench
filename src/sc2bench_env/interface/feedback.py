"""Action receipt and decision feedback structures."""
from __future__ import annotations


from dataclasses import dataclass, field
from typing import Any, List, Optional

# These one-shot demands emit an event of the same name on completion.
CAST_ACTIONS = frozenset({
    "scan", "call_mule", "supply_drop", "chrono_boost", "inject_larva", "spawn_creep_tumor",
})


def orbital_cast_budget(abilities, cost):
    """Current energy in whole casts, with each Orbital paying separately."""
    energies = abilities.get("orbital_energies")
    if not cost or cost < 0 or energies is None or not all(isinstance(e, (int, float)) for e in energies):
        return None
    # Older records rounded energy. Use the backend's exact first-cast count.
    first = abilities.get("scan_ready")
    if first is None:
        first = sum(e >= cost for e in energies)
    return first + sum(max(0, int(e // cost) - 1) for e in energies)


@dataclass(frozen=True)
class ActionReceipt:
    """Per-action result returned in Feedback after step()."""

    action: str
    result: str
    target: Optional[str] = None
    count: Optional[int] = None
    target_action: Optional[str] = None
    reason: Optional[str] = None
    action_id: Optional[str] = None
    style: Optional[str] = None
    details: Optional[dict[str, Any]] = None
    group: Optional[str] = None
    destination: Optional[str] = None
    sources: Optional[tuple[str, ...]] = None

    def to_dict(self) -> dict[str, Any]:
        arguments: dict[str, Any] = {}
        for key in ("target", "count", "target_action", "style", "group", "destination"):
            value = getattr(self, key)
            if value is not None:
                arguments[key] = value
        if self.sources is not None:
            arguments["sources"] = list(self.sources)
        payload: dict[str, Any] = {
            "name": self.action,
            "arguments": arguments,
            "result": self.result,
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        if self.action_id is not None:
            payload["action_id"] = self.action_id
        if self.details is not None:
            payload["details"] = self.details
        return payload


@dataclass
class Feedback:
    """Batch feedback for one decision round."""

    receipts: List[ActionReceipt] = field(default_factory=list)
    events: List[dict[str, Any]] = field(default_factory=list)
    name_normalizations: List[dict[str, Any]] = field(default_factory=list)
    receipts_delivered: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "receipts": [receipt.to_dict() for receipt in self.receipts],
            "events": list(self.events),
        }
        if self.name_normalizations:
            payload["name_normalizations"] = list(self.name_normalizations)
        if self.receipts_delivered:
            payload["receipts_delivered"] = True
        return payload
