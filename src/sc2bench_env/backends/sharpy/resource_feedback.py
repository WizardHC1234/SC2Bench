"""Name resource shortfalls without changing affordability or spend priority."""
from __future__ import annotations

from typing import Optional


def resource_shortfall(required_minerals: float, required_vespene: float,
                       available_minerals: float, available_vespene: float) -> Optional[str]:
    """Inputs may be remaining scheduler budgets, not the player's raw bank."""
    minerals = required_minerals > available_minerals
    vespene = required_vespene > available_vespene
    if minerals and vespene:
        return "minerals_and_vespene"
    if minerals:
        return "minerals"
    if vespene:
        return "vespene"
    return None
