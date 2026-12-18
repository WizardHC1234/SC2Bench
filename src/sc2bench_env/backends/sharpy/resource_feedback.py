"""Name resource shortfalls without changing affordability or spend priority."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


# Cost of the next schedulable unit/batch, never the entire outstanding count.
ProductionCost = Tuple[float, float, float]
RESOURCE_WAITS = {"minerals", "vespene", "minerals_and_vespene", "resources", "supply"}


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


@dataclass
class ObservationBudget:
    """Read-only projection of unpaid work onto the bank at the decision boundary."""

    minerals: float
    vespene: float
    supply: float

    def check_and_reserve(self, cost: ProductionCost) -> Optional[str]:
        minerals, gas, supply = cost
        # Match the scheduler: a supply block holds no money. A money
        # shortfall retains spending priority but does not claim supply.
        if supply > self.supply:
            return "supply"
        reason = resource_shortfall(minerals, gas, self.minerals, self.vespene)
        self.minerals = max(0, self.minerals - minerals)
        self.vespene = max(0, self.vespene - gas)
        if reason is None:
            self.supply -= supply
        return reason
