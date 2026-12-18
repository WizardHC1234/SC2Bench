"""Current race support boundary, independent of optional SC2/Sharpy imports.

Configuring an enemy race does not enable that race for our own production.
Add an own race only after its catalog, executor and observations are connected.
"""

SUPPORTED_OWN_RACES = ("terran", "protoss", "zerg")
ENEMY_RACES = ("terran", "protoss", "zerg", "random")
DEFENSE_ONLY = {"zerg": frozenset({"queen"})}


def deployment_counts(units):
    """Split a home inventory into general-purpose and defense-only units."""
    if not isinstance(units, dict):
        return units, {}
    restricted = {k: n for k, n in units.items() if any(k in names for names in DEFENSE_ONLY.values())}
    return {k: n for k, n in units.items() if k not in restricted}, restricted


def require_supported_own_race(race: str) -> None:
    """Require a canonical, implemented own-race ID; never fall back to Terran."""
    if not isinstance(race, str) or race not in SUPPORTED_OWN_RACES:
        raise ValueError(
            f"Unsupported own race {race!r}; available: {', '.join(SUPPORTED_OWN_RACES)}. "
            "Other own races are not implemented."
        )
