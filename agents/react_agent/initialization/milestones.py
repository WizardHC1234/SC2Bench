"""Mechanical checks for completed inventory in a Terran planning row."""
import re
from dataclasses import dataclass

from sc2bench_env.catalog.knowledge import food_provided
from sc2bench_env.catalog.registry import get_target, known_target_names
from .timing import timing_issues


@dataclass
class Milestone:
    seconds: int
    bases: int
    gas: int
    workers: int
    production: dict
    units: dict


def economy_counts(text):
    match = re.fullmatch(
        r"(\d+)\s+bases?\s*[,/]\s*(\d+)\s+(?:gas(?: structures?)?|refiner(?:y|ies))\.?", text.strip(), re.I
    )
    if not match or int(match[1]) == 0:
        raise ValueError("Use 'N bases, N gas structures' including the starting base.")
    return int(match[1]), int(match[2])


def _expand_addons(match):
    host = match[1].lower()
    host = {"factories": "factory", "starports": "starport"}.get(host, host)
    return host + ", " + re.sub(r"(\d+)\s+", rf"\1 {host} ", match[2])


def _production(text):
    if text.lower() in {"-", "–", "—", "none"}:
        return {}
    names = {name for action in ("build", "morph_townhall", "research")
             for name in known_target_names(action, race="terran")}
    names.add("supply_drop")
    text = re.sub(r"\s*\((?:done|complete|completed)\)", "", text, flags=re.I)
    text = re.sub(r"\b(barracks|factory|factories|starports?)\s*\((\d+[^()]*)\)", _expand_addons, text, flags=re.I)
    inventory = {}
    for item in re.split(r"[,;]\s*(?:and\s+)?|\s+and\s+", text.lower().rstrip(".")):
        match = re.fullmatch(r"(?:(\d+)\s+)?([a-z][\w -]*)", item.strip())
        if not match and "(" in item:
            raise ValueError(f"List only completed work with counts and names. Check '{item}'.")
        if not match:
            raise ValueError(f"Use comma-separated counts and building or research names. Check '{item}'.")
        count = int(match[1] or 1)
        name = re.sub(r"[\s-]+", "_", match[2]).replace("tech_lab", "techlab").replace("stim_pack", "stimpack")
        if name not in names:
            if name.endswith("ies"):
                name = name[:-3] + "y"
            else:
                name = "planetary_fortress" if name == "planetary_fortresses" else name.removesuffix("s")
        spec = get_target(name, race="terran") if name in names else None
        if not spec or not spec.executable:
            raise ValueError(f"Unknown Terran structure or research '{item}'. Use a name from the knowledge tools.")
        if name == "command_center":
            raise ValueError(f"Remove '{item.strip()}' from Production and technology. Count {name} in Economy only.")
        if name in inventory or (spec.action == "research" and count != 1):
            raise ValueError(f"List {name} once, with the total count for buildings or 1 for research.")
        if count or name == "refinery":
            inventory[name] = count
    return inventory


def check_row(row, workers, units, total, match, previous=None):
    """Return completed inventory, capacity and observations for the author's review."""
    clock = re.fullmatch(r"(\d+):([0-5]\d)", row[1])
    if not clock:
        raise ValueError("Give the estimated completion time as m:ss.")
    seconds = int(clock[1]) * 60 + int(clock[2])
    bases, gas = economy_counts(re.sub(r"^\d+\s*\w+\s*[,/]\s*", "", row[2]))
    production = _production(row[3])
    # Economy owns gas capacity. A repeated copy in the production column
    # carries no additional cost and must not hide unrelated row errors.
    listed_gas = production.pop("refinery", gas)
    drops = production.pop("supply_drop", 0)
    current = Milestone(seconds, bases, gas, workers, production, units)
    inventory = {"command_center": bases, **production, **{n: k for n, k in units.items() if k}}
    specs = {name: get_target(name, race="terran") for name in inventory}
    issues = []
    if listed_gas != gas:
        issues.append(f"Economy lists {gas} gas structures but Production and technology lists "
                      f"{listed_gas} Refineries. Keep one consistent total.")
    missing = {}
    for name, spec in specs.items():
        for required in spec.prerequisites:
            if required not in inventory:
                missing.setdefault(required, name)
    if missing:
        issues.append("Missing " + ", ".join(f"{key} for {name}" for key, name in missing.items()) + ".")
    if previous:
        if seconds <= previous.seconds:
            issues.append("Completion times must increase.")
        lost = sorted(name for name in previous.production.keys() - production.keys()
                      if get_target(name, race="terran").action == "research")
        if lost:
            issues.append("Already researched: " + ", ".join(lost) + ". Keep these in the inventory.")
    upgraded = sum(inventory[n] for n, spec in specs.items() if spec.action == "morph_townhall")
    if upgraded > bases:
        issues.append(f"{upgraded} upgraded bases exceed {bases} total bases.")
    if drops and ("orbital_command" not in inventory or drops > inventory.get("supply_depot", 0)):
        issues.append("Supply drops require an Orbital Command and one distinct Supply Depot per drop.")
    for host in sorted({spec.produced_at for spec in specs.values() if spec.kind == "addon"}):
        addons = sum(inventory[n] for n, spec in specs.items() if spec.kind == "addon" and spec.produced_at == host)
        if host in inventory and addons > inventory[host]:
            issues.append(f"{host}: {addons} add-ons exceed {inventory[host]} hosts.")
    # A supply drop doubles the supply of one depot. An upgraded base replaces its source.
    cap = bases * food_provided("terran", "command_center")
    cap += (production.get("supply_depot", 0) + drops) * food_provided("terran", "supply_depot")
    cap = min(200, cap)
    needed = min(total, 200)
    if cap < needed:
        issues.append(f"Need {needed:g} supply, listed providers give {cap} (short {needed-cap:g} capacity). "
                      f"Each base provides {food_provided('terran', 'command_center'):g}, "
                      f"each Supply Depot {food_provided('terran', 'supply_depot'):g}.")

    openings = match.get("starting_state_by_map") or {"": match.get("starting_state")}
    for map_name, opening in openings.items():
        start = (opening or {}).get("economy", {})
        problems = timing_issues(current, opening=opening, previous=previous)
        if not gas and not start.get("vespene") and any(spec.vespene for spec in specs.values()):
            problems.append("The listed work requires gas but Economy has 0 gas structures.")
        if bases == start.get("bases_ready") and start.get("gas_sites_buildable") is not None:
            sites = sum(start.get(key) or 0 for key in
                        ("gas_sites_operational", "gas_sites_building", "gas_sites_buildable"))
            if gas > sites:
                problems.append(f"Only {sites} gas sites at the starting base(s) for {gas} gas structures.")
        for issue in problems:
            issues.append(f"{map_name}: {issue}" if map_name else issue)
    return current, cap, issues
