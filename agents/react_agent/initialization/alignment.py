"""Compare explicit Terran build-order snapshots with the completed inventory."""
import re
from collections import Counter

from sc2bench_env.catalog.knowledge import primary_unit
from sc2bench_env.catalog.registry import get_target


_TIME = re.compile(r"^(?:\d+[.)]\s*|[-*]\s+)?(?:(?:at|by)\s+)?(?P<approx>[~≈]?)"
                   r"(?:(?P<start_min>\d+):(?P<start_sec>[0-5]\d)\s*[-–—]\s*)?"
                   r"(?P<min>\d+):(?P<sec>[0-5]\d)\s*(?:[—–:,]|\-\s)\s*(?P<body>.*)", re.I)
_CONDITION = re.compile(r"\b(if|unless|when|once|while|after|before|under|during|or|about|around|"
                        r"in production|in training|queued|in progress|pending)\b|[~≈]", re.I)
_ECONOMY = {"scv": "workers", "worker": "workers", "base": "bases",
            "refinery": "gas structures", "gas_structure": "gas structures"}
_ADDONS = re.compile(r"\s*\((?:\d+\s+(?:reactors?|tech labs?)(?:,\s*|\s+and\s+)?)+\)", re.I)


def _field_name(text):
    name = "_".join(text.split()).replace("tech_lab", "techlab")
    if name.endswith("ies"):
        name = name[:-3] + "y"
    elif name not in ("barracks", "gas"):
        name = name.removesuffix("s")
    if name in _ECONOMY:
        return _ECONOMY[name]
    if name == "tank":
        return "siege_tank"
    target = get_target(name, race="terran")
    if target and target.action in ("train", "build", "morph_townhall"):
        return name
    return None


def _inventory(prefix):
    if re.search(r"\b(at the|at each|per base)\b", prefix, re.I):
        return {}
    fields = {}
    for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", _ADDONS.sub("", prefix.lower())):
        item = re.fullmatch(r"(\d+)\s+([a-z_ ]+?)(?:\s+(?:in\s+)?total)?", part.strip())
        name = _field_name(item[2]) if item else None
        if name is None or name in fields:
            # A trailing purpose can qualify the entire force ("4 Marines,
            # 2 Tanks to defend"). Only retain unambiguous economic counts.
            return {k: v for k, v in fields.items() if k in _ECONOMY.values() and k != name}
        fields[name] = int(item[1])
    return fields


def _snapshots(policy):
    """Use explicit inventories. A range needs an explicit end goal, not a list of orders."""
    in_opening = False
    for number, line in enumerate(policy.splitlines(), 1):
        if line.strip() == "**Opening and Build Order**":
            in_opening = True
            continue
        if line.strip() == "**Production Priorities**":
            break
        if not in_opening:
            continue
        match = _TIME.match(line.strip().replace("**", ""))
        if not match:
            continue
        seconds = int(match["min"]) * 60 + int(match["sec"])
        start = None
        body = match["body"]
        # An approximate construction time need not qualify a separate end goal.
        qualifiers = re.sub(r"\b(?:about|around)\s+\d+:[0-5]\d\b", "", body, flags=re.I)
        uncertain = match["approx"] or _CONDITION.search(qualifiers)
        fields, construction = {}, {}
        if match["start_min"]:
            start = int(match["start_min"]) * 60 + int(match["start_sec"])
            if start >= seconds or uncertain:
                continue
        else:
            prefix = re.split(r"[.;—–]", body, maxsplit=1)[0]
            if _CONDITION.search(prefix):
                continue
            if not match["approx"]:
                fields = _inventory(prefix)
        if not uncertain:
            for clause in re.split(r"[.;]", body.lower()):
                clause = clause.strip()
                if clause.startswith("reach "):
                    fields.update(_inventory(clause[6:]))
                # A construction total can include unfinished structures.
                elif clause.startswith(("build ", "add ")):
                    total = re.search(r"\((\d+\s+[a-z_ ]+\s+total)\)$", clause)
                    if total:
                        construction.update(_inventory(total[1]))
        yield number, start, seconds, fields, construction, body


def _time(seconds):
    return f"{seconds // 60}:{seconds % 60:02d}"


def _economy(row):
    return {"workers": row.workers, "bases": row.bases, "gas structures": row.gas}


def _building_orders(text):
    """Count explicit additions for review only. Skip targets, conditions and replacements."""
    for clause in re.split(r"[.;]", text.lower()):
        clause = re.sub(r"^\s*at\s+[~≈]?\d+:[0-5]\d,\s*", "", clause)
        if _CONDITION.search(clause) or re.search(r"\b(replace|lost|destroyed|rebuild)\b", clause):
            continue
        order = re.search(r"\b(?:build|add|start)\s+(.+)", clause)
        if not order:
            continue
        for item in re.split(r",\s*(?:and\s+)?|\s+and\s+", order[1]):
            item = re.split(r"\s+(?:at|near|in|on)\s+", item.strip(), maxsplit=1)[0]
            match = re.fullmatch(r"(\d+)\s+(?:more\s+)?([a-z_ ]+)", item)
            if match:
                name = _field_name(match[2])
                if name == "gas structures":
                    name = "refinery"
                spec = get_target(name, race="terran") if name else None
                if spec and spec.action == "build":
                    yield name, int(match[1])


def check_opening(policy, rows):
    """Flag conflicting totals for review. An intervening estimate can reflect losses."""
    errors, notes = [], []
    matched = {}
    additions = Counter()
    expansion_start = None
    for line, start, seconds, fields, construction, text in _snapshots(policy):
        label = f"policy.md line {line} ({_time(seconds)})"
        row = next((r for r in rows if r.seconds == seconds), None)
        if seconds <= rows[-1].seconds:
            for name, count in _building_orders(text):
                additions[name] += count
        if (not _CONDITION.search(text) and
                re.search(r"\b(?:build|start) (?:1|a|the|a second) (?:natural )?command[ _]center\b", text, re.I)
                and re.search(r"\bnatural\b", text, re.I)):
            expansion_start = seconds if start is None else start
        if expansion_start is not None and fields.get("bases", row.bases if row else None) == 2:
            duration = primary_unit("terran", "command_center")["build_time_seconds"]
            if 0 < seconds - expansion_start < duration:
                notes.append(f"{label}: second base due {seconds - expansion_start}s after "
                             f"a start at {_time(expansion_start)}. Command Center build time is {duration:g}s.")
            expansion_start = None
        if row is not None:
            expected = {**_economy(row), **row.production, **row.units}
            for name, count in construction.items():
                if name in expected and count != expected[name]:
                    notes.append(f"Check {label} against planning.md: {name.replace('_', ' ')} "
                                 f"{count} vs {expected[name]}. The build total may include unfinished work.")
            # "Command Center" may denote only the unupgraded form.
            common = [key for key in fields if key != "command_center"]
            if common:
                checked = matched.setdefault(_time(seconds), [])
                checked.extend(k for k in common if k not in checked)
            diff = [f"{k.replace('_', ' ')} {fields[k]} vs {expected.get(k, 0)}" for k in common
                    if fields[k] != expected.get(k, 0)]
            if diff:
                errors.append(f"{label} vs planning.md at the same time: {', '.join(diff)}.")
            continue
        # Compare only explicit economic totals with adjacent rows, never
        # interpolate a target or assume when a building should be started.
        before = next((r for r in reversed(rows) if r.seconds < seconds), None)
        after = next((r for r in rows if r.seconds > seconds), None)
        for neighbor in (before, after):
            if neighbor is None:
                continue
            diff = [f"{k} {fields[k]} vs {n}" for k, n in _economy(neighbor).items()
                    if k in fields and (fields[k] < n if neighbor is before else fields[k] > n)]
            if diff:
                notes.append(f"Check {label} against planning.md {_time(neighbor.seconds)}: {', '.join(diff)}.")
    targets = {**rows[-1].production, "refinery": rows[-1].gas}
    for name, count in additions.items():
        target = targets.get(name)
        if target and count > target:
            notes.append(f"Check {name}: build orders add {count}, planning.md ends with {target}.")
    # A role reminder is advisory: free text can also describe enemy detection.
    for line, text in enumerate(policy.splitlines(), 1):
        if re.search(r"\b(?:use|perform|launch|execute)\s+medivac\s+drops?\b", text, re.I):
            notes.append(f"Check policy.md line {line}: manual transport loading and unloading are unavailable.")
        if (re.search(r"\bfor\b[^.;]*\b(?:detection|detecting)\b", text, re.I) and
                not re.search(r"\b(?:ravens?|missile[ _]turrets?|scans?|scanner sweeps?)\b", text, re.I)):
            notes.append(f"Check policy.md line {line}: Terran detection comes from Ravens, "
                         "Missile Turrets or a Scanner Sweep.")
    return matched, errors, notes
