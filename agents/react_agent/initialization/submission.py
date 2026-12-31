"""Submit a stage artifact, without assessing its strategic quality."""
import re
from pathlib import Path

from sc2bench_env.catalog.knowledge import primary_unit
from sc2bench_env.catalog.registry import get_target, known_target_names
from sc2bench_env.interface.observations import WORKER_UNIT_NAMES
from sc2bench_env.interface.tools import ToolSpec
from .alignment import check_opening
from .budget import interval_budget
from .files import digest
from .milestones import check_row, economy_counts
from .production import calculate_production
from .timing import production_issues, research_issues


_BLOCK = re.compile(r"^(?:#{1,6}\s|[|>]|(?:-{3,}|\*{3,}|_{3,})\s*$)")
_ITEM = re.compile(r"^(?:[-+*]\s|\d+[.)](?!\d))")
_LABEL = re.compile(r"^(?:\d{1,2}:\d{2}\b|\*\*[^*]+\*\*|[A-Za-z][\w /-]{0,50}:)")


def unwrap_strategy_markdown(text):
    """Unwrap continuations without combining separate instructions."""
    lines = []
    in_item = False
    can_continue = False
    fence = None
    for line in text.splitlines():
        stripped = line.strip()
        if fence or stripped.startswith(('```', '~~~')):
            if not fence:
                fence = stripped[:3]
            elif stripped.startswith(fence):
                fence = None
            lines.append(line)
            in_item = False
            can_continue = False
            continue
        if not stripped or _BLOCK.match(stripped):
            lines.append(line)
            in_item = can_continue = False
            continue
        if _ITEM.match(stripped):
            lines.append(line)
            in_item = True
        elif can_continue and not _LABEL.match(stripped) and (in_item or stripped[0].islower()):
            lines[-1] = lines[-1].rstrip() + " " + stripped
        else:
            lines.append(line)
            in_item = False
        can_continue = not stripped.endswith((".", "!", "?", ":", "。", "！", "？", "："))
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def check_policy_language(content, tool_names):
    """Reject tool commands while leaving strategic language and numbers unrestricted."""
    words = set(re.findall(r"\b[a-z][a-z0-9_]*\b", content.lower()))
    identifiers = sorted(name for name in tool_names if "_" in name and name.lower() in words)
    assignments = re.findall(r"\b(?:mode|target|source|group|count|seconds)\s*=\s*[\w.-]+", content, re.IGNORECASE)
    assignments += re.findall(r'"(?:action|mode|target|source|group)"\s*:\s*"[^"\r\n]+"', content)
    commands = sorted(set(identifiers + assignments))
    if re.search(r"(?m)^ {0,3}(?:```|~~~)", content):
        commands.append("fenced code block")
    if commands:
        raise ValueError("Express these tool identifiers or parameters as natural-language strategy: "
                         + ", ".join(commands[:8]))


def _supply_costs(race):
    costs = {}
    for name in known_target_names("train", race=race):
        row = primary_unit(race, name)
        if row and row.get("food_required") is not None:
            costs[name] = float(row["food_required"])
    return costs


def _roster(text, costs, race, *, duplicates=None):
    aliases = {"tank": "siege_tank", "colossi": "colossus", "phoenixes": "phoenix",
               "sentries": "sentry", "roaches": "roach"}
    counts = {}
    for item in re.split(r",\s*(?:and\s+)?|\s+and\s+", text.lower().rstrip(" .")):
        match = re.fullmatch(r"(\d+)\s+([a-z_ ]+)", item.strip())
        if not match:
            raise ValueError(f"Use comma-separated counts and unit names. Check '{item}'.")
        name = "_".join(match[2].split())
        if name not in costs and name not in aliases and name.endswith("s"):
            name = name[:-1]
        name = aliases.get(name, name)
        if name in WORKER_UNIT_NAMES and name in costs:
            name = "worker"
        if name != "worker" and name not in costs:
            if race == "terran":
                target = get_target(name, race=race)
                if target and target.action in ("build", "morph_townhall", "research"):
                    field = "Economy" if name in ("command_center", "refinery") else "Production and technology"
                    raise ValueError(f"Count {name} under {field} in planning.md. It uses no army supply.")
            raise ValueError(f"Check '{item}' with query_unit_data. Include only workers and final unit forms.")
        count = int(match[1])
        if name in counts:
            issue = (f"Duplicate '{name}' entries ({counts[name]} and {count}). "
                     "Edit the original count to the intended total and remove the extra entry.")
            if duplicates is None:
                raise ValueError(issue)
            # Literal totals are useful for the receipt only. The draft remains invalid.
            duplicates.append(issue)
        counts[name] = counts.get(name, 0) + count
    return counts


def _breakdown(counts, costs):
    return ", ".join(f"{name.replace('_', ' ')} {count} x {costs[name]:g} = {count * costs[name]:g}"
                     for name, count in counts.items())


def _terran_roster_status(workers, army, capacity=None):
    total = workers + army
    difference = "below" if total < 200 else "above"
    capacity_status = (f"Capacity: {capacity:g}/200 from bases and Depots. " if capacity is not None else "")
    status = f"{capacity_status}Roster: {workers} workers + {army:g} army = {total:g}/200 supply"
    if total == 200:
        return status + "."
    return f"{status} ({abs(200 - total):g} {difference} target)."


def check_final_supply(policy, race, *, notes=None):
    """Return the verified final roster for comparison with the plan."""
    label = r"(?:Target roster|At 200 supply)" if race == "terran" else "At 200 supply"
    lines = re.findall(
        rf"^[ \t]*(?:[-*][ \t]+)?{label}[ \t]*[—–:-][ \t]*(.*)$",
        policy.replace("**", ""), re.IGNORECASE | re.MULTILINE,
    )
    if len(lines) != 1:
        if race == "terran":
            raise ValueError("Include one 'Target roster —' line with workers and unit counts.")
        raise ValueError("Include one 'At 200 supply —' line in policy.md with workers and unit counts.")
    costs = _supply_costs(race)
    counts = _roster(lines[0], costs, race)
    if "worker" not in counts:
        raise ValueError("Include the worker count in the target composition of policy.md.")
    workers = counts.pop("worker")
    army = sum(count * costs[name] for name, count in counts.items())
    total = workers + army
    if race == "terran" and total < 200:
        if notes is not None:
            notes.append(f"policy.md: {_terran_roster_status(workers, army)}")
    elif total != 200:
        if race == "terran":
            raise ValueError(f"policy.md: {_terran_roster_status(workers, army)} "
                             f"Army supply by type: {_breakdown(counts, costs)}.")
        change = "Add" if total < 200 else "Remove"
        raise ValueError(
            f"policy.md totals {total:g} supply ({workers} workers + {army:g} army). "
            f"{_breakdown(counts, costs)}. {change} {abs(200 - total):g} supply in total."
        )
    return workers, counts


def _policy_economy(policy):
    template = Path(__file__).with_name("terran_policy.md").read_text(encoding="utf-8")
    headings = [line for line in template.splitlines() if line.startswith(("## ", "**"))]
    lines = [line.strip() for line in policy.splitlines() if line.strip()]
    found = [line for line in lines if line in headings]
    if found != headings:
        missing = [h for h in headings if h not in found]
        raise ValueError("policy.md: keep the template headings in order, once each." +
                         (f" Missing: {', '.join(missing)}." if missing else ""))
    lines.append("")
    for heading in headings:
        if heading.startswith("**"):
            following = lines[lines.index(heading) + 1]
            if not following or following in headings or re.search(r"<[^<>]+>", following):
                raise ValueError(f"policy.md: fill in {heading}.")
    target = lines[lines.index("**Target Composition**") + 1:lines.index("## Macro Management")]
    if len(target) != 2 or not re.match(r"^[-*]?\s*(?:Target roster|At 200 supply)\b", target[1].replace("**", ""), re.I):
        raise ValueError("policy.md: Target Composition requires exactly two lines: Economy, then Target roster.")
    text = re.sub(r"^[-*]?\s*Economy\s*[—–:-]\s*", "", target[0].replace("**", ""), flags=re.I)
    try:
        return economy_counts(text)
    except ValueError as exc:
        raise ValueError(f"policy.md: {exc}") from exc


def _milestone_rows(plan):
    """Read just the development table, leaving feasibility notes free-form."""
    rows = []
    in_table = False
    width = None
    for line in plan.splitlines():
        if "|" not in line:
            if in_table:
                break
            continue
        cells = [part.strip().replace("**", "") for part in line.strip().strip("|").split("|")]
        if not in_table:
            # Older saved plans have separate worker allocation and supply columns.
            in_table = cells[0].lower() in {"milestone", "stage"} and len(cells) in (5, 8)
            width = len(cells)
            continue
        if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
            continue
        if len(cells) != width:
            raise ValueError(f"planning.md: use {width} columns on one line for '{cells[0]}'.")
        rows.append((cells, line))
    if len(rows) < 2:
        raise ValueError("Use the supplied five-column Milestone table in planning.md with an intermediate "
                         "milestone and a final row.")
    return rows


def check_milestone_supply(plan, race, final_roster=None, *, match=None, final_economy=None, policy=None,
                           row_issues=None):
    costs = _supply_costs(race)
    rows = _milestone_rows(plan)
    errors, totals, notes = [], [], []
    previous_workers = previous = None
    final_status = ""
    capacities = []
    milestones = []
    match = match or {}
    target_conflicts = []
    for index, (row, raw) in enumerate(rows):
        label = row[0] or f"Row {index + 1}"
        supply = cap = None
        if len(row) == 5:
            if race == "terran":
                # Read an explicit worker total at either end of the economy cell.
                row[2] = re.sub(r"^(.+?)\s*[,/]\s*(\d+\s*(?:workers?|scvs?))(?:\s+total)?$",
                                r"\2, \1", row[2], flags=re.I)
            worker = re.match(r"(\d+)\s*(workers?|scvs?|probes?|drones?)\b", row[2], re.I)
            if not worker:
                errors.append(f"{label}: use '<count> workers, <count> bases, <count> gas structures' "
                              "in Economy, with each count listed once.")
                continue
            worker_type = worker[2].lower().rstrip("s")
            if worker_type != "worker" and worker_type not in costs:
                errors.append(f"{label}: check the worker type for {race}.")
                continue
            workers, roster = int(worker[1]), row[4]
        else:
            split = re.fullmatch(r"(\d+)\s*/\s*(\d+)", row[3])
            supply = re.fullmatch(r"(\d+(?:\.5|\.0)?)\s*/\s*(\d+(?:\.5|\.0)?)", row[7])
            if not split or not supply:
                errors.append(f"{label}: use numeric pairs for mineral / gas workers and army / total supply.")
                continue
            workers, roster = int(split[1]) + int(split[2]), row[6]
        if previous_workers is not None and workers < previous_workers:
            notes.append(f"{label}: workers decrease from {previous_workers} to {workers}.")
        previous_workers = workers
        duplicates = [] if race == "terran" and len(row) == 5 else None
        try:
            units = {} if roster.lower() in {"-", "–", "—", "none"} else _roster(
                roster, costs, race, duplicates=duplicates)
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            continue
        if "worker" in units:
            column = "Economy" if len(row) == 5 else "Workers"
            errors.append(f"{label}: count workers only in the {column} column.")
            continue
        army = sum(count * costs[name] for name, count in units.items())
        total = workers + army
        totals.append(total)
        if row_issues is not None and total > 200:
            row_issues[index, "supply limit"] = raw
        if duplicates:
            errors.append(f"{label}: {' '.join(duplicates)} Estimate counts all listed entries.")
            if row_issues is not None:
                row_issues[index, "duplicate units"] = raw
        if race == "terran" and len(row) == 5:
            try:
                current, cap, issues = check_row(row, workers, units, total, match, previous)
                if previous:
                    for form in ("orbital_command", "planetary_fortress"):
                        if previous.production.get(form, 0) > current.production.get(form, 0):
                            notes.append(f"{row[1]}: completed {form} count falls. Check cumulative totals.")
                previous = current
                milestones.append(current)
                capacities.append(cap)
                if index == len(rows) - 1 and final_economy and (previous.bases, previous.gas) != final_economy:
                    target_conflicts.append(f"Economy differs. planning.md has {current.bases} bases, "
                                            f"{current.gas} gas structures. policy.md has {final_economy[0]} "
                                            f"bases, {final_economy[1]} gas structures.")
                if issues:
                    notes.append(f"{label}: " + " ".join(issues))
                if row_issues is not None:
                    if cap < min(total, 200):
                        row_issues[index, "supply capacity"] = raw
                    if any(issue.startswith("Missing ") for issue in issues):
                        row_issues[index, "prerequisites"] = raw
            except ValueError as exc:
                errors.append(f"{label} ({row[1]}): {exc}")
        final_terran = race == "terran" and index == len(rows) - 1
        if final_terran:
            final_status = _terran_roster_status(workers, army, cap)
            if total < 200 and not duplicates:
                notes.append(f"{label}: {final_status}")
            elif total > 200 or duplicates:
                errors.append(f"{label}: {final_status}")
        elif total > 200:
            errors.append(f"{label}: {workers} workers + {army:g} army = {total:g}, exceeding 200 supply.")
        elif duplicates:
            capacity = f", capacity {cap:g}" if cap is not None else ""
            errors.append(f"{label}: {workers} workers + {army:g} army = {total:g} supply{capacity}.")
        elif supply and (army, total) != (float(supply[1]), float(supply[2])):
            errors.append(f"{label}: computed {army:g} / {total:g} with {workers} workers, listed {row[7]}.")
        if index == len(rows) - 1:
            if total < 200 and race != "terran":
                errors.append(f"{label}: {workers} workers + {army:g} army = {total:g}, short by {200 - total:g} supply.")
            if (total > 200 or total < 200 and race != "terran") and units and not duplicates:
                errors.append(f"Army supply by type: {_breakdown(units, costs)}.")
            if final_roster is not None:
                planned = {"workers": workers, **units}
                written = {"workers": final_roster[0], **final_roster[1]}
                diff = [f"{key} {planned.get(key, 0)} vs {written.get(key, 0)}"
                        for key in sorted(planned.keys() | written.keys()) if planned.get(key, 0) != written.get(key, 0)]
                if diff:
                    (target_conflicts if race == "terran" else errors).append(
                        "Final worker or unit counts differ (planning.md vs policy.md): " + ", ".join(diff) + ".")
    matched = {}
    if milestones and len(milestones) == len(rows):
        notes.extend(research_issues(milestones))
        notes.extend(production_issues(milestones))
        if policy:
            matched, conflicts, warnings = check_opening(policy, milestones)
            notes.extend(conflicts)
            notes.extend(warnings)
    if errors:
        if final_status and totals[-1] == 200 and not duplicates:
            errors.append(f"{label}: {final_status}")
        if race == "terran":
            errors.extend(notes)
        raise ValueError("Check planning.md. " + " ".join(errors))
    notes[:0] = target_conflicts
    result = {"supply_by_row": totals, "notes": notes}
    if target_conflicts:
        result["target_conflicts"] = target_conflicts
    if capacities:
        result["milestone_times"] = [f"{m.seconds // 60}:{m.seconds % 60:02d}" for m in milestones]
        result["army_supply_by_row"] = [total - m.workers for total, m in zip(totals, milestones)]
        result["supply_cap_by_row"] = capacities
        result.update(interval_budget(milestones, match))
        if policy:
            result["compared_opening_fields"] = matched
        limit = match.get("game_time_limit_seconds")
        if limit and previous.seconds > limit:
            notes.append(f"The final target falls after the {limit:g}s match limit.")
    # Recalculate from the latest counts, independently of earlier calculator calls.
    batch = {name: count for name, count in units.items() if count}
    if batch:
        cost = calculate_production({"units": batch}, race)
        result["final_army_direct_cost"] = {key: cost[key] for key in ("minerals", "gas")}
    return result


def submission_spec(race="terran"):
    description = ("Submit policy.md after planning.md. Supply is checked on write. "
                   "Match the final worker and unit counts across both files.")
    if race == "terran":
        description = "Submit policy.md after reviewing it alongside planning.md."
    return ToolSpec(
        name="submit_strategy", kind="action",
        description=description,
        parameters={"type": "object", "properties": {"path": {"type": "string"}},
                    "required": ["path"], "additionalProperties": False},
    )


class Submission:
    def __init__(self, files, output="policy.md", *, race, tool_names=(), match=None):
        self.files, self.output = files, output
        self.race = race
        self.tool_names = tool_names
        self.match = match
        self.accepted = None
        self._review_sent = False
        self._issue_runs = {}

    def _check_plan(self, content, roster=None, economy=None, policy=None, row_issues=None):
        checks = check_milestone_supply(content, self.race, roster, match=self.match,
                                        final_economy=economy, policy=policy, row_issues=row_issues)
        if self.race == "terran" and "supply_cap_by_row" not in checks:
            raise ValueError("Use the current five-column Milestone table for new plans.")
        return checks

    def _validate_pair(self, content, plan, row_issues=None):
        errors, policy_notes = [], []
        final_roster = final_economy = None
        try:
            final_roster = check_final_supply(content, self.race, notes=policy_notes)
            if self.race == "terran":
                final_economy = _policy_economy(content)
        except ValueError as error:
            errors.append(str(error))
        try:
            check_policy_language(content, self.tool_names)
        except ValueError as error:
            errors.append(str(error))
        checks = {}
        if plan is not None:
            try:
                checks = self._check_plan(plan, final_roster, final_economy, content, row_issues)
            except ValueError as error:
                errors.append(str(error))
        if errors:
            raise ValueError(" ".join(errors))
        if self.race == "terran":
            workers, units = final_roster
            costs = _supply_costs(self.race)
            checks["supply"] = workers + sum(count * costs[name] for name, count in units.items())
            # Identical shortfalls in both drafts need only one review note.
            if not plan or checks["supply_by_row"][-1] != checks["supply"]:
                checks.setdefault("notes", []).extend(policy_notes)
        return checks, content

    def preview(self, relative):
        """Validate the current pair in either write order. Drafts stay editable."""
        if self.race != "terran" or relative != "planning.md":
            return self._preview(relative)
        issues = {}
        result = self._preview(relative, issues)
        self._issue_runs = {key: self._issue_runs.get(key, 0) + 1 for key in issues}
        recurring = [key for key, count in self._issue_runs.items() if count % 3 == 0]
        # A capacity warning in an earlier row must not hide an invalid roster.
        invalid = [key for key in recurring if key[1] in ("duplicate units", "supply limit")]
        if recurring:
            key = (invalid or recurring)[0]
            result["review_row"] = issues[key]
            result["redraft_plan"] = bool(invalid)
            action = ("Write the corrected planning.md with the other rows preserved." if invalid
                      else "Revise it as needed.")
            result["next_step"] = f"Repeated issue: {key[1]}. Review the entire flagged row. {action}"
        return result

    def _preview(self, relative, row_issues=None):
        plan, policy = self.files.path("planning.md"), self.files.path(self.output)
        try:
            if self.race != "terran":
                if relative == "planning.md":
                    return self._check_plan(plan.read_text(encoding="utf-8"))
                check_final_supply(policy.read_text(encoding="utf-8"), self.race)
                return {"supply": 200}
            table = plan.read_text(encoding="utf-8") if plan.is_file() else None
            if not policy.is_file():
                checked = self._check_plan(table, row_issues=row_issues)
                review = "Review the flagged milestones and revise as needed before writing policy.md."
                return {**checked, "next_step": review if checked.get("notes") or checked.get("budget_notes")
                        else "Write policy.md from these milestones. Use times or triggers for the build order."}
            checks, rendered = self._validate_pair(unwrap_strategy_markdown(policy.read_text(encoding="utf-8")),
                                                   table, row_issues)
            if table is None:
                return {**checks, "next_step": "Write the milestone table in planning.md."}
            feedback = {"supply": checks["supply"], "supply_cap": checks["supply_cap_by_row"][-1],
                        **{key: checks[key] for key in ("notes", "budget_notes") if checks.get(key)}}
            if relative == "planning.md":
                feedback.update({key: checks[key] for key in ("milestone_times", "army_supply_by_row",
                                 "supply_by_row", "supply_cap_by_row", "interval_costs") if key in checks})
            if not self._review_sent:
                feedback["review"] = {"planning.md": table, "policy.md": rendered}
                feedback["next_step"] = ("Review the two drafts before submitting. Compare the final roster with "
                                         "the supply goal and each operation with the units and research ready by then. "
                                         "Revise either draft as needed.")
                self._review_sent = True
            else:
                feedback["next_step"] = "Revise planning.md or policy.md if needed, then submit_strategy."
            if checks.get("target_conflicts"):
                feedback["next_step"] = "Reconcile the final targets in the two drafts before submitting."
            return feedback
        except ValueError as error:
            return {"validation_issue" if self.race == "terran" else "supply_issue": str(error)}

    def execute(self, relative):
        if self.accepted is not None:
            raise ValueError("Stage already completed")
        path = self.files.path(relative)
        if path.relative_to(self.files.root).as_posix() != self.output:
            raise ValueError(f"Submit the requested output file {self.output}")
        content = unwrap_strategy_markdown(path.read_text(encoding="utf-8"))
        if not content.strip():
            raise ValueError("The strategy file is empty")
        plan = self.files.path("planning.md")
        if not plan.is_file():
            raise ValueError("Write the milestone table in planning.md before submitting policy.md.")
        # Keep exact-match edits working until validation succeeds. Hash and
        # hand off the same normalized text that is saved in the workspace.
        table = plan.read_text(encoding="utf-8")
        checks, content = self._validate_pair(content, table)
        if checks.get("target_conflicts"):
            raise ValueError(" ".join(checks["target_conflicts"]))
        path.write_text(content, encoding="utf-8")
        self.accepted = {
            "accepted": True, "path": self.output, "characters": len(content),
            "sha256": digest(content), **checks,
            "checks": ["file_exists", "nonempty", "natural_language", "final_supply", "milestone_supply"],
        }
        if self.race == "terran":
            self.accepted["planning_sha256"] = digest(table)
            self.accepted["checks"].extend(["final_economy", "final_roster"])
            self.accepted["advisory_checks"] = ["supply_capacity", "prerequisites", "production_time_lower_bounds",
                                                "research_windows", "production_windows", "opening_consistency"]
        return self.accepted
