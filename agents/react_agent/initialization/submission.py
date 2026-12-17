"""Submit a stage artifact, without assessing its strategic quality."""
import re

from sc2bench_env.catalog.knowledge import primary_unit
from sc2bench_env.catalog.registry import known_target_names
from sc2bench_env.interface.observations import WORKER_UNIT_NAMES
from sc2bench_env.interface.tools import ToolSpec
from .files import digest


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


def _roster(text, costs):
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
            raise ValueError(f"Check '{item}' with query_unit_data. Include only workers and final unit forms.")
        if name in counts:
            raise ValueError(f"List the total count for '{name}' once.")
        counts[name] = int(match[1])
    return counts


def check_final_supply(policy, race):
    """Return the verified final roster for comparison with the plan."""
    lines = re.findall(
        r"^[ \t]*(?:[-*][ \t]+)?At 200 supply[ \t]*[—–:-][ \t]*(.*)$",
        policy.replace("**", ""), re.IGNORECASE | re.MULTILINE,
    )
    if len(lines) != 1:
        raise ValueError("Include one 'At 200 supply —' line in policy.md with workers and unit counts.")
    costs = _supply_costs(race)
    counts = _roster(lines[0], costs)
    if "worker" not in counts:
        raise ValueError("Include the worker count in the 200-supply line of policy.md.")
    workers = counts.pop("worker")
    army = sum(count * costs[name] for name, count in counts.items())
    total = workers + army
    if total != 200:
        change = "Add" if total < 200 else "Remove"
        breakdown = ", ".join(
            f"{name.replace('_', ' ')} {count} x {costs[name]:g} = {count * costs[name]:g}"
            for name, count in counts.items()
        )
        raise ValueError(
            f"policy.md totals {total:g} supply ({workers} workers + {army:g} army). "
            f"Supply by type (count x supply each): workers {workers} x 1 = {workers}, {breakdown}. "
            f"{change} {abs(200 - total):g} supply in total. Adjust counts by that exact supply "
            "difference and update any related targets."
        )
    return workers, counts


def _milestone_rows(plan):
    """Read just the development table, leaving feasibility notes free-form."""
    rows = []
    in_table = False
    for line in plan.splitlines():
        if "|" not in line:
            if in_table:
                break
            continue
        cells = [part.strip().replace("**", "") for part in line.strip().strip("|").split("|")]
        if not in_table:
            in_table = cells[0].lower() in {"milestone", "stage"} and len(cells) == 8
            continue
        if all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells):
            continue
        if len(cells) != 8:
            raise ValueError(f"planning.md: use eight columns on one line for '{cells[0]}'.")
        rows.append(cells)
    if len(rows) < 2:
        raise ValueError("Use the eight-column Milestone table in planning.md with an intermediate "
                         "milestone and a final 200-supply row. See reference/planning_template.md.")
    return rows


def check_milestone_supply(plan, race, final_roster):
    costs = _supply_costs(race)
    rows = _milestone_rows(plan)
    errors = []
    for index, row in enumerate(rows):
        label = row[0] or f"Row {index + 1}"
        split = re.fullmatch(r"(\d+)\s*/\s*(\d+)", row[3])
        supply = re.fullmatch(r"(\d+(?:\.5|\.0)?)\s*/\s*(\d+(?:\.5|\.0)?)", row[7])
        if not split or not supply:
            errors.append(f"{label}: use numeric pairs for mineral / gas workers and army / total supply.")
            continue
        workers = int(split[1]) + int(split[2])
        try:
            units = {} if row[6].lower() in {"-", "–", "—", "none"} else _roster(row[6], costs)
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
            continue
        if "worker" in units:
            errors.append(f"{label}: count workers only in the Workers column.")
            continue
        army = sum(count * costs[name] for name, count in units.items())
        total = workers + army
        if total > 200:
            errors.append(f"{label}: {workers} workers + {army:g} army = {total:g}, exceeding 200 supply.")
        elif (army, total) != (float(supply[1]), float(supply[2])):
            errors.append(f"{label}: computed {army:g} / {total:g} with {workers} workers, listed {row[7]}.")
        if index == len(rows) - 1 and (workers, units) != final_roster:
            errors.append(f"{label}: align the final worker and unit counts with 'At 200 supply' in policy.md.")
    if errors:
        raise ValueError("Check planning.md. " + " ".join(errors))


def submission_spec():
    return ToolSpec(
        name="submit_strategy", kind="action",
        description="Submit policy.md after writing the milestone table in planning.md. Checks each row's supply and matches the last roster to the 'At 200 supply' line. Correct any errors and resubmit.",
        parameters={"type": "object", "properties": {"path": {"type": "string"}},
                    "required": ["path"], "additionalProperties": False},
    )


class Submission:
    def __init__(self, files, output="policy.md", *, race, tool_names=()):
        self.files, self.output = files, output
        self.race = race
        self.tool_names = tool_names
        self.accepted = None

    def execute(self, relative):
        if self.accepted is not None:
            raise ValueError("Stage already completed")
        path = self.files.path(relative)
        if path.relative_to(self.files.root).as_posix() != self.output:
            raise ValueError(f"Submit the requested output file {self.output}")
        content = unwrap_strategy_markdown(path.read_text(encoding="utf-8"))
        if not content.strip():
            raise ValueError("The strategy file is empty")
        check_policy_language(content, self.tool_names)
        plan = self.files.path("planning.md")
        if not plan.is_file():
            raise ValueError("Write the milestone table in planning.md before submitting policy.md.")
        # Keep exact-match edits working until validation succeeds. Hash and
        # hand off the same normalized text that is saved in the workspace.
        final_roster = check_final_supply(content, self.race)
        check_milestone_supply(plan.read_text(encoding="utf-8"), self.race, final_roster)
        path.write_text(content, encoding="utf-8")
        self.accepted = {
            "accepted": True, "path": self.output, "characters": len(content),
            "sha256": digest(content), "checks": ["file_exists", "nonempty", "natural_language", "final_supply", "milestone_supply"],
        }
        return self.accepted
