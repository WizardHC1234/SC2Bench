"""Turn structured platform input into supplier-neutral LLM text."""
from __future__ import annotations


from typing import Any, Mapping, Optional, Sequence

from sc2bench_env.adapters.llm.tool_results import render_tool_result
from sc2bench_env.catalog.aliases import formatting_only
from sc2bench_env.interface.agent import AgentInput
from sc2bench_env.interface.observation_text import render_feedback_text, army_order_text, production_wait
from sc2bench_env.interface.observations import render_observation_text
from sc2bench_env.interface.platform_prompt import (
    PromptParts,
    default_prompt_parts,
    render_prompt,
)
from sc2bench_env.interface.platform_rules import DECISION_REQUEST
from sc2bench_env.interface.races import require_supported_own_race
from sc2bench_env.interface.tools import ToolCall, ToolResult, ToolSpec


def _compact_value(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, Mapping):
        return ", ".join(f"{name} {item}" for name, item in value.items()) or "none"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return ", ".join(str(item) for item in value) or "none"
    return str(value)


def _queue_state(row, *, added=None, stockpile=None, queue_edited=False):
    """Report the unfulfilled portion of one request, including split training."""
    if row.get("submission") == "staged":
        state = f"Staged (+{added})" if added else "Staged"
    else:
        raw = row.get("state") or "unknown"
        state = {
            "waiting_to_start": "Submitted, waiting",
            "worker_en_route": "Worker en route",
            "under_construction": "Under construction",
            "in_production": "In production",
            "in_progress": "In progress",
        }.get(raw, raw)
        if row.get("action") == "train":
            paid, waiting = row.get("in_production"), row.get("waiting_to_produce")
            if paid is None or waiting is None:
                state += " (paid/unstarted split unknown)"
            elif paid and waiting:
                state = f"{paid} paid, {waiting} waiting"
            elif paid:
                state = "In production (paid)"
            elif waiting:
                state = "Submitted, waiting"
    reason = row.get("waiting_for")
    # A preview can carry the previous blocker after the entire unpaid
    # remainder has been cancelled. The paid units are still training.
    if reason and not (row.get("action") == "train" and row.get("waiting_to_produce") == 0):
        blocker = ("Blocked: producer busy" if reason == "producer_busy" and not row.get("shortfall") else
                   production_wait(row, stockpile, queue_edited=queue_edited))
        if state == "Submitted, waiting" and row.get("shortfall"):
            state = "Submitted"
        state += f" | {blocker}"
    cancellable = row.get("cancellable_count")
    if cancellable:
        state += f" | Cancellable: {cancellable}"
    elif "cancellable_count" in row and cancellable is None:
        state += " | Cancellable: unknown"
    return state


def _production_lines(data, *, added=None):
    rows = data.get("production_tasks")
    lines = []
    paid = {}
    split_known = isinstance(rows, list)
    if isinstance(rows, list):
        request = data.get("request") or {}
        lines.append("Production queue (execution order):")
        for index, row in enumerate(rows, 1):
            action = row.get("action")
            target = str(row.get("target") or "unknown")
            # A new request is appended. Earlier staged requests may have the same target.
            latest = (index == len(rows) and action == data.get("action")
                      and target == request.get("target"))
            if action == "train" and row.get("submission") != "staged":
                count = row.get("in_production")
                if count is None:
                    split_known = False
                elif count:
                    paid[target] = paid.get(target, 0) + count
            if row.get("to"):
                target += f" -> {row['to']}"
            state = _queue_state(row, added=added if latest else None, stockpile=data.get("stockpile"),
                                 queue_edited=data.get("queue_edited", False))
            lines.append(f"{index}. {action} {target} x{row.get('remaining', '?')} | {state}")
        if not rows:
            lines.append("none")

    # Construction and research can outlive their requests. Training is already
    # visible in the queue when its paid counts exactly match the game snapshot.
    native = data.get("production_in_progress")
    if isinstance(native, Mapping):
        for key in ("construction", "training", "research"):
            observed = native.get(key)
            if key == "training":
                if split_known and observed == paid:
                    continue
            elif observed is not None and not observed:
                continue
            lines.append(f"- {key.title()}: {_compact_value(observed)}")
    return lines


def _army_counts(items):
    return _compact_value(dict(sorted((items or {}).items())))


def _available_counts(items):
    from sc2bench_env.interface.races import deployment_counts
    general, restricted = deployment_counts(items)
    return _army_counts(general) + (f" | Defense only: {_army_counts(restricted)}" if restricted else "")


def _ability_lines(facts, tool):
    def shown(key):
        return _compact_value(facts.get(key))

    if "orbital_casts" in facts:
        available, requested = facts["orbital_casts"], facts["requested_casts"]
        line = (f"Orbital casts: {shown('orbital_casts')} from observed energy, "
                f"{requested} requested this turn ({facts['requested_energy']} energy)")
        if available is not None:
            line += (f", {available - requested} more covered" if requested <= available
                     else f", short by {requested - available} at current energy")
        yield line
        if "eligible_depots" in facts:
            yield (f"Supply Drop: +{facts['supply_per_drop']} capacity per depot, "
                   f"{shown('eligible_depots')} eligible at decision start, {facts['requested_drops']} requested")
            if facts["eligible_depots"] == 0:
                yield "No eligible Supply Depot now."
        if "eligible_mineral_lines" in facts:
            yield f"Eligible mineral lines: {shown('eligible_mineral_lines')}"
    elif "chrono_ready" in facts:
        yield (f"Nexus at decision start: {shown('chrono_ready')} with Chrono energy, "
               f"main Nexus Recall ready={shown('recall_ready')}")
        if tool == "chrono_boost" and facts.get("chrono_targets") == {}:
            yield "No eligible target now. Chrono Boost requires a completed building with active production or research."
        elif facts.get("chrono_targets") is not None:
            from sc2bench_env.interface.observation_text import counts
            yield "Eligible Chrono Boost targets at decision start: " + counts(facts["chrono_targets"])
        yield f"Requested this turn: Chrono Boost {facts['chrono_requests']}, Recall {facts['recall_requests']}"
    elif "inject_ready" in facts:
        if facts.get("inject_queens") is not None:
            inject = (f"available Queens for Inject={shown('inject_queens')}, "
                      f"eligible town halls={shown('inject_targets')}, pending injections={shown('inject_pending')}")
        else:
            inject = f"Inject ready={shown('inject_ready')} (targets={shown('inject_targets')})"
        yield f"At decision start: {inject}, creep spread sources={shown('creep_ready')} including tumors"
        if tool == "inject_larva" and facts.get("inject_targets") == 0:
            yield "No eligible town hall now."
        if tool == "spawn_creep_tumor" and facts.get("creep_ready") == 0:
            yield "No available creep spread source now."
        yield f"Requested this turn: Inject {facts['inject_requests']}, creep spread {facts['creep_requests']}"


def _action_result_text(status: str, data: Mapping[str, Any]) -> str:
    tool = str(data.get("action") or "action")
    arguments = data.get("request") if isinstance(data.get("request"), Mapping) else {}
    effect = data.get("effect") if isinstance(data.get("effect"), Mapping) else {}
    target = arguments.get("target")
    count = arguments.get("count")
    if tool == "cancel":
        target = f"{arguments.get('target_action')} {target}"
    elif tool == "morph_townhall":
        target = f"{target} -> {arguments.get('to')}"
    lines = [f"Status: {status}"]
    staged_group = status == "staged" and isinstance(data.get("combat_state"), Mapping)
    added = effect.get("added")
    before = effect.get("unfinished_before")
    after = effect.get("unfinished_after")
    if tool in {"train", "build", "research", "morph_townhall", "cancel"} and target:
        lines[0] += f" | {tool} {target}"
        if added is not None:
            lines[0] += f" x{added}"
    if tool == "cancel" and status == "staged":
        lines.append("Unstarted requests are unpaid. Cancelling them returns no resources.")
    if added is not None:
        totals = data.get("train_totals")
        if totals:
            paid = totals["in_production"]
            lines.append(f"Living: {totals['living']} | In production: {paid if paid is not None else 'unknown'} | "
                         f"Unstarted: {_compact_value(totals['before'])} -> {_compact_value(totals['after'])}")
        elif before is not None or after is not None:
            lines.append(f"Unfinished: {_compact_value(before)} -> {_compact_value(after)}")
    elif effect.get("removed_unstarted") is not None:
        removed = effect["removed_unstarted"]
        remaining = effect.get("remaining_unstarted")
        change = (f"Unstarted: {remaining + removed} -> {remaining} (removed {removed})"
                  if remaining is not None else f"Removed {removed} unstarted")
        if effect.get("protected_started_or_paid"):
            change += f" | Started or paid retained: {effect['protected_started_or_paid']}"
        if effect.get("unremoved_count"):
            change += f" | Unavailable: {effect['unremoved_count']}"
        lines.append(change)
    elif effect.get("matched_unstarted") is not None:
        lines.append(f"Change: removed {effect['matched_unstarted']} matching unstarted work")
    elif staged_group:
        if tool in {"dispatch_group", "reinforce_group"}:
            destination = arguments.get("destination") or effect.get("group")
            lines.append(f"{tool}: {arguments.get('source')} -> {destination}")
            lines.append(f"Units: {_army_counts(arguments.get('units'))}")
        else:
            lines[0] += f" | {tool}"
    elif status == "staged" and effect.get("ability"):
        lines[0] += f" | {tool} request" + (f" for {target}" if target else "")
    elif status == "staged":
        subject = " ".join(str(item) for item in (tool, target) if item not in {None, ""})
        if type(count) is int:
            subject += f" x{count}"
        lines.append(f"Change: staged {subject}".rstrip())
    if "replaces_scout" in effect:
        route = arguments.get("route")
        shown = "automatic expansion sweep" if route == "all" else " -> ".join(route or ())
        lines.append(f"Route: {shown} | Will replace active scout: {'yes' if effect['replaces_scout'] else 'no'}")
    if effect.get("ability"):
        lines.extend(_ability_lines(effect["ability"], tool))
    if not staged_group and effect.get("group") is not None:
        lines.append(f"Group: {effect['group']}")
    if isinstance(effect, Mapping):
        for key in ("requested", "available", "missing", "reinforcement", "blocked"):
            if staged_group and key in {"requested", "reinforcement"}:
                continue
            value = effect.get(key)
            if value is not None:
                shown = (_available_counts(value) if key == "available" and isinstance(value, Mapping) else
                         _army_counts(value) if "combat_state" in data and isinstance(value, Mapping)
                         else _compact_value(value))
                lines.append(f"{key.title()}: {shown}")
    available = effect.get("available_after_staging")
    if isinstance(available, Mapping) and "combat_state" not in data:
        lines.append(f"Available after staging: {_available_counts(available)}")
    if effect.get("queen_allowed_for") == "defend":
        lines.append("Defense only: queen")
    if effect.get("reason") is not None:
        lines.append(f"Reason: {effect['reason']}")
    error = data.get("error")
    if (
        effect.get("reason") is None
        and isinstance(error, Mapping)
        and error.get("message") is not None
    ):
        lines.append(f"Reason: {error['message']}")
    execution = data.get("execution")
    execution_text = {
        "not_started_until_advance": "awaiting advance",
        "transfer_pending": "transfer pending",
        "not_staged": "not staged",
        "no_change": "no change",
    }.get(str(execution), str(execution) if execution else None)
    if execution_text:
        if effect.get("ability") and status == "staged":
            execution_text += " (not cast, no energy spent yet)"
        lines.append(f"Execution: {execution_text}")
    lines.extend(_production_lines(data, added=added if status == "staged" else None))
    combat = data.get("combat_state")
    if isinstance(combat, Mapping):
        before = {r["group"]: r for r in combat.get("before", [])}
        for row in combat.get("after", []):
            group = row["group"]
            old = before.get(group)
            order = army_order_text(row.get("order"), row.get("target"))
            if old and (old.get("order"), old.get("target")) != (row.get("order"), row.get("target")):
                order = f"{army_order_text(old.get('order'), old.get('target'))} -> {order}"
            observed, allocated = row.get("observed_units"), row.get("allocated_units")
            if staged_group and observed != allocated:
                lines.append(f"{group}: {order}")
                lines.append(f"  Current: {_army_counts(observed)}")
                lines.append(f"  Planned: {_army_counts(allocated)}")
            else:
                lines.append(f"- {group}: {order}; allocated {_army_counts(allocated)}")
                if observed != allocated:
                    lines.append(f"  Observed units at decision: {_army_counts(observed)}")
            if row.get("method"):
                lines.append(f"  Return method: {row['method']}; arrival pending")
            if row.get("merge_pending_into"):
                lines.append(f"  Merge pending into: {row['merge_pending_into']}")
            if row.get("pending_merge_sources"):
                lines.append(f"  Merge pending from: {_compact_value(row['pending_merge_sources'])}")
            for transfer in row.get("pending_transfers") or ():
                lines.append(f"  Transfer pending from {transfer.get('source')}: "
                             f"{_army_counts(transfer.get('units'))}")
        if status == "rejected" and combat.get("other_groups"):
            lines.append("Unchanged groups:")
            for row in combat["other_groups"]:
                lines.append(f"- {row['group']}: {army_order_text(row.get('order'), row.get('target'))}; "
                             f"allocated {_army_counts(row.get('allocated_units'))}")
        if arguments.get("source") != "group_0" or effect.get("available") != combat.get("home_available"):
            lines.append(f"Home available after staging: {_available_counts(combat.get('home_available'))}")
    normalizations = data.get("normalizations")
    if isinstance(normalizations, Sequence) and not isinstance(normalizations, (str, bytes)):
        for row in normalizations:
            if isinstance(row, Mapping) and not formatting_only(row):
                lines.append(
                    f"Normalized: {row.get('original')} -> {row.get('canonical')}"
                )
    return "\n".join(lines)


class LLMAdapter:
    """Renders platform facts. It does not call a model or keep a session."""

    def __init__(self, prompt_parts: Optional[PromptParts] = None, *, race: str = "terran") -> None:
        require_supported_own_race(race)
        self.race = race
        self.prompt_parts = prompt_parts if prompt_parts is not None else default_prompt_parts(self.race)

    def system_prompt(self) -> str:
        return render_prompt(self.prompt_parts)

    def render_tools(self, specs: Sequence[ToolSpec]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": dict(spec.parameters),
                },
            }
            for spec in specs
        ]

    def render_input(self, request: AgentInput) -> str:
        from sc2bench_env.adapters.llm.observation import platform_messages

        observation = request.observation.to_dict()
        previous = getattr(request.observation, "text_previous", None)
        feedback = request.feedback.to_dict() if request.feedback is not None else None
        return platform_messages("", observation, feedback, previous=previous)[1]["content"]

    def render_tool_result(self, call: ToolCall, result: ToolResult | Mapping[str, Any]) -> str:
        if isinstance(result, ToolResult):
            if result.status == "ok":
                return render_tool_result(call.name, result.data)
            if result.status == "staged":
                return _action_result_text("staged", result.data)
            if result.status == "no_op":
                return _action_result_text("no_op", result.data)
            if result.status == "decision_ready":
                data = result.data
                request = data.get("request") if isinstance(data.get("request"), Mapping) else {}
                effect = data.get("effect") if isinstance(data.get("effect"), Mapping) else {}
                return (
                    f"Status: decision_ready\n"
                    f"Submitted actions: {effect.get('submitted_actions')}\n"
                    f"Requested advance: {request.get('seconds')} seconds"
                )
            error = result.data.get("error") if isinstance(result.data, Mapping) else {}
            if not isinstance(error, Mapping):
                error = {}
            if result.data.get("action"):
                return _action_result_text("rejected", result.data)
            return (
                f"Status: rejected\n"
                f"Reason: {error.get('message')}\n"
                f"Code: {error.get('code')}"
            )
        return render_tool_result(call.name, result)
