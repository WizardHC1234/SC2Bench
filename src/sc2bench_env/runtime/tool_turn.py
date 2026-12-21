"""One decision's tool calls: query immediately, stage actions, close on advance."""
from __future__ import annotations

from copy import deepcopy

from typing import Any, Callable, Mapping, Optional, Sequence
from uuid import uuid4

from sc2bench_env.interface.actions import (
    ActionValidationError,
    DecisionBatch,
    GameAction,
    parse_advance_action,
    parse_game_action,
)
from sc2bench_env.interface.tools import (
    KNOWLEDGE_TOOLS,
    READ_TOOLS,
    ToolCall,
    ToolResult,
    ToolSpec,
    known_tool_names,
    rejected_result,
    validate_tool_arguments,
)


_ORBITAL_ACTIONS = {"scan", "call_mule", "supply_drop"}


def _ability_preview(action, staged, abilities, race):
    """Report requests against decision-start facts. Actual casts happen in the backend."""
    name = action.action
    if name not in _ORBITAL_ACTIONS and name not in {"chrono_boost", "inject_larva", "spawn_creep_tumor"} and action.method != "recall":
        return None
    from sc2bench_env.catalog.knowledge import food_provided
    from sc2bench_env.catalog.registry import get_target

    requests = [item.action for item in (*staged, action)]
    if name in _ORBITAL_ACTIONS:
        costs = [get_target(item, race=race).energy for item in requests if item in _ORBITAL_ACTIONS]
        energies = abilities.get("orbital_energies")
        available = None
        if energies is not None and all(isinstance(value, (int, float)) for value in energies):
            # Energy cannot be pooled across Orbitals. One Orbital can cast on successive frames.
            if len(set(costs)) == 1 and costs[0] > 0:
                # The displayed energy is rounded. The backend's first-cast count is exact.
                ready = abilities.get("scan_ready")
                first = ready if ready is not None else sum(value >= costs[0] for value in energies)
                available = first + sum(max(0, int(value // costs[0]) - 1) for value in energies)
        facts = dict(orbital_casts=available, requested_casts=len(costs), requested_energy=sum(costs))
        if name == "supply_drop":
            facts.update(supply_per_drop=food_provided(race, "supply_depot"),
                         eligible_depots=abilities.get("supply_drop_targets"),
                         requested_drops=requests.count(name))
        if name == "call_mule":
            facts["eligible_mineral_lines"] = abilities.get("mule_target_count")
        return facts
    if name == "chrono_boost" or action.method == "recall":
        return dict(chrono_ready=abilities.get("chrono_ready"), recall_ready=abilities.get("recall_ready"),
                    chrono_targets=abilities.get("chrono_targets"),
                    chrono_requests=requests.count("chrono_boost"),
                    recall_requests=sum(item.method == "recall" for item in (*staged, action)))
    if name in {"inject_larva", "spawn_creep_tumor"}:
        return dict(inject_ready=abilities.get("inject_ready"), inject_targets=abilities.get("inject_targets"),
                    inject_queens=abilities.get("inject_queens"), inject_pending=abilities.get("inject_pending"),
                    creep_ready=abilities.get("spawn_creep_tumor_ready"),
                    inject_requests=requests.count("inject_larva"), creep_requests=requests.count("spawn_creep_tumor"))
    return None


class ToolTurnError(RuntimeError):
    """Agent protocol failure for this decision. Not a game-action rejection."""

    def __init__(self, code: str) -> None:
        if code not in {"missing_advance", "turn_invalid", "already_consumed", "turn_in_progress"}:
            raise ValueError(f"unsupported tool-turn error {code}")
        super().__init__(code)
        self.code = code


class ToolTurn:
    """Stages one decision. DecisionBatch stays here until the runner calls finish()."""

    def __init__(
        self,
        *,
        specs: Sequence[ToolSpec],
        race: str,
        observation: Mapping[str, Any],
        game_time_seconds: float,
        decision_index: int,
        record: Optional[Callable[..., None]] = None,
        preview_actions: Optional[
            Callable[[Sequence[GameAction]], Mapping[str, Any]]
        ] = None,
    ) -> None:
        self.turn_id = uuid4().hex
        self.race = race
        self._observation = deepcopy(observation)
        self._game_time = float(game_time_seconds)
        self._decision_index = int(decision_index)
        self._record = record
        self._preview_actions = preview_actions
        self._specs = {spec.name: spec for spec in specs}
        self._staged: list[GameAction] = []
        self._staged_calls: list[dict[str, Any]] = []
        self._normalizations: list[dict[str, Any]] = []
        self._batch: Optional[DecisionBatch] = None
        self._closed = False
        self._invalid = False
        self._consumed = False
        self._retired = False

    @property
    def active(self) -> bool:
        return not self._retired and not self._consumed

    def call(self, tool_call: ToolCall) -> ToolResult:
        if not isinstance(tool_call, ToolCall):
            return self._reject("invalid_arguments", "tool call must be a ToolCall", None)
        if not isinstance(tool_call.name, str) or not tool_call.name.strip():
            return self._reject("invalid_arguments", "tool name must be a non-empty string", None)
        tool_call = ToolCall(tool_call.name, deepcopy(tool_call.arguments))
        if self._retired or self._consumed:
            return self._reject("stale_turn", "this tool turn is no longer active", tool_call)
        if self._closed:
            self._invalid = True
            self._batch = None
            return self._reject("turn_closed", "advance already closed this decision", tool_call)
        spec = self._specs.get(tool_call.name)
        if spec is None:
            if tool_call.name in known_tool_names():
                return self._reject(
                    "unavailable_for_race",
                    f"{tool_call.name} is not available for {self.race}",
                    tool_call,
                )
            return self._reject("unknown_tool", f"unknown tool {tool_call.name}", tool_call)
        argument_error = validate_tool_arguments(spec, tool_call.arguments)
        if argument_error:
            return self._reject("invalid_arguments", argument_error, tool_call)
        if spec.kind in {"knowledge", "read"}:
            return self._query(spec, tool_call)
        if tool_call.name == "advance":
            return self._advance(tool_call)
        return self._stage(tool_call)

    def call_many(self, tool_calls: Sequence[ToolCall]) -> tuple[ToolResult, ...]:
        """Apply calls in order using the same semantics as repeated call()."""
        results: list[ToolResult] = []
        for tool_call in tool_calls:
            result = self.call(tool_call)
            results.append(result)
        return tuple(results)

    def finish(self) -> DecisionBatch:
        if self._consumed:
            raise ToolTurnError("already_consumed")
        if self._invalid or (self._closed and self._batch is None):
            self._consumed = True
            raise ToolTurnError("turn_invalid")
        if self._batch is None:
            self._consumed = True
            raise ToolTurnError("missing_advance")
        self._consumed = True
        batch = self._batch
        self._batch = None
        return batch

    def abort(self) -> None:
        self._staged.clear()
        self._staged_calls.clear()
        self._normalizations.clear()
        self._batch = None
        self._closed = True
        self._retired = True

    def retire(self) -> None:
        self._retired = True
        self._batch = None

    def _query(self, spec: ToolSpec, tool_call: ToolCall) -> ToolResult:
        from sc2bench_env.runtime.query_tools import run_query

        payload = run_query(
            tool_call.name, tool_call.arguments,
            observation=self._observation, race=self.race,
        )
        if not isinstance(payload, Mapping):
            payload = {"value": payload}
        error = payload.get("error")
        if isinstance(error, str) and error.startswith("unknown_tool"):
            return self._reject("unknown_tool", error, tool_call)
        if isinstance(error, str) and (
            "must be" in error or error.startswith("race must be")
        ):
            return self._reject("invalid_arguments", error, tool_call)
        result = ToolResult(status="ok", data=deepcopy(dict(payload)))
        self._record_call(spec.kind, tool_call, result)
        return result

    def _stage(self, tool_call: ToolCall) -> ToolResult:
        try:
            from sc2bench_env.catalog.aliases import normalize_target_aliases
            from sc2bench_env.interface.tools import parse_tool_call

            parsed = parse_tool_call(tool_call.to_dict())
            _internal, changes = normalize_target_aliases(
                parsed.to_internal_entry(), index=len(self._staged), race=self.race,
            )
            # Parse the public call itself so GameAction retains the public tool
            # name while its internal action is normalized for the runtime.
            action = parse_game_action(tool_call.to_dict(), race=self.race)
        except ActionValidationError as exc:
            return self._reject("invalid_arguments", str(exc), tool_call)

        abilities = self._observation.get("abilities") or {}
        if action.action == "call_mule" and abilities.get("mule_target_count") == 0:
            return self._reject("action_rejected", "No eligible mineral line for MULE deployment.", tool_call)

        preview: Mapping[str, Any] = {}
        if self._preview_actions is not None:
            preview = self._preview_actions((*self._staged, action))
        receipt = preview.get("receipt") if isinstance(preview, Mapping) else None
        if not isinstance(receipt, Mapping):
            receipt = {
                "name": action.action,
                "arguments": action.to_tool_call().get("arguments", {}),
                "result": "accepted",
            }
        outcome = str(receipt.get("result") or "accepted")
        data = self._action_result_data(tool_call, action, receipt, preview, changes)
        if outcome == "rejected":
            reason = str(receipt.get("reason") or "action rejected")
            data["execution"] = "not_staged"
            result = ToolResult(
                status="rejected",
                data={
                    **data,
                    "error": {"code": "action_rejected", "message": reason},
                },
            )
            self._record_call("action", tool_call, result)
            return result
        no_op = outcome in {"idempotent_noop", "ignored_duplicate_action_id"}
        if (
            action.action == "cancel"
            and outcome == "accepted"
            and receipt.get("reason") == "cleared_waiting=0"
        ):
            no_op = True
            from sc2bench_env.catalog.registry import get_target

            target = get_target(action.target, race=self.race)
            if target and target.kind == "ability" and target.semantics == "oneshot":
                staged = any(item.action == target.action for item in self._staged)
                state = "The request remains staged." if staged else "No such request is staged this turn."
                data["effect"]["reason"] = (
                    f"{target.name} is an ability and cannot be cancelled through the production queue. {state}"
                )
        if no_op:
            data["execution"] = "no_change"
            result = ToolResult(status="no_op", data=data)
            self._record_call("action", tool_call, result)
            return result

        if action.action == "scout":
            data["effect"]["replaces_scout"] = bool(self._observation.get("scouting")) or any(
                previous.action == "scout" for previous in self._staged
            )
        ability = _ability_preview(action, self._staged, abilities, self.race)
        if ability is not None:
            if action.action == "supply_drop":
                ability["supply_cap"] = (self._observation.get("economy") or {}).get("supply_cap")
            data["effect"]["ability"] = ability
        self._normalizations.extend(changes)
        self._staged.append(action)
        self._staged_calls.append(tool_call.to_dict())
        result = ToolResult(status="staged", data=data)
        self._record_call("action", tool_call, result)
        return result

    def _action_result_data(
        self,
        tool_call: ToolCall,
        action: GameAction,
        receipt: Mapping[str, Any],
        preview: Mapping[str, Any],
        normalizations: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        arguments = dict(tool_call.arguments)
        if "target" in arguments and action.target is not None:
            arguments["target"] = action.target
        if "units" in arguments and action.units is not None:
            arguments["units"] = dict(action.units)
        if tool_call.name == "scout" and action.route is not None:
            from sc2bench_env.interface.actions import route_payload
            arguments["route"] = route_payload(action.route)
        effect: dict[str, Any] = {}
        data: dict[str, Any] = {
            "action": tool_call.name,
            "request": dict(arguments),
            "effect": effect,
            "execution": "not_started_until_advance",
        }
        receipt_details = receipt.get("details")
        has_cancel_effect = (
            action.action == "cancel"
            and isinstance(receipt_details, Mapping)
            and receipt_details.get("removed_unstarted") is not None
        )
        if receipt.get("reason") is not None and not has_cancel_effect:
            effect["reason"] = receipt.get("reason")
        if isinstance(receipt_details, Mapping):
            effect.update(dict(receipt_details))
            if effect.get("execution") is not None:
                data["execution"] = effect.pop("execution")
        if (effect.get("reason") == "insufficient_units" and action.source == "group_0"
                and effect.get("missing")):
            missing = effect["missing"]
            # Only confirmed facts. Unavailable units need not be in combat.
            for key, counts in (
                ("home_defense", preview.get("home_defense")),
                ("bunker_garrison", preview.get("bunker_garrison")),
                ("outside_pool", preview.get("outside_pool")),
                ("in_production", (preview.get("production_in_progress") or {}).get("training")),
            ):
                matching = {name: n for name, n in (counts or {}).items() if name in missing and n}
                if matching:
                    effect[key] = matching
        for key in ("group", "destination", "sources"):
            value = (receipt.get("arguments") or {}).get(key) if isinstance(
                receipt.get("arguments"), Mapping
            ) else None
            if value is not None:
                effect[key] = value
        if normalizations:
            data["normalizations"] = [dict(row) for row in normalizations]

        before = preview.get("before_priority") if isinstance(preview, Mapping) else None
        after = preview.get("after_priority") if isinstance(preview, Mapping) else None
        target_action = action.target_action if action.action == "cancel" else action.action
        target = action.target or ""
        if isinstance(before, Sequence) and isinstance(after, Sequence) and target_action in {
            "build", "train", "research", "morph_townhall",
        }:
            def total(rows: Sequence[Any]) -> int:
                return sum(
                    int(row.get("remaining") or 0)
                    for row in rows if isinstance(row, Mapping)
                    and row.get("action") == target_action
                    and row.get("target") == target
                )
            effect["unfinished_before"] = total(before)
            effect["unfinished_after"] = total(after)
            if (
                receipt.get("result", "accepted") == "accepted"
                and action.action in {"build", "train", "research", "morph_townhall"}
            ):
                effect["added"] = int(action.count or 1)
                if action.action == "train":
                    from sc2bench_env.interface.observations import living_units
                    def unstarted(rows):
                        amounts = [r.get("waiting_to_produce") for r in rows
                                   if r.get("action") == "train" and r.get("target") == target]
                        return sum(amounts) if None not in amounts else None

                    training = (preview.get("production_in_progress") or {}).get("training")
                    data["train_totals"] = {
                        "living": living_units(self._observation).get(target, 0),
                        "in_production": training.get(target, 0) if isinstance(training, Mapping) else None,
                        "before": unstarted(before),
                        "after": unstarted(after),
                    }
        if (
            action.action == "cancel"
            and effect.get("removed_unstarted") is None
            and isinstance(receipt.get("reason"), str)
        ):
            prefix = "cleared_waiting="
            if str(receipt["reason"]).startswith(prefix):
                raw = str(receipt["reason"])[len(prefix):]
                if raw.isdigit():
                    effect["matched_unstarted"] = int(raw)
        self._attach_command_state(data, tool_call, preview)
        if (action.action == "combat" and action.units
                and action.source in {None, "group_0"}
                and isinstance(preview.get("available_army"), Mapping)):
            effect["available_after_staging"] = dict(preview["available_army"])
        return data

    def _attach_command_state(self, data, tool_call, preview, *, unchanged=False):
        if tool_call.name in {"build", "train", "research", "morph_townhall", "cancel"}:
            rows = preview.get("after_priority")
            if isinstance(rows, list):
                data["production_tasks"] = rows
                if any(row.get("shortfall") for row in rows):
                    from sc2bench_env.runtime.query_tools import production_stockpile
                    data["stockpile"] = production_stockpile(self._observation)
                    effect = data["effect"]
                    removed = effect.get("removed_unstarted", effect.get("matched_unstarted", 0))
                    if (tool_call.name == "cancel" and removed) or any(a.action == "cancel" for a in self._staged):
                        data["queue_edited"] = True
            if isinstance(preview.get("production_in_progress"), Mapping):
                data["production_in_progress"] = dict(preview["production_in_progress"])
        if tool_call.name in {"dispatch_group", "attack_group", "defend_group",
                              "reinforce_group", "merge_groups", "retreat_group"}:
            args = tool_call.arguments
            effect = data.get("effect") or {}
            names = {args[k] for k in ("source", "destination", "group")
                     if isinstance(args.get(k), str)}
            names.update(effect[k] for k in ("group", "destination")
                         if isinstance(effect.get(k), str))
            sources = args.get("sources")
            if isinstance(sources, (list, tuple)):
                names.update(s for s in sources if isinstance(s, str))
            def related(rows):
                return [r for r in rows or [] if r.get("group") in names]
            if "after_groups" in preview:
                data["combat_state"] = {
                    "scope": "action_related_groups",
                    "before": related(preview.get("after_groups") if unchanged else preview.get("before_groups")),
                    "after": related(preview.get("after_groups")),
                    "other_groups": [r for r in preview.get("after_groups") or []
                                     if r.get("group") not in names],
                    "home_available": dict(preview.get("available_army") or {}),
                }

    def _advance(self, tool_call: ToolCall) -> ToolResult:
        try:
            advance = parse_advance_action(tool_call.to_dict(), race=self.race)
        except ActionValidationError as exc:
            return self._reject("invalid_arguments", str(exc), tool_call)
        raw = tuple(self._staged_calls) + (tool_call.to_dict(),)
        self._batch = DecisionBatch(
            actions=tuple(self._staged), advance=advance, raw=raw,
            normalizations=tuple(self._normalizations),
            receipts_delivered=True,
        )
        self._closed = True
        result = ToolResult(
            status="decision_ready",
            decision_boundary=True,
            data={
                "action": "advance",
                "request": {"seconds": advance.seconds},
                "effect": {"submitted_actions": len(self._staged)},
                "execution": "decision_boundary",
            },
        )
        self._record_call("action", tool_call, result)
        return result

    def _reject(self, code: str, message: str, tool_call: Optional[ToolCall]) -> ToolResult:
        result = rejected_result(code, message)
        if tool_call is not None:
            spec = self._specs.get(tool_call.name)
            if spec is not None:
                kind = spec.kind
            elif tool_call.name in KNOWLEDGE_TOOLS:
                kind = "knowledge"
            elif tool_call.name in READ_TOOLS:
                kind = "read"
            elif tool_call.name in known_tool_names():
                kind = "action"
            else:
                kind = "unknown"
            if kind == "action":
                data = {
                    "action": tool_call.name,
                    "request": dict(tool_call.arguments) if isinstance(tool_call.arguments, Mapping) else {},
                    "effect": {}, "execution": "not_staged",
                    "error": {"code": code, "message": message},
                }
                if self._preview_actions is not None and not self._closed:
                    self._attach_command_state(
                        data, tool_call, self._preview_actions(tuple(self._staged)), unchanged=True,
                    )
                result = ToolResult(
                    status="rejected",
                    data=data,
                )
            self._record_call(kind, tool_call, result)
        return result

    def _record_call(self, kind: str, tool_call: ToolCall, result: ToolResult) -> None:
        if self._record is None or not tool_call.name:
            return
        self._record(
            # Kind describes the tool family. Rejection is a result status and
            # must not erase whether this was an action, read or knowledge call.
            kind=kind,
            call=tool_call.to_dict(),
            result=result,
            game_time_seconds=self._game_time,
            decision_index=self._decision_index,
            turn_id=self.turn_id,
        )
