"""Ordered demand queue: append, idempotent research, cancel, action_id retry."""
from __future__ import annotations


from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set
from uuid import uuid4

from sc2bench_env.interface.actions import (
    ActionValidationError,
    DecisionBatch,
    GameAction,
)
from sc2bench_env.interface.feedback import ActionReceipt
from sc2bench_env.interface.races import require_supported_own_race
from sc2bench_env.interface.actions import route_payload
from sc2bench_env.runtime.task import (
    ACTIVE_DEMAND_STATES,
    Demand,
    DemandState,
    train_birth_allowance,
    pending_morph_source_counts,
)


def _parse_unit_shortage(reason: Optional[str]) -> Optional[dict]:
    """Read requested, available and missing from an insufficient_units failure."""
    parts = str(reason or "").split(":")
    if len(parts) < 2 or parts[0] != "insufficient_units" or "=" in parts[1]:
        return None
    found: dict = {"unit": parts[1]}
    for part in parts[2:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        if key in {"requested", "available", "missing"}:
            try:
                found[key] = int(value)
            except ValueError:
                return None
    if not {"requested", "available", "missing"} <= set(found):
        return None
    return found


@dataclass
class DemandUpdate:
    """Backend-reported progress for one demand_id or action/target bucket."""

    demand_id: Optional[str] = None
    action: Optional[str] = None
    target: Optional[str] = None
    produced_delta: int = 0
    state: Optional[DemandState] = None
    waiting_for: Optional[str] = None
    failure_reason: Optional[str] = None
    end_reason: Optional[str] = None
    details: Dict[str, object] = field(default_factory=dict)
    # Legacy aliases used by older backend code paths.
    completed_delta: int = 0
    in_progress: Optional[int] = None
    status: Optional[DemandState] = None


@dataclass
class TaskManager:
    """Pure-Python demand runtime used by Environment."""

    demands: Dict[str, Demand] = field(default_factory=dict)
    order_counter: int = 0
    seen_action_ids: Set[str] = field(default_factory=set)
    recent_events: List[dict] = field(default_factory=list)
    event_limit: int = 16
    event_counter: int = 0
    _boundary_event_id: int = 0
    _boundary_events: List[dict] = field(default_factory=list)
    _current_game_time: float = 0.0
    group_counter: int = 0
    race: str = "terran"

    def __post_init__(self) -> None:
        require_supported_own_race(self.race)

    def active_demands(self) -> List[Demand]:
        return sorted(
            (d for d in self.demands.values() if d.is_active),
            key=lambda d: d.order_index,
        )

    def begin_decision_step(self, *, game_time: float) -> None:
        """Mark the start of one submit-and-advance boundary for Feedback events."""
        self._current_game_time = float(game_time)
        self._boundary_event_id = self.event_counter
        self._boundary_events.clear()

    def events_since_boundary(self) -> List[dict]:
        return list(self._boundary_events)

    def historical_events(self, *, limit: int = 8) -> List[dict]:
        older = [
            event for event in self.recent_events
            if int(event.get("event_id", 0)) <= self._boundary_event_id
        ]
        return older[-limit:]

    def reset(self, *, race: Optional[str] = None) -> None:
        selected_race = self.race if race is None else race
        require_supported_own_race(selected_race)
        self.race = selected_race
        self.demands.clear()
        self.order_counter = 0
        self.seen_action_ids.clear()
        self.recent_events.clear()
        self.event_counter = 0
        self._boundary_event_id = 0
        self._boundary_events.clear()
        self._current_game_time = 0.0
        self.group_counter = 0

    def export_state(self) -> dict[str, Any]:
        """Copy the task book. The live demands stay independent of the copy."""
        return {
            "demands": deepcopy(self.demands),
            "order_counter": self.order_counter,
            "seen_action_ids": set(self.seen_action_ids),
            "recent_events": deepcopy(self.recent_events),
            "event_counter": self.event_counter,
            "boundary_event_id": self._boundary_event_id,
            "boundary_events": deepcopy(self._boundary_events),
            "current_game_time": self._current_game_time,
            "group_counter": self.group_counter,
            "race": self.race,
        }

    def import_state(self, state: Mapping[str, Any]) -> None:
        """Replace the live task book. The saved copy stays owned by the savepoint."""
        self.demands = deepcopy(state["demands"])
        self.order_counter = int(state["order_counter"])
        self.seen_action_ids = set(state["seen_action_ids"])
        self.recent_events = deepcopy(state["recent_events"])
        self.event_counter = int(state["event_counter"])
        self._boundary_event_id = int(state["boundary_event_id"])
        self._boundary_events = deepcopy(state.get("boundary_events", [
            event for event in self.recent_events
            if int(event.get("event_id", 0)) > self._boundary_event_id
        ]))
        self._current_game_time = float(state["current_game_time"])
        self.group_counter = int(state["group_counter"])
        self.race = state["race"]

    def find_active_research(self, target: str) -> Optional[Demand]:
        for demand in self.demands.values():
            if (
                demand.is_active
                and demand.action == "research"
                and demand.target == target
            ):
                return demand
        return None

    def submit_decision(
        self,
        decision: DecisionBatch,
        *,
        game_time: float,
        baseline_owned: Dict[tuple[str, str], int] | None = None,
        known_upgrades: Set[str] | None = None,
        researching: Set[str] | None = None,
        townhalls: Sequence[Mapping[str, Any]] = (),
        idle_army: Dict[str, int] | None = None,
        group_army: Dict[str, Dict[str, int]] | None = None,
        bunker_garrison: Dict[str, int] | None = None,
        source_pool: Dict[str, int] | None = None,
        zone_ids: Set[str] | None = None,
    ) -> List[ActionReceipt]:
        """Apply one validated decision batch in array order.

        source_pool is dispatchable home stock before unpaid morph holds. With
        that snapshot, cancelling prior work can release exact source counts.
        Both count dictionaries are updated for a continuing staged preview.
        """
        if not isinstance(decision, DecisionBatch):
            raise TypeError("submit_decision requires a DecisionBatch")
        self._current_game_time = float(game_time)
        receipts: List[ActionReceipt] = []
        baselines = baseline_owned or {}
        upgrades = known_upgrades or set()
        in_research = researching or set()
        available_army = dict(idle_army or {})
        pool = dict(source_pool if source_pool is not None else available_army)
        initial_ids = set(self.demands)

        def reserved_sources():
            demands = self.active_demands()
            if source_pool is None:
                # Without the pre-reservation stock, only sources acquired by
                # this submission can safely be returned to a legacy caller.
                demands = [d for d in demands if d.demand_id not in initial_ids]
            return pending_morph_source_counts(demands, pool, race=self.race)

        batch = decision

        for action in batch.actions:
            if action.action == "retreat" and action.target and zone_ids and action.target not in zone_ids:
                receipts.append(ActionReceipt(action=action.public_action or action.action, group=action.group,
                                              target=action.target, result="rejected", reason="unknown_zone"))
                continue
            releases_sources = action.action == "cancel" and action.target_action == "train"
            before_reserved = reserved_sources() if releases_sources else {}
            before_available = dict(available_army) if action.action == "combat" else {}
            receipt = self._apply_game_action(
                action,
                game_time=game_time,
                baselines=baselines,
                upgrades=upgrades,
                researching=in_research,
                townhalls=townhalls,
                idle_army=available_army,
                group_army=group_army or {},
                bunker_garrison=bunker_garrison,
            )
            receipts.append(receipt)
            if receipt.result == "accepted" and releases_sources:
                after_reserved = reserved_sources()
                for name, count in before_reserved.items():
                    released = max(0, count - after_reserved.get(name, 0))
                    available_army[name] = available_army.get(name, 0) + released
            if receipt.result == "accepted" and action.action == "combat":
                for name, count in before_available.items():
                    taken = max(0, count - available_army.get(name, 0))
                    pool[name] = max(0, pool.get(name, 0) - taken)
        # Preview submits the same turn as two calls. Write the reserved
        # counts back so the next call sees units already taken.
        if idle_army is not None:
            idle_army.clear()
            idle_army.update(available_army)
        if source_pool is not None:
            source_pool.clear()
            source_pool.update(pool)
        return receipts

    def _apply_game_action(
        self,
        action: GameAction,
        *,
        game_time: float,
        baselines: Dict[tuple[str, str], int],
        upgrades: Set[str],
        researching: Set[str],
        townhalls: Sequence[Mapping[str, Any]] = (),
        idle_army: Dict[str, int],
        group_army: Dict[str, Dict[str, int]],
        bunker_garrison: Dict[str, int] | None = None,
    ) -> ActionReceipt:
        if action.action_id and action.action_id in self.seen_action_ids:
            return ActionReceipt(
                action=action.public_action or action.action,
                target=action.target,
                count=action.count,
                result="ignored_duplicate_action_id",
                reason=f"action_id {action.action_id!r} already applied",
                group=action.group,
                action_id=action.action_id,
                style=action.style,
            )

        if action.action == "cancel":
            outcome = self._cancel_waiting(
                target_action=action.target_action or "",
                target=action.target or "",
                count=action.count,
                game_time=game_time,
            )
            if action.action_id:
                self.seen_action_ids.add(action.action_id)
            return ActionReceipt(
                action="cancel",
                target=action.target,
                count=action.count,
                target_action=action.target_action,
                result="accepted",
                reason=f"cleared_waiting={outcome['removed_unstarted']}",
                details=outcome,
                action_id=action.action_id,
            )

        if action.action == "morph_townhall":
            hall = next((row for row in townhalls if row.get("id") == action.target), {})
            reason = None
            if hall.get("type") == action.to:
                reason = "townhall_already_upgraded"
            elif hall.get("morphing_to") == action.to:
                reason = "townhall_morph_in_progress"
            elif any(d.action == action.action and d.target == action.target and d.to == action.to
                     for d in self.active_demands()):
                reason = "townhall_morph_already_requested"
            if reason:
                if action.action_id:
                    self.seen_action_ids.add(action.action_id)
                return ActionReceipt(action=action.action, target=action.target,
                                     result="idempotent_noop", reason=reason, action_id=action.action_id)

        if action.action == "research":
            target = action.target or ""
            if target in upgrades:
                if action.action_id:
                    self.seen_action_ids.add(action.action_id)
                return ActionReceipt(
                    action="research",
                    target=target,
                    result="idempotent_noop",
                    reason="already_researched",
                    action_id=action.action_id,
                )
            if target in researching:
                if action.action_id:
                    self.seen_action_ids.add(action.action_id)
                return ActionReceipt(
                    action="research",
                    target=target,
                    result="idempotent_noop",
                    reason="research_already_queued",
                    action_id=action.action_id,
                )
            existing = self.find_active_research(target)
            if existing is not None:
                if action.action_id:
                    self.seen_action_ids.add(action.action_id)
                return ActionReceipt(
                    action="research",
                    target=target,
                    result="idempotent_noop",
                    reason="research_already_active",
                    action_id=action.action_id,
                )
            # A completed request means it entered the native queue, not that
            # the upgrade finished. If that queue was lost, only the current
            # snapshot and active demands can establish duplicate work.

        if action.action == "scout":
            # New scout route replaces unfinished prior scout demand.
            for demand in list(self.demands.values()):
                if demand.action == "scout" and demand.is_active:
                    demand.mark_cancelled(game_time)
                    self._push_event(
                        {
                            "type": "demand_cancelled",
                            "action": "scout",
                            "target": demand.target,
                            "reason": "replaced",
                        }
                    )

        if action.action == "merge_groups":
            return self._merge_groups(
                action, game_time=game_time, group_army=group_army,
            )

        if action.action == "combat" and action.destination is not None:
            source_name = action.source or ""
            destination_name = action.destination
            requested = {str(name): int(count) for name, count in sorted((action.units or {}).items())}
            if source_name == destination_name:
                return ActionReceipt(
                    action=action.public_action or "combat", result="rejected",
                    reason="source_equals_destination", destination=destination_name,
                    details={"requested": requested},
                )
            if destination_name != "group_0":
                destination = self._active_group(destination_name)
                if destination is None:
                    return ActionReceipt(
                        action=action.public_action or "combat", result="rejected",
                        reason="group_not_found", destination=destination_name,
                        details={"missing": [destination_name]},
                    )
                if destination.withdrawing or destination.recall_status == "pending" or destination.merge_pending_into:
                    return ActionReceipt(
                        action=action.public_action or "combat", result="rejected",
                        reason="group_not_reinforceable", destination=destination_name,
                    )
            else:
                destination = None

            if destination is not None and destination.style in {"attack", "clear"}:
                rejection = self._queen_attack_rejection(
                    action, requested, destination=destination_name,
                )
                if rejection is not None:
                    return rejection

            if source_name == "group_0":
                available = {name: int(idle_army.get(name, 0)) for name in requested}
                source = None
            else:
                source = self._active_group(source_name)
                if source is None:
                    return ActionReceipt(
                        action=action.public_action or "combat", result="rejected",
                        reason="group_not_found", destination=destination_name,
                        details={"missing": [source_name]},
                    )
                if source.withdrawing or source.recall_status == "pending" or source.merge_pending_into:
                    return ActionReceipt(
                        action=action.public_action or "combat", result="rejected",
                        reason="group_not_transferable", destination=destination_name,
                    )
                observed = group_army.get(source_name, source.units or {})
                available = {
                    name: min(int(observed.get(name, 0)), int((source.units or {}).get(name, 0)))
                    for name in requested
                }
            missing = {
                name: need - available.get(name, 0)
                for name, need in requested.items() if need > available.get(name, 0)
            }
            if missing:
                return ActionReceipt(
                    action=action.public_action or "combat", result="rejected",
                    reason="insufficient_units", destination=destination_name,
                    details={"requested": requested, "available": available, "missing": missing},
                )
            if source is None:
                for name, count in requested.items():
                    idle_army[name] = max(0, int(idle_army.get(name, 0)) - count)
                assert destination is not None  # group_0 -> group_0 was rejected above
                combined = dict(destination.units or {})
                for name, count in requested.items():
                    combined[name] = int(combined.get(name, 0)) + count
                destination.units = combined
                destination.membership_revision += 1
                destination.reinforcement_history = (*destination.reinforcement_history, requested)
                destination.updated_at = game_time
                self._push_event({
                    "type": "group_reinforced", "source": "group_0",
                    "group": destination.group, "units": requested,
                })
                if action.action_id:
                    self.seen_action_ids.add(action.action_id)
                return ActionReceipt(
                    action=action.public_action or "combat", result="accepted",
                    group=destination.group, destination=destination.group,
                    action_id=action.action_id,
                    details={"source": "group_0", "reinforcement": requested},
                )

            if destination is not None:
                # Remove the requested ownership from the source immediately
                # in the task model; Sharpy moves exact tags next frame.
                source_counts = dict(source.units or {})
                for name, count in requested.items():
                    left = max(0, int(source_counts.get(name, 0)) - count)
                    if left:
                        source_counts[name] = left
                    else:
                        source_counts.pop(name, None)
                source.units = source_counts
                source.membership_revision += 1
                source.updated_at = game_time
                combined = dict(destination.units or {})
                for name, count in requested.items():
                    combined[name] = int(combined.get(name, 0)) + count
                destination.units = combined
                destination.membership_revision += 1
                destination.reinforcement_history = (*destination.reinforcement_history, requested)
                destination.transfer_requests = (*destination.transfer_requests, {
                    "transfer_id": uuid4().hex,
                    "source_demand_id": source.demand_id,
                    "source_group": source_name,
                    "units": requested,
                })
                destination.updated_at = game_time
                self._push_event({
                    "type": "group_transfer_requested", "source": source_name,
                    "destination": destination_name, "units": requested,
                })
                if action.action_id:
                    self.seen_action_ids.add(action.action_id)
                return ActionReceipt(
                    action=action.public_action or "combat", result="accepted",
                    group=destination.group, destination=destination.group,
                    action_id=action.action_id,
                    details={"source": source_name, "reinforcement": requested,
                             "execution": "transfer_pending"},
                )

            # A partial return home is represented as a temporary withdrawing
            # mission. Arrival, rather than submission, restores group_0 ownership.
            action = GameAction(
                action="combat", target=source.target, style="defend", units=requested,
                source=source_name, destination="group_0",
                public_action=action.public_action,
                action_id=action.action_id,
            )

        if action.action == "combat" and action.group and action.units:
            existing = self._active_group(action.group)
            if existing is None:
                return ActionReceipt(action=action.public_action or "combat", result="rejected", group=action.group,
                                     reason="group_not_found", action_id=action.action_id)
            if existing.withdrawing or existing.recall_status == "pending" or existing.merge_pending_into:
                return ActionReceipt(action=action.public_action or "combat", result="rejected", group=action.group,
                                     reason="group_not_reinforceable", action_id=action.action_id)
            requested = {str(name): int(count) for name, count in sorted(action.units.items())}
            if existing.style in {"attack", "clear"}:
                rejection = self._queen_attack_rejection(
                    action, requested, group=action.group,
                )
                if rejection is not None:
                    return rejection
            available = {name: int(idle_army.get(name, 0)) for name in requested}
            missing = {
                name: need - available.get(name, 0)
                for name, need in requested.items() if need > available.get(name, 0)
            }
            if missing:
                return ActionReceipt(
                    action=action.public_action or "combat", result="rejected", group=action.group,
                    reason="insufficient_units", action_id=action.action_id,
                    details={"requested": requested, "available": available, "missing": missing},
                )
            for name, count in requested.items():
                idle_army[name] = max(0, int(idle_army.get(name, 0)) - count)
            combined = dict(existing.units or {})
            for name, count in requested.items():
                combined[name] = int(combined.get(name, 0)) + count
            existing.units = combined
            existing.membership_revision += 1
            existing.reinforcement_history = (
                *existing.reinforcement_history, dict(requested),
            )
            existing.updated_at = game_time
            if action.action_id:
                self.seen_action_ids.add(action.action_id)
            self._push_event({
                "type": "group_reinforced", "group": existing.group,
                "units": requested, "requested_total": combined,
            })
            return ActionReceipt(
                action=action.public_action or "combat", result="accepted", group=existing.group,
                action_id=action.action_id, details={"reinforcement": requested},
            )

        if action.action in {"combat", "retreat"} and action.group:
            existing = self._active_group(action.group)
            if existing is None:
                return ActionReceipt(action=action.public_action or action.action, result="rejected", group=action.group,
                                     reason="group_not_found")
            if existing.merge_pending_into:
                return ActionReceipt(
                    action=action.public_action or action.action, result="rejected", group=action.group,
                    reason=f"group_merge_pending:{existing.merge_pending_into}",
                    action_id=action.action_id,
                )
            method = getattr(action, "method", None) or "move"
            existing_members = (
                group_army.get(existing.group, {})
                if existing.group in group_army
                else dict(existing.units or {})
            )
            if action.action == "combat" and action.style in {"attack", "clear"}:
                rejection = self._queen_attack_rejection(
                    action, existing_members, group=action.group,
                )
                if rejection is not None:
                    return rejection
            if action.action == "retreat" and method == "recall":
                unchanged = (
                    existing.retreat_method == "recall"
                    and existing.recall_status == "pending"
                    and not existing.withdrawing
                )
                if not unchanged:
                    existing.withdrawing = False
                    existing.retreat_method = "recall"
                    existing.recall_status = "pending"
                    existing.recall_failure = None
                    existing.command_revision += 1
                    existing.updated_at = game_time
                    self._push_event({"type": "group_order_updated",
                                      "group": existing.group,
                                      "action": action.action, "method": "recall",
                                      "status": "pending"})
                if action.action_id:
                    self.seen_action_ids.add(action.action_id)
                return ActionReceipt(action=action.public_action or action.action, target=action.target, style=action.style,
                                     group=existing.group,
                                     result="idempotent_noop" if unchanged else "accepted")
            withdrawing = action.action == "retreat"
            destination = "zone" if action.target else "move"
            if withdrawing:
                unchanged = (existing.withdrawing and existing.retreat_method == destination
                             and (not action.target or action.target == existing.target))
            else:
                unchanged = (not existing.withdrawing and existing.recall_status != "pending"
                             and existing.style == action.style and existing.target == (action.target or ""))
            if not unchanged:
                existing.withdrawing = withdrawing
                if withdrawing:
                    existing.retreat_method = destination
                    if action.target:
                        existing.style, existing.target = "defend", action.target
                    existing.recall_status = None
                    existing.recall_failure = None
                else:
                    existing.style, existing.target = action.style, action.target or ""
                    existing.retreat_method = "move"
                    existing.recall_status = None
                    existing.recall_failure = None
                existing.command_revision += 1
                existing.updated_at = game_time
                existing.order_started_at = game_time
                self._push_event({"type": "group_order_updated",
                                  "group": existing.group,
                                  "action": action.action, "style": existing.style,
                                  "target": action.target if withdrawing else existing.target})
            if action.action_id:
                self.seen_action_ids.add(action.action_id)
            return ActionReceipt(action=action.public_action or action.action, target=action.target, style=action.style,
                                 group=existing.group,
                                 result="idempotent_noop" if unchanged else "accepted")

        if action.action == "combat":
            requested = {
                str(name): int(count) for name, count in sorted((action.units or {}).items())
            }
            if action.style in {"attack", "clear"}:
                rejection = self._queen_attack_rejection(action, requested)
                if rejection is not None:
                    return rejection
            # Explicit splits allocate fresh members from the named source.
            # Retry IDs are handled above. Preserve legacy implicit combat.
            implicit_order = action.source is None and action.public_action != "dispatch_group"
            for demand in self.demands.values() if implicit_order else ():
                if (
                    demand.is_active
                    and demand.action == "combat"
                    and demand.style == action.style
                    and demand.target == (action.target or "")
                    and dict(sorted((demand.units or {}).items())) == requested
                ):
                    if action.action_id:
                        self.seen_action_ids.add(action.action_id)
                    return ActionReceipt(
                        action="combat",
                        target=action.target,
                        style=action.style,
                        result="idempotent_noop",
                        reason="identical_combat_active",
                        action_id=action.action_id,
                        details={"requested": requested},
                        group=demand.group,
                    )
            transfer_source = None
            if action.source and action.source != "group_0":
                transfer_source = self._active_group(action.source)
                if transfer_source is None:
                    return ActionReceipt(
                        action=action.public_action or "combat", target=action.target,
                        style=action.style, result="rejected", reason="group_not_found",
                        details={"missing": [action.source], "requested": requested},
                    )
                observed = group_army.get(action.source, transfer_source.units or {})
                available = {
                    name: min(int(observed.get(name, 0)), int((transfer_source.units or {}).get(name, 0)))
                    for name in requested
                }
            else:
                available = {name: int(idle_army.get(name, 0)) for name in requested}
            missing = {
                name: max(0, need - available.get(name, 0))
                for name, need in requested.items()
                if need > available.get(name, 0)
            }
            if missing:
                details = {
                    "requested": requested,
                    "available": available,
                    "missing": missing,
                }
                garrison = {
                    name: int(count)
                    for name, count in dict(bunker_garrison or {}).items()
                    if int(count) > 0 and name in missing
                }
                if garrison:
                    details["bunker_garrison"] = garrison
                return ActionReceipt(
                    action=action.public_action or "combat",
                    target=action.target,
                    style=action.style,
                    result="rejected",
                    reason="insufficient_units",
                    action_id=action.action_id,
                    details=details,
                )
            # Reserve idle counts for later actions in the same batch.
            if transfer_source is None:
                for name, need in requested.items():
                    idle_army[name] = max(0, int(idle_army.get(name, 0)) - need)
            else:
                remaining = dict(transfer_source.units or {})
                for name, need in requested.items():
                    left = max(0, int(remaining.get(name, 0)) - need)
                    if left:
                        remaining[name] = left
                    else:
                        remaining.pop(name, None)
                transfer_source.units = remaining
                transfer_source.membership_revision += 1
                transfer_source.updated_at = game_time

        # build / train append; research creates one demand; one-shot abilities too.
        baseline = int(baselines.get(action.identity(), 0))
        demand = Demand.from_action(
            action,
            order_index=self.order_counter,
            game_time=game_time,
            baseline_owned=baseline,
        )
        self._copy_production_facts(demand)
        if action.action == "scout":
            from sc2bench_env.catalog.registry import get_target
            spec = get_target("scout", race=self.race)
            if spec is not None and spec.prerequisites:
                demand.target = spec.prerequisites[0]
        if action.action == "combat":
            self.group_counter += 1
            demand.group = f"group_{self.group_counter}"
            if action.source and action.source != "group_0":
                source = self._active_group(action.source)
                if source is not None:
                    demand.transfer_requests = ({
                        "transfer_id": uuid4().hex,
                        "source_demand_id": source.demand_id,
                        "source_group": action.source,
                        "units": dict(action.units or {}),
                    },)
            if action.destination == "group_0":
                demand.withdrawing = True
                demand.return_to_group0 = True
            # Binding succeeds immediately; backend keeps the mission active.
            demand.state = DemandState.IN_PROGRESS
            demand.produced = 1
        self.order_counter += 1
        self.demands[demand.demand_id] = demand
        if action.action == "train" and demand.mechanism in {"unit_morph", "merge"}:
            self._reserve_morph_sources(demand, idle_army)
        if action.action_id:
            self.seen_action_ids.add(action.action_id)
        event = {
            "type": "demand_accepted",
            "action": demand.action,
            "target": demand.target,
            "count": demand.count,
            **({"to": demand.to} if demand.to else {}),
            **({"route": route_payload(demand.route)} if demand.route else {}),
            **({"style": demand.style} if demand.style else {}),
            **({"units": dict(demand.units)} if demand.units else {}),
            **({"group": demand.group} if demand.group else {}),
        }
        self._push_event(event)
        receipt_details = {"requested": dict(action.units)} if action.action == "combat" else None
        if action.action == "combat" and action.source and action.source != "group_0":
            receipt_details = {
                **(receipt_details or {}),
                "source": action.source,
                "execution": "transfer_pending",
            }
            if action.destination is not None:
                receipt_details["destination"] = action.destination
        return ActionReceipt(
            action=action.public_action or action.action,
            target=action.target,
            count=action.count,
            result="accepted",
            action_id=action.action_id,
            style=action.style,
            details=receipt_details,
            group=demand.group,
            destination=action.destination,
        )

    def _active_group(self, group: str) -> Optional[Demand]:
        return next((
            demand for demand in self.active_demands()
            if demand.action == "combat" and demand.group == group
        ), None)

    def _queen_attack_rejection(
        self,
        action: GameAction,
        units: Dict[str, int],
        *,
        group: Optional[str] = None,
        destination: Optional[str] = None,
        sources: Optional[tuple[str, ...]] = None,
    ) -> Optional[ActionReceipt]:
        from sc2bench_env.interface.races import DEFENSE_ONLY
        if not any(int(units.get(name, 0)) > 0 for name in DEFENSE_ONLY.get(self.race, ())):
            return None
        return ActionReceipt(
            action=action.public_action or action.action,
            target=action.target,
            style=action.style,
            group=group,
            destination=destination,
            sources=sources,
            result="rejected",
            reason="queen_attack_not_supported",
            action_id=action.action_id,
            details={"requested": dict(units), "queen_allowed_for": "defend"},
        )

    def _merge_groups(
        self,
        action: GameAction,
        *,
        game_time: float,
        group_army: Dict[str, Dict[str, int]] | None = None,
    ) -> ActionReceipt:
        destination_name = action.destination or ""
        source_names = tuple(action.sources or ())
        groups = {name: self._active_group(name) for name in (destination_name, *source_names)}
        missing = [name for name, demand in groups.items() if demand is None]
        if missing:
            return ActionReceipt(
                action="merge_groups", result="rejected", reason="group_not_found",
                action_id=action.action_id, destination=destination_name,
                sources=source_names, details={"missing": missing},
            )
        demands = [groups[name] for name in (destination_name, *source_names)]
        blocked = [
            demand.group for demand in demands if demand is not None and (
                demand.withdrawing or demand.recall_status == "pending"
                or demand.merge_pending_into is not None
            )
        ]
        if blocked:
            return ActionReceipt(
                action="merge_groups", result="rejected", reason="group_not_mergeable",
                action_id=action.action_id, destination=destination_name,
                sources=source_names, details={"blocked": blocked},
            )
        destination = groups[destination_name]
        assert destination is not None
        sources = [groups[name] for name in source_names]
        assert all(source is not None for source in sources)
        if destination.style in {"attack", "clear"}:
            combined: Dict[str, int] = {}
            for demand in demands:
                observed = (
                    (group_army or {}).get(demand.group, {})
                    if demand.group in (group_army or {})
                    else (demand.units or {})
                )
                for name, count in observed.items():
                    combined[name] = combined.get(name, 0) + int(count)
            rejection = self._queen_attack_rejection(
                action, combined, destination=destination_name,
                sources=source_names,
            )
            if rejection is not None:
                return rejection
        pending = list(destination.merge_source_ids)
        for source in sources:
            assert source is not None
            if source.demand_id not in pending:
                pending.append(source.demand_id)
            source.merge_pending_into = destination_name
            source.updated_at = game_time
        destination.merge_source_ids = tuple(pending)
        destination.pending_merge_batches = (
            *destination.pending_merge_batches,
            tuple(source.demand_id for source in sources if source is not None),
        )
        destination.updated_at = game_time
        if action.action_id:
            self.seen_action_ids.add(action.action_id)
        self._push_event({
            "type": "groups_merge_requested", "destination": destination_name,
            "sources": list(source_names),
        })
        return ActionReceipt(
            action="merge_groups", result="accepted", action_id=action.action_id,
            destination=destination_name, sources=source_names,
        )

    def _cancel_waiting(
        self,
        *,
        target_action: str,
        target: str,
        count: int | None,
        game_time: float,
    ) -> dict[str, int | str]:
        """Remove matching not-yet-started work from the persistent queue.

        The newest matching demand is reduced first so earlier queue priorities
        survive a bounded revision. Paid or already started work is never removed.
        Omitting count preserves the original clear-all behavior.
        """
        removed = 0
        remaining_budget = count
        matching = sorted(
            self.demands.values(), key=lambda item: item.order_index, reverse=True
        )
        for demand in matching:
            if demand.action != target_action:
                continue
            if demand.action == "morph_townhall":
                if target not in {demand.target, demand.to}:
                    continue
            elif demand.target != target:
                continue
            if not demand.is_active:
                continue
            cancellable, _inferred = self._cancel_capacity(demand)
            if cancellable <= 0:
                continue
            take = cancellable
            if remaining_budget is not None:
                take = min(take, remaining_budget)
            if take <= 0:
                break

            if demand.action == "train":
                demand.count -= take
                demand.updated_at = game_time
                in_flight = (
                    demand.in_flight
                    if demand.in_flight is not None
                    else int(demand.state == DemandState.IN_PRODUCTION)
                )
                if demand.count == 0 and demand.produced == 0 and in_flight == 0:
                    demand.mark_cancelled(game_time)
                    self._push_event({
                        "type": "demand_cancelled",
                        "action": demand.action,
                        "target": demand.target,
                        "removed_unstarted": take,
                    })
                else:
                    self._push_event({
                        "type": "demand_trimmed",
                        "action": demand.action,
                        "target": demand.target,
                        "removed_unstarted": take,
                        "remaining_requested": demand.count,
                        "produced": demand.produced,
                        "in_flight": in_flight,
                    })
                    if (
                        in_flight == 0
                        and demand.remaining == 0
                        and demand.produced > 0
                    ):
                        demand.mark_completed(game_time)
            else:
                demand.mark_cancelled(game_time)
                self._push_event({
                    "type": "demand_cancelled",
                    "action": demand.action,
                    "target": demand.target,
                    "removed_unstarted": take,
                })

            removed += take
            if remaining_budget is not None:
                remaining_budget -= take
                if remaining_budget <= 0:
                    break

        remaining_unstarted = 0
        protected_started_or_paid = 0
        inferred_paid_boundaries = 0
        for demand in self.demands.values():
            if demand.action != target_action or not demand.is_active:
                continue
            if demand.action == "morph_townhall":
                if target not in {demand.target, demand.to}:
                    continue
            elif demand.target != target:
                continue
            cancellable, inferred = self._cancel_capacity(demand)
            inferred_paid_boundaries += int(inferred)
            remaining_unstarted += cancellable
            protected_started_or_paid += max(0, demand.remaining - cancellable)

        result: dict[str, int | str] = {
            "removed_unstarted": removed,
            "remaining_unstarted": remaining_unstarted,
            "protected_started_or_paid": protected_started_or_paid,
        }
        if count is not None:
            result["requested_count"] = count
            result["unremoved_count"] = max(0, count - removed)
        else:
            result["requested_count"] = "all"
        if inferred_paid_boundaries:
            result["inferred_paid_boundaries"] = inferred_paid_boundaries
        return result

    @classmethod
    def _cancel_capacity(cls, demand: Demand) -> tuple[int, bool]:
        """Return removable work, conservatively preserving an unknown active slot."""
        cancellable = cls._cancellable_count(demand)
        if cancellable is not None:
            return cancellable, False
        if demand.action == "train" and demand.state == DemandState.IN_PRODUCTION:
            return max(0, demand.remaining - 1), True
        return 0, False

    def apply_updates(self, updates: Iterable[DemandUpdate], *, game_time: float) -> None:
        self._current_game_time = float(game_time)
        merged_by_id: Dict[str, DemandUpdate] = {}
        buckets: Dict[tuple[str, str], List[DemandUpdate]] = {}
        for update in updates:
            if update.demand_id:
                existing = merged_by_id.get(update.demand_id)
                if existing is None:
                    merged_by_id[update.demand_id] = DemandUpdate(
                        demand_id=update.demand_id,
                        action=update.action,
                        target=update.target,
                        produced_delta=update.produced_delta or update.completed_delta,
                        state=update.state or update.status,
                        waiting_for=update.waiting_for,
                        failure_reason=update.failure_reason,
                        end_reason=update.end_reason,
                        completed_delta=update.completed_delta,
                        in_progress=update.in_progress,
                        status=update.status,
                        details=dict(update.details),
                    )
                else:
                    delta = update.produced_delta or update.completed_delta
                    existing.produced_delta += max(0, delta)
                    if update.failure_reason:
                        existing.failure_reason = update.failure_reason
                    if update.end_reason:
                        existing.end_reason = update.end_reason
                    if update.state or update.status:
                        existing.state = update.state or update.status
                    if update.waiting_for is not None:
                        existing.waiting_for = update.waiting_for
                    if update.in_progress is not None:
                        existing.in_progress = update.in_progress
                    if update.details:
                        merged_details = dict(existing.details)
                        for key, value in update.details.items():
                            if key == "applied_transfer_ids":
                                merged_details[key] = list(dict.fromkeys([
                                    *(merged_details.get(key) or []), *(value or []),
                                ]))
                            else:
                                merged_details[key] = value
                        existing.details = merged_details
                continue
            if update.action and update.target is not None:
                buckets.setdefault((update.action, update.target), []).append(update)

        for demand in list(self.demands.values()):
            if not demand.is_active:
                continue
            update = merged_by_id.get(demand.demand_id)
            if update is None:
                bucket = buckets.get(demand.identity())
                update = bucket.pop(0) if bucket else None
            if update is None:
                continue
            self._apply_one(demand, update, game_time=game_time)

    def _apply_one(self, demand: Demand, update: DemandUpdate, *, game_time: float) -> None:
        if (demand.withdrawing and demand.retreat_method == "zone"
                and update.details.get("withdraw_arrival") == demand.command_revision):
            demand.withdrawing = False
            demand.retreat_method = "move"
            demand.order_started_at = game_time
            self._push_event({"type": "group_order_updated", "group": demand.group,
                              "action": "combat", "style": "defend", "target": demand.target,
                              "reason": "withdrawal_arrived"})
        recall = update.details.get("recall")
        if (demand.action == "combat" and demand.recall_status == "pending"
                and isinstance(recall, dict) and recall.get("command_revision") == demand.command_revision
                and recall.get("status") in {"confirmed", "failed"}):
            # Settle the one-shot independently of the persistent group order.
            demand.recall_status = recall["status"]
            demand.recall_failure = recall.get("failure")
            demand.withdrawing = demand.recall_status == "confirmed" or bool(recall.get("withdrawing"))
            if demand.withdrawing and demand.recall_failure:
                demand.retreat_method = "move"
            self._push_event({
                "type": "group_recall", "group": demand.group, "status": demand.recall_status,
                "arrived": len(recall.get("recalled") or []),
                **({"reason": demand.recall_failure} if demand.recall_failure else {}),
            })
        applied_transfers = set(update.details.get("applied_transfer_ids") or [])
        if applied_transfers and demand.transfer_requests:
            remaining = []
            for transfer in demand.transfer_requests:
                transfer_id = str(transfer.get("transfer_id") or "")
                if transfer_id not in applied_transfers:
                    remaining.append(transfer)
                    continue
                self._push_event({
                    "type": "group_transfer_completed",
                    "source": transfer.get("source_group"),
                    "destination": demand.group,
                    "units": dict(transfer.get("units") or {}),
                })
            demand.transfer_requests = tuple(remaining)
        failure = update.failure_reason
        state = update.state or update.status
        if failure or state == DemandState.FAILED:
            demand.mark_failed(failure or "backend_failed", game_time)
            event = {
                "type": "demand_failed",
                "action": demand.action,
                "target": demand.target,
                "reason": demand.failure_reason,
                **({"style": demand.style} if demand.style else {}),
            }
            if demand.action == "scout" and "scout_progress" in update.details:
                event["scout_progress"] = update.details["scout_progress"]
            if demand.action == "combat":
                event["group"] = demand.group
                event["requested"] = dict(demand.units or {})
                shortage = _parse_unit_shortage(demand.failure_reason)
                if shortage:
                    event["available"] = {shortage["unit"]: shortage["available"]}
                    event["missing"] = {shortage["unit"]: shortage["missing"]}
            self._push_event(event)
            return

        if update.end_reason and demand.action == "combat":
            demand.end_reason = update.end_reason
            demand.state = DemandState.COMPLETED
            demand.waiting_for = None
            demand.updated_at = game_time
            self._push_event(
                {
                    "type": "combat_ended",
                    "group": demand.group,
                    "style": demand.style,
                    "target": demand.target,
                    "units": dict(demand.units or {}),
                    "end_reason": update.end_reason,
                }
            )
            if str(update.end_reason).startswith("merged_into:"):
                destination_group = str(update.end_reason).split(":", 1)[1]
                destination = self._active_group(destination_group)
                if destination is not None:
                    combined = dict(destination.units or {})
                    for name, count in dict(demand.units or {}).items():
                        combined[name] = int(combined.get(name, 0)) + int(count)
                    destination.units = combined
                    destination.merge_source_ids = tuple(
                        item for item in destination.merge_source_ids
                        if item != demand.demand_id
                    )
                    transferred = update.details.get("transferred_units")
                    if not isinstance(transferred, dict):
                        transferred = dict(demand.units or {})
                    destination.merge_transfer_counts[demand.demand_id] = {
                        str(name): int(count)
                        for name, count in transferred.items()
                        if type(count) is int and count > 0
                    }
                    if demand.group and demand.group not in destination.merged_from:
                        destination.merged_from = (*destination.merged_from, demand.group)
                self._push_event({
                    "type": "group_merged", "source": demand.group,
                    "destination": destination_group,
                    "members": dict(
                        destination.merge_transfer_counts.get(demand.demand_id, {})
                        if destination is not None else {}
                    ),
                })
                if destination is not None:
                    remaining_batches = []
                    for batch in destination.pending_merge_batches:
                        if any(item in destination.merge_source_ids for item in batch):
                            remaining_batches.append(batch)
                            continue
                        sources = [
                            self.demands[item].group for item in batch
                            if item in self.demands and self.demands[item].group
                        ]
                        member_counts = {
                            self.demands[item].group: dict(
                                destination.merge_transfer_counts.get(item, {})
                            )
                            for item in batch
                            if item in self.demands and self.demands[item].group
                        }
                        self._push_event({
                            "type": "groups_merged",
                            "destination": destination_group,
                            "sources": sources,
                            "members": member_counts,
                        })
                        for item in batch:
                            destination.merge_transfer_counts.pop(item, None)
                    destination.pending_merge_batches = tuple(remaining_batches)
            return

        produced_delta = update.produced_delta or update.completed_delta
        if produced_delta:
            raw = max(0, int(produced_delta))
            demand.actual_produced += raw
            demand.produced = min(demand.count, demand.produced + raw)
        if demand.action == "train" and update.in_progress is not None:
            demand.in_flight = max(0, int(update.in_progress))
        if demand.action in {"train", "build", "research", "morph_townhall"}:
            demand.shortfall = update.details.get("shortfall")

        if update.waiting_for is not None:
            demand.waiting_for = update.waiting_for
        elif state in {DemandState.WAITING_TO_START, DemandState.WORKER_EN_ROUTE, DemandState.IN_PRODUCTION,
                       DemandState.IN_PROGRESS, DemandState.COMPLETED}:
            # A fresh waiting-state refresh with no known blocker must not keep
            # yesterday's resource/prerequisite explanation alive indefinitely.
            demand.waiting_for = None

        if demand.action == "build" and demand.produced >= demand.count:
            # Build action ends when the unfinished entity appears.
            demand.mark_completed(game_time)
            self._push_event(
                {
                    "type": "build_started",
                    "target": demand.target,
                }
            )
            return
        elif demand.action == "train" and demand.actual_produced >= train_birth_allowance(
            demand.count, demand.production_batch_size
        ):
            demand.mark_completed(game_time)
            self._push_event(self._train_completed_event(demand))
            return
        elif state in ACTIVE_DEMAND_STATES:
            # A merged update can contain the final birth plus an idle producer
            # refresh. Actual completion above wins over that transient state,
            # so its completion event is not silently lost.
            if (
                state == DemandState.WAITING_TO_START
                and demand.action != "train"
                and demand.state
                in {
                    DemandState.IN_PRODUCTION,
                    DemandState.UNDER_CONSTRUCTION,
                    DemandState.IN_PROGRESS,
                }
            ):
                # Preserve committed work; a worker order can disappear before
                # construction starts and must then become cancellable again.
                pass
            else:
                demand.state = state
        elif demand.action == "research" and (
            state == DemandState.COMPLETED or demand.produced >= 1
        ):
            demand.mark_completed(game_time)
            self._push_event({"type": "research_queued", "target": demand.target})
            return
        elif demand.action in {
            "scan", "call_mule", "supply_drop", "chrono_boost", "inject_larva", "spawn_creep_tumor", "morph_townhall", "scout",
        } and (
            state == DemandState.COMPLETED or demand.produced >= 1
        ):
            demand.mark_completed(game_time)
            event: dict = {"type": demand.action, "target": demand.target}
            if demand.action == "chrono_boost" and update.details.get("boosted_structure"):
                event["target"] = update.details["boosted_structure"]
            if demand.to:
                event["to"] = demand.to
            if demand.route:
                event["route"] = route_payload(demand.route)
            if demand.action == "scout" and "scout_progress" in update.details:
                event["scout_progress"] = update.details["scout_progress"]
            self._push_event(event)
            return
        elif demand.action == "combat" and state == DemandState.COMPLETED:
            demand.end_reason = demand.end_reason or "completed"
            demand.mark_completed(game_time)
            self._push_event(
                {
                    "type": "combat_ended",
                    "style": demand.style,
                    "target": demand.target,
                    "units": dict(demand.units or {}),
                    "end_reason": demand.end_reason,
                }
            )
            return
        elif update.in_progress and update.in_progress > 0:
            if demand.action == "build":
                demand.state = DemandState.UNDER_CONSTRUCTION
            elif demand.action == "train":
                demand.state = DemandState.IN_PRODUCTION
            elif demand.action == "research":
                demand.state = DemandState.IN_PROGRESS
            else:
                demand.state = DemandState.IN_PROGRESS
        elif demand.produced <= 0:
            demand.state = DemandState.WAITING_TO_START

        demand.updated_at = game_time

    def building_summary(self, completed_buildings: Dict[str, int], under_construction: Dict[str, int]) -> Dict[str, dict]:
        """Agent-visible Building section aggregated by type."""
        types = set(completed_buildings) | set(under_construction)
        waiting: Dict[str, int] = {}
        en_route: Dict[str, int] = {}
        waiting_for: Dict[str, Optional[str]] = {}
        for demand in self.active_demands():
            if demand.action != "build":
                continue
            types.add(demand.target)
            if demand.state == DemandState.WAITING_TO_START:
                waiting[demand.target] = waiting.get(demand.target, 0) + demand.remaining
                if demand.waiting_for:
                    waiting_for[demand.target] = demand.waiting_for
            elif demand.state == DemandState.WORKER_EN_ROUTE:
                en_route[demand.target] = en_route.get(demand.target, 0) + demand.remaining

        summary: Dict[str, dict] = {}
        for building_type in sorted(types):
            row = {
                "completed": int(completed_buildings.get(building_type, 0)),
                "under_construction": int(under_construction.get(building_type, 0)),
                "worker_en_route": int(en_route.get(building_type, 0)),
                "waiting_to_start": int(waiting.get(building_type, 0)),
            }
            if waiting_for.get(building_type):
                row["waiting_for"] = waiting_for[building_type]
            if any(value for key, value in row.items() if key != "waiting_for"):
                summary[building_type] = row
        return summary

    def _reserve_morph_sources(self, demand: Demand, idle_army: Dict[str, int]) -> None:
        """A morph accepted earlier in this batch keeps its source units."""
        from sc2bench_env.catalog.registry import get_target
        from sc2bench_env.catalog.sources import allocate_unit_sources

        spec = get_target(demand.target, race=self.race) if demand.target else None
        if spec is None:
            return
        reserved = allocate_unit_sources(spec, demand.remaining, idle_army, race=self.race)
        for name, count in reserved.items():
            idle_army[name] -= count

    def _copy_production_facts(self, demand: Demand) -> None:
        from sc2bench_env.catalog.registry import get_target

        name = demand.to if demand.action == "morph_townhall" else demand.target
        spec = get_target(name, race=self.race) if name else None
        if spec is None:
            return
        demand.mechanism = spec.mechanism
        demand.production_batch_size = max(1, int(spec.production_batch_size))

    @staticmethod
    def _train_completed_event(demand: Demand) -> dict:
        event = {
            "type": "train_completed",
            "target": demand.target,
            "count": demand.count,
        }
        if demand.production_batch_size > 1 or demand.actual_produced > demand.count:
            event.update({
                "requested_count": demand.count,
                "actual_produced": demand.actual_produced,
                "mechanism": demand.mechanism,
                "production_batch_size": demand.production_batch_size,
            })
        return event

    @staticmethod
    def _cancellable_count(demand: Demand) -> Optional[int]:
        """Project the cancel boundary; unknown paid queues are not guessed."""
        if not demand.is_active:
            return 0
        if demand.action == "train" and demand.remaining > 0:
            if demand.in_flight is None and demand.state != DemandState.WAITING_TO_START:
                return None
            queued = demand.in_flight or 0
            if demand.produced > 0 or queued > 0:
                return max(0, demand.remaining - queued)
        if demand.state == DemandState.WAITING_TO_START and demand.is_cancellable:
            return max(1, demand.remaining)
        return 0

    def production_priority_summary(self) -> List[dict]:
        """Relative active macro order without exposing internal demand IDs."""
        rows = []
        for demand in self.active_demands():
            if demand.action not in {"build", "train", "research", "morph_townhall"}:
                continue
            row = {"action": demand.action, "target": demand.target,
                   "state": demand.state.value, "remaining": demand.remaining,
                   "cancellable_count": self._cancellable_count(demand)}
            if demand.to:
                row["to"] = demand.to
            if demand.action == "train":
                queued = (demand.in_flight if demand.in_flight is not None else
                          (0 if demand.state == DemandState.WAITING_TO_START else None))
                if queued is not None:
                    queued = min(demand.remaining, max(0, queued))
                row.update({"order_progress": f"{demand.produced}/{demand.count}",
                            "in_production": queued,
                            "waiting_to_produce": max(0, demand.remaining - queued) if queued is not None else None})
            if demand.waiting_for:
                row["waiting_for"] = demand.waiting_for
                if demand.shortfall and row.get("waiting_to_produce", demand.remaining):
                    row["shortfall"] = demand.shortfall
            if demand.mechanism and demand.mechanism not in {"construct", "queue"}:
                row["mechanism"] = demand.mechanism
            if (
                demand.action == "train"
                and (demand.production_batch_size > 1 or demand.actual_produced > demand.count)
            ):
                row.update({
                    "requested_count": demand.count,
                    "actual_produced": demand.actual_produced,
                    "production_batch_size": demand.production_batch_size,
                })
            rows.append(row)
        return rows

    def training_summary(self, in_production: Dict[str, int]) -> Dict[str, dict]:
        # Living stock belongs to own_forces. Training reports only production
        # activity so the same inventory is not repeated in two sections.
        types = set(in_production)
        progress: Dict[str, List[str]] = {}
        waiting: Dict[str, int] = {}
        waiting_for: Dict[str, str] = {}
        for demand in self.active_demands():
            if demand.action != "train":
                continue
            types.add(demand.target)
            progress.setdefault(demand.target, []).append(
                f"{demand.produced}/{demand.count}"
            )
            queued = (demand.in_flight if demand.in_flight is not None
                      else int(demand.state == DemandState.IN_PRODUCTION))
            waiting[demand.target] = waiting.get(demand.target, 0) + max(0, demand.remaining - queued)
            if demand.waiting_for:
                waiting_for[demand.target] = demand.waiting_for

        summary: Dict[str, dict] = {}
        for unit_type in sorted(types):
            row = {
                "in_production": int(in_production.get(unit_type, 0)),
                "waiting_to_produce": int(waiting.get(unit_type, 0)),
            }
            orders = progress.get(unit_type) or []
            if orders:
                # Show the oldest active order progress for readability.
                row["order_progress"] = orders[0]
            if unit_type in waiting_for:
                row["waiting_for"] = waiting_for[unit_type]
            if any(isinstance(value, int) and value for value in row.values()) or "order_progress" in row:
                summary[unit_type] = row
        return summary

    def research_summary(self, completed_upgrades: Sequence[str], in_progress: Sequence[str]) -> Dict[str, str]:
        summary: Dict[str, str] = {}
        for name in completed_upgrades:
            summary[name] = "completed"
        for name in in_progress:
            summary[name] = "in_progress"
        for demand in self.demands.values():
            if demand.action == 'research' and demand.state == DemandState.COMPLETED:
                # Queue-entry success remains historical; it does not imply a
                # still-running upgrade after its facility or queue was lost.
                summary.setdefault(demand.target, 'interrupted')
        for demand in self.active_demands():
            if demand.action != "research":
                continue
            if summary.get(demand.target) not in {'completed', 'in_progress'}:
                summary[demand.target] = "waiting_to_start"
            if demand.waiting_for:
                summary[demand.target] = f"waiting_for:{demand.waiting_for}"
        return summary

    def record_execution_events(self, events: Iterable[dict]) -> None:
        """Publish backend diagnostics without changing demand completion state."""
        for event in events:
            self._push_event(event)

    def _push_event(self, event: dict) -> None:
        self.event_counter += 1
        payload = dict(event)
        payload.setdefault("event_id", self.event_counter)
        payload.setdefault("game_time_seconds", float(self._current_game_time))
        self.recent_events.append(payload)
        # Feedback must include all changes since the decision boundary even
        # when the rolling observation history has already evicted them.
        self._boundary_events.append(payload)
        if len(self.recent_events) > self.event_limit:
            self.recent_events = self.recent_events[-self.event_limit :]
