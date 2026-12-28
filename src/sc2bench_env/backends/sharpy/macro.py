"""Keep Sharpy Acts running for active platform tasks."""
from __future__ import annotations


import logging
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional

from sharpy.plans.acts.act_base import ActBase
from sharpy.plans.acts.build_location_recovery import BuildLocationRecovery
from sharpy.plans.acts.grid_building import GridBuilding

from sc2bench_env.catalog.registry import get_target
from sc2bench_env.interface.races import require_supported_own_race
from sc2bench_env.backends.sharpy.races import get_adapter
from sc2bench_env.backends.sharpy.resource_feedback import RESOURCE_WAITS, resource_shortfall

logger = logging.getLogger("sc2bench_env.backends.sharpy.macro")
_REJECTED_BUILDS = {"build_location_rejected", "build_order_rejected", "builder_path_blocked"}
_RECHECKABLE_WAITS = RESOURCE_WAITS | {
    "producer_busy", "producer_unavailable", "producer_techlab_unavailable",
    "no_larva", "addon_host_busy", "addon_host_unavailable",
}

def _estimate_cost(task: Dict[str, Any], *, race: str = "terran") -> Dict[str, float]:
    action = str(task.get("action") or "")
    target = str(task.get("target") or "")
    to = str(task.get("to") or "")
    key = to if action == "morph_townhall" else (
        action if action in {"scan", "call_mule", "supply_drop", "chrono_boost", "inject_larva", "spawn_creep_tumor", "scout"} else target
    )
    if action == "combat":
        key = str(task.get("style") or "")
    spec = get_target(key, race=race)
    if spec is None:
        return {"minerals": 0.0, "vespene": 0.0, "supply": 0.0, "energy": 0.0}
    cost = spec.cost_dict()
    return {
        "minerals": float(cost["minerals"]),
        "vespene": float(cost["vespene"]),
        "supply": float(spec.supply if action == "train" else 0),
        "energy": float(spec.energy),
    }


def _catalog_key(task: Dict[str, Any]) -> str:
    action = str(task.get("action") or "")
    if action == "morph_townhall":
        return str(task.get("to") or "")
    if action in {"scan", "call_mule", "supply_drop", "chrono_boost", "inject_larva", "spawn_creep_tumor", "scout"}:
        return action
    if action == "combat":
        return str(task.get("style") or "")
    return str(task.get("target") or "")


def production_feedback(ai, adapter, tasks):
    """Publish current evidence without running acts or their placement selectors."""
    from sc2bench_env.backends.sharpy.races.base import research_host_blocker

    reasons, costs = {}, {}
    for task in tasks:
        reason = task.get("_waiting_for")
        hold = task.get("_budget_hold")
        action = task["action"]
        # A successful train may clear the last hold while more units are
        # outstanding. The bridge reconciles paid units before using this cost.
        training = action == "train" and not task.get("_disabled")
        if not reason and not hold and not training:
            continue
        key = str(task["task_id"])
        if action in {"train", "build", "research", "morph_townhall"}:
            recheck = reason in _RECHECKABLE_WAITS or (reason or "").startswith("builder_unavailable:")
            if reason == "unpowered" and action in {"train", "research"}:
                recheck = True
            if training and not reason:
                recheck = True
            if (reason or "").startswith("prerequisite:") or (training and recheck):
                spec = get_target(_catalog_key(task), race=adapter.race_name)
                requirements = list(spec.prerequisites if spec else ())
                if (reason or "").startswith("prerequisite:"):
                    requirements.insert(0, reason.split(":", 1)[1])
                for req in dict.fromkeys(requirements):
                    if not any(adapter.count_ready(ai, name) for name in adapter.prerequisite_count_keys(req)):
                        reason = f"prerequisite:{req}"
                        recheck = False
                        break
                else:
                    recheck = True
            # Only probe constraints available from native units. The live
            # act may still contain a previous reason or mutate its locks.
            if recheck:
                blocker = research_host_blocker(ai, task, race=adapter.race_name)
                if not blocker:
                    blocker = adapter.execution_blocker(ai, {"action": action, "target": task["target"]})
                reason = blocker
            # Even blocked work has a price. Only runnable work reserves
            # budget when the bridge reconciles this frame's unpaid orders.
            if hold is None:
                cost = _estimate_cost(task, race=adapter.race_name)
                hold = (cost["minerals"], cost["vespene"], cost["supply"])
            costs[key] = hold
        if reason:
            reasons[key] = reason
    return reasons, costs


class ActOngoingMacroTasks(ActBase):
    """Each frame: instantiate/execute Sharpy acts for active macro targets."""

    def __init__(self, active_tasks_ref: List[Dict[str, Any]], *, race: str = "terran"):
        require_supported_own_race(race)
        super().__init__()
        self.race = race
        self.adapter = get_adapter(race)
        self.active_tasks = active_tasks_ref

    def _count_ready(self, platform_name: str) -> int:
        return self.adapter.count_ready(self.ai, platform_name)

    def _prereq_blocked(self, task: Dict[str, Any]) -> bool:
        task.pop("_waiting_for", None)
        action = str(task.get("action") or "")
        if action == "spawn_creep_tumor" and getattr(task.get("_act"), "energy_cost", None) == 0:
            return False
        if action == "scout":
            # Preserve the existing scout reporting boundary while taking the
            # required worker from the selected race catalog, not a fixed SCV.
            spec = get_target("scout", race=self.race)
            return any(self._count_ready(req) <= 0 for req in spec.prerequisites)
        if action == "combat":
            return False

        key = _catalog_key(task)
        spec = get_target(key, race=self.race)
        if spec is None:
            return False
        for req in spec.prerequisites:
            names = self.adapter.prerequisite_count_keys(req)
            if sum(self._count_ready(name) for name in names) <= 0:
                task["_waiting_for"] = f"prerequisite:{req}"
                return True
        return False

    def _execution_blocker(self, task: Dict[str, Any]) -> Optional[str]:
        """Observed host/slot constraints, not a guessed resource explanation.

        No placement or ability availability is inferred from an idle unit.
        Resource priority applies only to runnable unpaid work.
        """
        act = task.get("_act")
        reason = getattr(act, "waiting_reason", None)
        if reason == "no_build_location" or reason in _REJECTED_BUILDS:
            return reason
        if isinstance(act, BuildLocationRecovery) and act.build_retry_pending():
            return "build_order_rejected"
        from sc2bench_env.backends.sharpy.races.base import research_host_blocker
        blocker = research_host_blocker(self.ai, task, race=self.race)
        if blocker:
            return blocker
        blocker = self.adapter.execution_blocker(self.ai, task)
        if blocker:
            return blocker
        probe = getattr(task.get("_act"), "execution_blocker", None)
        return probe() if callable(probe) else None

    def _resource_committed(self, task: Dict[str, Any]) -> bool:
        if getattr(task.get("_act"), "_pending_cast", None) is not None:
            return True
        if task.get("action") == "morph_townhall":
            observed_start = getattr(task.get("_act"), "has_observed_start", None)
            if callable(observed_start) and observed_start():
                return True
        committed = self.adapter.resource_committed(self.ai, task)
        if not committed or task.get("_resource_committed"):
            return committed
        if task.get("action") not in {"build", "train"}:
            return committed

        # Race adapters can observe only aggregate in-game pending counts. A
        # pending Marine (for example) must not make every later Marine demand
        # look paid. Attribute an otherwise-unowned aggregate commitment to the
        # earliest active demand of that action/target. A task that actually
        # spends resources receives its own _resource_committed marker below.
        identity = (str(task.get("action") or ""), str(task.get("target") or ""))
        ordered = sorted(
            self.active_tasks,
            key=lambda item: (
                int(item.get("order_index", 10**9)),
                str(item.get("task_id") or ""),
            ),
        )
        for candidate in ordered:
            if candidate is task:
                return True
            if (
                str(candidate.get("action") or ""),
                str(candidate.get("target") or ""),
            ) == identity:
                return False
        return committed

    def _ready_progress(self, task: Dict[str, Any]) -> int:
        target = self.adapter.ready_progress_target(task)
        return self._count_ready(target) if target is not None else 0

    def _mark_paid_if_spent(self, task: Dict[str, Any], before_m: float, before_v: float) -> None:
        if (task.get('action') == 'build'
                and getattr(task.get('_act'), 'waiting_reason', None) in _REJECTED_BUILDS):
            # python-sc2 deducts a submitted order from the local planning bank
            # before native acceptance. A rejected build has not paid for work.
            task.pop('_paid', None)
            task.pop('_resource_committed', None)
            return
        after_m = float(getattr(self.ai, "minerals", 0) or 0)
        after_v = float(getattr(self.ai, "vespene", 0) or 0)
        if after_m < before_m or after_v < before_v:
            task["_paid"] = True
            task["_resource_committed"] = True
            if task["action"] in {"train", "build"}:
                # Completions in this snapshot predate the order we just paid for.
                task["_ready_seen"] = self._ready_progress(task)
        elif (getattr(task.get("_act"), "_pending_cast", None) is None
              and self._resource_committed(task)):
            task["_resource_committed"] = True

    def _should_hold_budget(self, task: Dict[str, Any], to_count: int) -> bool:
        """Hold planning budget until this demand has actually spent for its next unit.

        Sharpy Expand/GridBuilding can return done as soon as a build is ordered,
        which may be before minerals leave the bank. Soft-reserve must continue
        until payment is observed. After a unit finishes, clear paid so the next
        absolute unit in the same act still reserves.
        """
        if getattr(task.get("_act"), "waiting_reason", None) in {
            "no_build_location", *_REJECTED_BUILDS, "no_available_expansion", "expansion_unsafe", "no_powered_build_location",
        }:
            return False
        if getattr(task.get("_act"), "_pending_cast", None) is not None:
            return False
        action = str(task.get("action") or "")
        if action in {"build", "train"}:
            progress = self._ready_progress(task)
            if progress >= to_count:
                return False
            prev = int(task.get("_ready_seen", progress))
            if progress > prev:
                task["_ready_seen"] = progress
                # A parallel lane finished, but the rest may already be training.
                if action == "train" and task.get("_act_done") and task.get("_paid"):
                    return False
                task.pop("_paid", None)
                task.pop("_resource_committed", None)
            else:
                task.setdefault("_ready_seen", progress)
            return not bool(task.get("_paid"))
        if action == "morph_townhall":
            return not self._resource_committed(task)
        if action == "research":
            return not bool(task.get("_paid"))
        return not bool(task.get("_act_done"))

    def _refresh_production_targets(self, ordered) -> set:
        """Convert remaining outputs to stock targets using this native frame.

        A target frozen until the next Agent decision replaces casualties in
        addition to the requested outputs. Birth credit and current inventory
        already update every frame; consume both before issuing another order.
        """
        bridge = getattr(self.ai, "bridge", None)
        if bridge is None:
            return set()
        with getattr(bridge, "lock", nullcontext()):
            snapshot = getattr(bridge, "snapshot", None)
            meta = dict(getattr(bridge, "task_meta", {}))
            completed = dict(getattr(bridge, "peak_ready", {}))
        if snapshot is None:
            return set()
        prefixes, fulfilled = {}, set()
        for task in ordered:
            task_id = task.get("task_id")
            item = meta.get(task_id)
            if not item or item[0] not in {"train", "build"}:
                continue
            action, target, count = item[:3]
            remaining = max(0, int(count) - int(completed.get(task_id, 0)))
            if not remaining:
                fulfilled.add(task_id)
                continue
            key = (action, target)
            prefixes[key] = prefixes.get(key, 0) + remaining
            task["to_count"] = self.adapter.production_owned_count(snapshot, action, target) + prefixes[key]
        return fulfilled

    async def execute(self) -> bool:
        # Preserve JSON array spend priority (PLATFORM_PLAN §5.3).
        ordered = sorted(
            self.active_tasks,
            key=lambda task: (
                int(task.get("order_index", 10**9)),
                str(task.get("task_id") or ""),
            ),
        )

        fulfilled = self._refresh_production_targets(ordered)

        # TaskManager has already subtracted pending transfers from sources.
        # Before initial binding, retain the original stock physically owned by
        # each source, including chains created before a single advance.
        outgoing_pending: Dict[str, Dict[str, int]] = {}
        for destination in self.active_tasks:
            applied = destination.get("_applied_transfer_ids") or set()
            for transfer in destination.get("transfer_requests") or []:
                if str(transfer.get("transfer_id")) in applied:
                    continue
                source_id = str(transfer.get("source_demand_id") or "")
                counts = outgoing_pending.setdefault(source_id, {})
                for name, count in dict(transfer.get("units") or {}).items():
                    counts[str(name)] = counts.get(str(name), 0) + int(count)

        budget_m = float(getattr(self.ai, "minerals", 0) or 0)
        budget_v = float(getattr(self.ai, "vespene", 0) or 0)
        budget_supply = max(
            0.0,
            float(getattr(self.ai, "supply_cap", 0) or 0)
            - float(getattr(self.ai, "supply_used", 0) or 0),
        )
        budget_e = self.adapter.ability_energy_budget(self.ai)
        morph_tags = getattr(self.ai, "bench_morph_tags", None)
        if isinstance(morph_tags, set):
            morph_tags.clear()
        else:
            self.ai.bench_morph_tags = set()
        warp_tags = getattr(self.ai, "bench_warp_reserve_tags", None)
        if isinstance(warp_tags, set):
            warp_tags.clear()
        else:
            self.ai.bench_warp_reserve_tags = set()

        for task in ordered:
            task.pop("_budget_hold", None)
            if task.get("_disabled", False):
                continue
            task.pop("_waiting_for", None)
            if task.get("task_id") in fulfilled:
                task["_act_done"] = True
                task.pop("_execution_error", None)
                continue

            try:
                to_count = int(task.get("to_count", 1))
            except (TypeError, ValueError):
                task["_disabled"] = True
                task["_error"] = "invalid_to_count"
                continue

            act: Optional[ActBase] = task.get("_act")
            if act is None:
                factory: Optional[Callable[[], ActBase]] = task.get("_factory")
                if factory is None:
                    task["_disabled"] = True
                    task["_error"] = "no_action_factory"
                    continue
                try:
                    act = factory()
                except Exception as exc:
                    logger.warning(
                        "Failed to instantiate act for %s %s: %s",
                        task.get("action"),
                        task.get("target"),
                        exc,
                    )
                    task["_disabled"] = True
                    task["_error"] = f"instantiate_failed: {exc}"
                    continue
                task["_act"] = act
                task["_started"] = False

            # Keep absolute target in sync when TaskManager refreshes remaining work.
            if hasattr(act, "to_count"):
                act.to_count = to_count
            if hasattr(act, "target_count"):
                act.target_count = to_count

            if not task.get("_started", False):
                try:
                    await self.start_component(act, self.knowledge)
                except Exception as exc:
                    logger.warning("Failed to start act: %s", exc)
                    task["_disabled"] = True
                    task["_error"] = f"start_failed: {exc}"
                    continue
                task["_started"] = True

            if hasattr(act, "reserve_pending_sources"):
                act.reserve_pending_sources()

            if hasattr(act, "prepare_cast") and getattr(act, "_pending_cast", None) is None:
                await act.prepare_cast()

            cost = _estimate_cost(task, race=self.race)
            if task.get("action") == "spawn_creep_tumor":
                cost["energy"] = act.energy_cost
            if task.get("action") == "combat":
                if hasattr(act, "sync_membership"):
                    pending_external: Dict[str, int] = {}
                    applied_transfers = task.setdefault("_applied_transfer_ids", set())
                    for transfer in task.get("transfer_requests") or []:
                        if str(transfer.get("transfer_id")) in applied_transfers:
                            continue
                        for name, count in dict(transfer.get("units") or {}).items():
                            pending_external[str(name)] = (
                                int(pending_external.get(str(name), 0)) + int(count)
                            )
                    act.sync_membership(
                        dict(task.get("units") or {}),
                        int(task.get("membership_revision", 0)),
                        pending_external,
                        outgoing_pending.get(str(task.get("task_id")), {}),
                    )
                act.update_order(str(task["style"]), str(task["target"]),
                                 bool(task.get("withdrawing")), int(task.get("command_revision", 0)),
                                 str(task.get("retreat_method") or "move"), task.get("recall_status"))
            if task.get("action") in {"scan", "call_mule", "supply_drop", "chrono_boost", "inject_larva", "spawn_creep_tumor"}:
                if getattr(act, "_done", False):
                    # Keep the acknowledged one-shot visible until TaskManager
                    # collects it, even if its cast left the Orbital below 50.
                    task["_act_done"] = True
                    task.pop("_waiting_for", None)
                    continue
                # Completed casts do not soft-reserve; instead remove their
                # casters from this frame's usable bank. Retain any earlier
                # soft reservation by taking the minimum, not resetting it.
                budget_e = min(budget_e, self.adapter.ability_energy_budget(self.ai, available_only=True))
            if hasattr(act, "waiting_reason"):
                act.waiting_reason = None
            committed = self._resource_committed(task)

            # A worker travelling to a site can look paid before construction
            # starts. A prerequisite may have been destroyed on the way.
            if committed and isinstance(act, GridBuilding) and self._prereq_blocked(task):
                if act.get_count(act.unit_type, include_pending=False, include_not_ready=True) < to_count:
                    act.release_build_order()
                    task.pop("_paid", None)
                    task.pop("_resource_committed", None)
                    task["_act_done"] = False
                    continue
                task.pop("_waiting_for", None)

            def _soft_reserve(*, include_supply: bool = True) -> None:
                nonlocal budget_m, budget_v, budget_supply, budget_e
                # Carry actual scheduler holds into the next observation. An
                # unpaid order can hold budget even without a waiting reason.
                task["_budget_hold"] = (cost["minerals"], cost["vespene"], cost["supply"])
                budget_m = max(0.0, budget_m - cost["minerals"])
                budget_v = max(0.0, budget_v - cost["vespene"])
                if include_supply:
                    budget_supply = max(0.0, budget_supply - cost["supply"])
                budget_e = max(0.0, budget_e - cost["energy"])

            async def _execute_act() -> None:
                nonlocal budget_m, budget_v, budget_supply
                before_m = float(getattr(self.ai, "minerals", 0) or 0)
                before_v = float(getattr(self.ai, "vespene", 0) or 0)
                task["_act_done"] = bool(await act.execute())
                failure = getattr(act, "failure_reason", None)
                if failure:
                    task["_execution_error"] = str(failure)
                else:
                    task.pop("_execution_error", None)
                self._mark_paid_if_spent(task, before_m, before_v)
                if task.get("_paid") and task["action"] in {"train", "build"}:
                    # Debit this frame only. The next snapshot includes the charge.
                    spent_m = max(0.0, before_m - self.ai.minerals)
                    spent_v = max(0.0, before_v - self.ai.vespene)
                    if spent_m or spent_v:
                        budget_m = max(0.0, budget_m - spent_m)
                        budget_v = max(0.0, budget_v - spent_v)
                        budget_supply = max(0.0, budget_supply - cost["supply"])
                blocker = self._execution_blocker(task)
                if blocker and not task["_act_done"]:
                    task["_waiting_for"] = blocker

            if committed:
                try:
                    await _execute_act()
                except Exception as exc:
                    logger.warning("Act execute failed: %s", exc)
                    task["_act_done"] = False
                    task["_execution_error"] = repr(exc)
                # Expand may report done once ordered, before the bank is charged.
                if self._should_hold_budget(task, to_count):
                    _soft_reserve()
                continue

            if self._prereq_blocked(task):
                # Missing prerequisites must not soft-reserve resources.
                task["_act_done"] = False
                continue

            blocker = self._execution_blocker(task)
            if blocker:
                task["_waiting_for"] = blocker
                task["_act_done"] = False
                continue

            can_fund = (
                cost["minerals"] <= budget_m
                and cost["vespene"] <= budget_v
                and cost["supply"] <= budget_supply
                and cost["energy"] <= budget_e
            )
            if not can_fund:
                if cost["supply"] > budget_supply:
                    # No native production can start. Leave other resources
                    # available for explicit supply and infrastructure requests.
                    task["_waiting_for"] = "supply"
                    task["_act_done"] = False
                    continue
                # Soft-reserve so later cheaper demands cannot starve this one.
                task["_waiting_for"] = (
                    "supply" if cost["supply"] > budget_supply else
                    "energy" if cost["energy"] > budget_e else
                    resource_shortfall(cost["minerals"], cost["vespene"], budget_m, budget_v) or "resources"
                )
                # Unpaid work has no native population commitment.
                _soft_reserve(include_supply=False)
                task["_act_done"] = False
                continue

            try:
                await _execute_act()
                # Claim this demand's next unit cost until payment is observed.
                if self._should_hold_budget(task, to_count):
                    _soft_reserve()
            except Exception as exc:
                logger.warning("Act execute failed: %s", exc)
                task["_act_done"] = False
                task["_execution_error"] = repr(exc)

        self._apply_group_transfers()
        self._apply_group_merges()
        return True

    def _apply_group_transfers(self) -> None:
        """Move requested members directly between already-bound missions."""
        by_id = {str(task.get("task_id")): task for task in self.active_tasks}
        for destination in self.active_tasks:
            if destination.get("action") != "combat":
                continue
            destination_act = destination.get("_act")
            if destination_act is None:
                continue
            applied = destination.setdefault("_applied_transfer_ids", set())
            for transfer in destination.get("transfer_requests") or []:
                transfer_id = str(transfer.get("transfer_id") or "")
                if not transfer_id or transfer_id in applied:
                    continue
                source = by_id.get(str(transfer.get("source_demand_id") or ""))
                source_act = source.get("_act") if source is not None else None
                if source_act is None or not getattr(source_act, "_bound", False):
                    continue
                if destination_act.absorb_units(
                    source_act,
                    dict(transfer.get("units") or {}),
                    destination_group=str(destination.get("group") or ""),
                ):
                    applied.add(transfer_id)

    def _apply_group_merges(self) -> None:
        """Transfer mission-owned tags after all active combat acts exist."""
        by_id = {str(task.get("task_id")): task for task in self.active_tasks}
        for destination in self.active_tasks:
            source_ids = [str(item) for item in destination.get("merge_source_ids") or []]
            if destination.get("action") != "combat" or not source_ids:
                continue
            destination_act = destination.get("_act")
            if destination_act is None or not getattr(destination_act, "_bound", False):
                continue
            applied = destination.setdefault("_merged_source_ids", set())
            pending = [source_id for source_id in source_ids if source_id not in applied]
            sources = [by_id.get(source_id) for source_id in pending]
            source_acts = [source.get("_act") if source is not None else None for source in sources]
            if any(
                act is None or not getattr(act, "_bound", False) or getattr(act, "end_reason", None)
                for act in source_acts
            ):
                continue
            for source_id, source_act in zip(pending, source_acts):
                destination_act.absorb_group(
                    source_act,
                    destination_group=str(destination.get("group") or ""),
                )
                applied.add(source_id)
