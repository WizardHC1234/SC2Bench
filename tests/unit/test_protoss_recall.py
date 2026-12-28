"""Follow one Nexus Recall from mission execution through the next observation."""
from types import SimpleNamespace as NS

import pytest
from sc2.data import ActionResult
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sc2.units import Units

from sc2bench_env.backends.sharpy.backend import SharpyBackend
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.protoss_recall import RECALL_ABILITY, recall_target
from sc2bench_env.backends.sharpy.races.protoss import ProtossAdapter
from sc2bench_env.interface.actions import parse_decision
from sc2bench_env.interface.observation_text import brief_combat_lines
from sc2bench_env.runtime.observation_builder import combat_summary, compact_observation
from sc2bench_env.runtime.task import Demand
from sc2bench_env.runtime.task_manager import TaskManager
from tests.unit.test_backend_transport import UnitStub, controller, frame


class Nexus(UnitStub):
    def __call__(self, ability, target):
        self.commands.append((ability, target))
        return True


def mission(*positions):
    stalkers = [UnitStub(i, UnitTypeId.STALKER, position=(x, 0))
                for i, x in enumerate(positions, 1)]
    act = controller(own=stalkers)
    act.ai.adapter = ProtossAdapter()
    act.units = {"stalker": len(stalkers)}
    act.ai.structures = Units([Nexus(90, UnitTypeId.NEXUS, energy=100)], act.ai)
    act.update_order("attack", "zone_15", False, 1, "recall", "pending")
    demand = Demand("combat", "zone_15", style="attack", units=act.units, group="group_1",
                    command_revision=1, recall_status="pending", retreat_method="recall")
    act.manager = TaskManager(race="protoss", demands={demand.demand_id: demand})
    act.ai._macro_tasks = [dict(task_id=demand.demand_id, action="combat", target=demand.target,
                                units=act.units, _act=act)]
    return act


def observe(act):
    backend = SharpyBackend()
    bridge = backend._bridge
    key = next(iter(act.manager.demands))
    bridge.active_task_ids = [key]
    bridge.task_meta[key] = ("combat", "zone_15", 1)
    bridge.snapshot.units = dict(act.units)
    bridge.snapshot.info["combat_progress"] = BenchBot._collect_combat_progress(act.ai)
    act.manager.apply_updates(backend.collect_updates(), game_time=act.ai.time)
    groups = combat_summary(bridge.snapshot, act.manager)
    compact = compact_observation({"own_forces": {}, "combat": groups})
    return groups.get("group_1"), "\n".join(brief_combat_lines(compact["combat"]))


def test_empty_mean_casts_on_member_and_only_observed_arrivals_are_confirmed():
    act = mission(25, 85)
    assert not frame(act, 100)
    assert act.ai.structures.first.commands == [(RECALL_ABILITY, Point2((25, 0)))]
    assert act._recalled_tags == {1} and act.driven == [2]
    assert act.recall_report["recalled"] == []
    row, text = observe(act)
    assert row["recall"] == {"status": "submitted"} and "arrival unconfirmed" in text
    act.ai.units.first.position = Point2((2, 0))
    assert not frame(act, 104)
    row, text = observe(act)
    assert row["recall"] == {"status": "confirmed", "arrived": 1}
    assert row["phase"] == "withdrawing" and "1 arrived" in text
    assert act._tags == [2] and act.manager.active_demands()[0].withdrawing


def test_empty_mean_prefers_largest_safe_cluster():
    a, b, c = [UnitStub(i, position=(x, 0)) for i, x in enumerate((10, 65, 64))]
    assert recall_target([a, b, c], []).x in (64, 65)
    assert recall_target([a, b, c], [UnitStub(99, position=(66, 0))]) == a.position


def test_recall_reclaims_borrowed_members_before_selecting_the_cast_area():
    act = mission(35, 36)
    act.ai.bench_emergency_defense_tags = {1, 2}
    assert not frame(act, 100)
    row, _ = observe(act)
    assert row["recall"] == {"status": "submitted"}
    assert not act.ai.bench_emergency_defense_tags and not row.get("auto_defense_units")
    assert not act.driven and len(act.ai.structures.first.commands) == 1
    assert act._recalled_tags == {1, 2}
    for unit in act.ai.units:
        unit.position = Point2((2, 0))
    assert frame(act, 104)
    assert observe(act)[0] is None
    events = [e for e in act.manager.recent_events if e["type"] == "group_recall"]
    assert len(events) == 1 and events[0]["arrived"] == 2


@pytest.mark.parametrize("cooldown", [0, 8])
def test_explicit_recall_can_extract_a_group_in_contact(cooldown):
    act = mission(45, 46)
    act.ai.enemy_units = Units([UnitStub(10, position=(48, 0))], act.ai)
    act.ai.units.first.weapon_cooldown = cooldown
    assert not frame(act, 100)
    assert act.recall_report["status"] == "submitted"
    assert act._recalled_tags == {1, 2} and not act.driven
    assert not frame(act, 101)
    assert len(act.ai.structures.first.commands) == 1 and not act.driven


def test_recall_selects_the_cluster_even_if_a_straggler_is_near_the_mean():
    act = mission(42, 43, 44, 50, 70)
    act.ai.units.first.weapon_cooldown = 7
    assert not frame(act, 100)
    assert act._recalled_tags == {1, 2, 3}
    assert sorted(act.driven) == [4, 5]
    assert act.phase == "withdrawing"


def test_explicit_recall_waits_for_a_safe_area_while_fighting():
    act = mission(45, 46)
    other = UnitStub(55, position=(45, 0))
    act.ai.units.append(other)
    act.ai.units.first.weapon_cooldown = 7
    assert not frame(act, 100)
    assert act.recall_report["waiting_for"] == "clear_recall_area"
    assert not act.ai.structures.first.commands
    other.position = Point2((30, 0))
    assert not frame(act, 101)
    assert act._recalled_tags == {1, 2}


def test_defense_takeover_on_arrival_is_observed_without_releasing_defender():
    act = mission(45)
    assert not frame(act, 100)
    act.ai.bench_group0_tags = set()
    act.ai.bench_emergency_defense_tags = {1}
    act.ai.units.first.position = Point2((2, 0))
    reassigned = []
    act.roles.set_tasks = lambda role, units: reassigned.extend(units)
    assert frame(act, 104)
    assert act.recall_report["recalled"] == [1] and act.end_reason == "recalled"
    assert not reassigned and not act.driven and not act.ai.bench_group0_tags
    assert act.ai.bench_emergency_defense_tags == {1}


@pytest.mark.parametrize("reason", ["CantFindEnoughTargets", "action_result_9999", "arrival_unconfirmed"])
def test_rejection_or_timeout_unlocks_walkers_and_reports_failure_once(reason):
    act = mission(45, 46)
    assert not frame(act, 100)
    error = NS(unit_tag=90, ability_id=RECALL_ABILITY.value,
               result=9999 if reason == "action_result_9999" else ActionResult.CantFindEnoughTargets.value)
    act.ai.state = NS(action_errors=[] if reason == "arrival_unconfirmed" else [error])
    assert not frame(act, 101 if act.ai.state.action_errors else 106)
    row, text = observe(act)
    assert row["recall"] == {"status": "failed", "failure": reason}
    assert "Nexus Recall failed" in text and "withdrawing to home" in text
    assert not act._recalled_tags and act.driven == [1, 2]
    assert act.recall_report["recalled"] == []
    observe(act)
    assert len(act.manager.recent_events) == 1
    demand = act.manager.active_demands()[0]
    assert demand.recall_failure == reason and demand.withdrawing
    assert demand.retreat_method == "move"


def test_unavailable_before_submission_keeps_order_and_allows_retry():
    act = mission(45)
    act.ai.structures.first.energy = 10
    assert not frame(act, 100)
    row, text = observe(act)
    assert row["recall"]["failure"] == "nexus_energy" and "Nexus Recall failed" in text
    demand = act.manager.active_demands()[0]
    assert not demand.withdrawing and demand.style == "attack"
    request = parse_decision([
        {"name": "retreat_group", "arguments": {"group": "group_1", "method": "recall"}},
        {"name": "advance", "arguments": {"seconds": 1}},
    ], race="protoss")
    assert act.manager.submit_decision(request, game_time=102)[0].result == "accepted"
    assert observe(act)[0]["recall"] == {"status": "pending"}  # Old frame cannot fail retry.
