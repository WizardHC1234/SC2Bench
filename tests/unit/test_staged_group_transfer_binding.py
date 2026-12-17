"""Same-decision ownership transfers bind original stock before splitting it."""
import asyncio

import pytest
from sc2.position import Point2
from sc2.units import Units

from sc2bench_env.backends.sharpy.macro import ActOngoingMacroTasks
from sc2bench_env.interface.actions import parse_decision
from sc2bench_env.runtime.task_manager import TaskManager
from tests.unit.test_combat_execution import UnitStub, mission


def dispatch(count, target="zone_4", source="group_0"):
    return {"name": "combat", "arguments": {
        "style": "attack", "target": target, "units": {"marine": count}, "source": source,
    }}


class NativeGroupHarness:
    def __init__(self, stock):
        self.manager = TaskManager()
        self.ai = mission(own=[UnitStub(i) for i in range(1, stock + 1)]).ai
        self.ai.bench_group0_tags = set(range(1, stock + 1))
        self.ai.minerals = self.ai.vespene = 0
        self.ai.supply_used, self.ai.supply_cap = stock, 200
        self.ai.structures = Units([], self.ai)
        self.acts = {}
        self.tasks = []

    def submit(self, *actions, advertised_idle=None):
        idle = len(self.ai.bench_group0_tags) if advertised_idle is None else advertised_idle
        receipts = self.manager.submit_decision(
            parse_decision([*actions, {"name": "advance", "arguments": {"seconds": 1}}]),
            game_time=0, idle_army={"marine": idle},
        )
        assert all(row.result == "accepted" for row in receipts), receipts

    def frame(self):
        previous = {task["task_id"]: task for task in self.tasks}
        self.tasks = []
        for demand in self.manager.active_demands():
            if demand.group not in self.acts:
                act = mission(own=[])
                act.ai = self.ai
                act.units = dict(demand.units)
                act._resolve_target = lambda: Point2((100, 0))
                act._resolve_zone = lambda: (None, None)
                act._target_confirmed_clear = lambda *args: False

                async def no_commands(*args):
                    pass

                # Only unit ownership is under test, not low-level movement.
                act._drive_combat = no_commands
                self.acts[demand.group] = act
            task = previous.get(demand.demand_id, {})
            task.update(task_id=demand.demand_id, action="combat", style=demand.style,
                        target=demand.target, group=demand.group, units=dict(demand.units),
                        membership_revision=demand.membership_revision,
                        command_revision=demand.command_revision,
                        transfer_requests=list(demand.transfer_requests),
                        order_index=demand.order_index, _act=self.acts[demand.group], _started=True)
            self.tasks.append(task)
        macro = ActOngoingMacroTasks(self.tasks)
        macro.ai = self.ai
        asyncio.run(macro.execute())

    def assert_ownership(self, expected, home=()):
        actual = {group: set(act._tags) for group, act in self.acts.items()}
        assert {group: len(tags) for group, tags in actual.items()} == expected
        all_owned = [tag for tags in actual.values() for tag in tags]
        assert len(set(all_owned)) == len(all_owned), "No unit belongs to two missions"
        assert set(all_owned) == self.ai.bench_combat_tags
        assert self.ai.bench_group0_tags == set(home)
        assert not set(all_owned) & set(home)
        assert set(all_owned) | set(home) == {unit.tag for unit in self.ai.units}


@pytest.mark.parametrize("transferred", [2, 4])
def test_newly_staged_source_binds_its_full_stock_before_partial_or_full_transfer(transferred):
    h = NativeGroupHarness(4)
    h.submit(dispatch(4), dispatch(transferred, "zone_6", "group_1"))
    h.frame()
    h.assert_ownership({"group_1": 4-transferred, "group_2": transferred})
    assert h.acts["group_2"]._bound
    assert h.acts["group_1"].end_reason == ("transferred_into:group_2" if transferred == 4 else None)
    assert not h.acts["group_1"]._outgoing_pending_counts
    assert not h.acts["group_2"]._external_pending_counts
    # Requests remain in the task snapshot until acknowledgement; they must not
    # bind more stock or run again in the following native frames.
    for _ in range(3):
        h.frame()
        h.assert_ownership({"group_1": 4-transferred, "group_2": transferred})


def test_chain_of_newly_staged_groups_conserves_all_original_tags():
    h = NativeGroupHarness(4)
    h.submit(dispatch(4), dispatch(2, "zone_6", "group_1"), dispatch(1, "zone_8", "group_2"))
    for _ in range(3):
        h.frame()
        h.assert_ownership({"group_1": 2, "group_2": 1, "group_3": 1})
        assert all(act._bound for act in h.acts.values())
        assert all(not act._external_pending_counts and not act._outgoing_pending_counts
                   for act in h.acts.values())


def test_existing_bound_source_keeps_members_while_transferring_a_subset():
    h = NativeGroupHarness(4)
    h.submit(dispatch(4))
    h.frame()
    original = set(h.acts["group_1"]._tags)
    h.submit(dispatch(2, "zone_6", "group_1"))
    h.frame()
    h.assert_ownership({"group_1": 2, "group_2": 2})
    assert set(h.acts["group_1"]._tags) | set(h.acts["group_2"]._tags) == original


def test_home_reinforcement_then_outgoing_transfer_binds_both_in_the_same_frame():
    h = NativeGroupHarness(6)
    h.submit(dispatch(4))
    h.frame()
    h.submit({"name": "combat", "arguments": {"group": "group_1", "units": {"marine": 2}}},
             dispatch(3, "zone_6", "group_1"))
    h.frame()
    h.assert_ownership({"group_1": 3, "group_2": 3})


def test_reinforcement_is_counted_once_while_travelling_and_after_meeting():
    h = NativeGroupHarness(6)
    h.submit(dispatch(4))
    h.frame()
    group = h.acts["group_1"]
    for unit in h.ai.units:
        if unit.tag in group._tags:
            unit.position = Point2((40, 40))
    h.submit({"name": "combat", "arguments": {"group": "group_1", "units": {"marine": 2}}})
    h.frame()
    assert group.alive_counts == {"marine": 6}
    assert group.regrouping_counts == {"marine": 2}
    for unit in h.ai.units:
        unit.position = Point2((41, 41))
    h.frame()
    assert group.alive_counts == {"marine": 6}
    assert not group.regrouping_counts


def test_failed_full_stock_selection_does_not_partially_bind_or_transfer():
    h = NativeGroupHarness(3)
    h.submit(dispatch(4), dispatch(2, "zone_6", "group_1"), advertised_idle=4)
    h.frame()
    h.assert_ownership({"group_1": 0, "group_2": 0}, home=(1, 2, 3))
    assert h.acts["group_1"].failure_reason == "insufficient_units:marine:requested=4:available=3:missing=1"
    assert not h.acts["group_2"]._bound
    assert not h.tasks[1].get("_applied_transfer_ids")
