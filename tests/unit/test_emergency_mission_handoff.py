"""Emergency defense borrows control, without deleting model-owned members."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import MoveType
from sharpy.managers.core.roles import UnitTask
from tests.unit.test_combat_execution import UnitStub, mission


def setup(loaned=(1, 2)):
    members = [UnitStub(1), UnitStub(2)]
    act = mission(own=members)
    act.units = {"marine": 2}
    act._bound, act._tags = True, [1, 2]
    act.ai.bench_combat_tags = {1, 2}
    act.ai.bench_group0_tags = set()
    act.ai.bench_emergency_defense_tags = set(loaned)
    act._platform_name = lambda _: "marine"
    act._resolve_target = lambda: Point2((20, 0))
    act._resolve_zone = lambda: (None, None)
    act._target_confirmed_clear = lambda *_: False
    act._configure_micro_boundary = lambda *_: None
    act._sync_overlord_creep = lambda *_: None
    act._maybe_start_transport = lambda *_: None
    act._creep_locked = set()
    calls = []
    act.roles.set_tasks = lambda role, units: calls.append((role, {u.tag for u in units}))

    async def drive(units, target, move_type):
        calls.append(("drive", {u.tag for u in units}))

    act._drive_combat = drive
    return act, calls


def test_all_borrowed_members_remain_living_and_do_not_receive_mission_orders():
    act, calls = setup()
    assert asyncio.run(act.execute()) is False
    assert act.alive_counts == {"marine": 2}
    assert set(act._tags) == act.ai.bench_combat_tags == {1, 2}
    assert act.end_reason is None and calls == []


def test_partial_borrow_preserves_counts_and_only_controls_remaining_members():
    act, calls = setup((1,))
    assert asyncio.run(act.execute()) is False
    assert act.alive_counts == {"marine": 2}
    assert calls == [(UnitTask.Reserved, {2}), ("drive", {2})]
    assert act._tags == [1, 2]
    # The same current task resumes when defense releases the loan.
    act.ai.bench_emergency_defense_tags.clear()
    calls.clear()
    assert asyncio.run(act.execute()) is False
    assert calls == [(UnitTask.Reserved, {1, 2}), ("drive", {1, 2})]


def test_destroyed_borrowed_members_are_still_detected_as_casualties():
    act, _ = setup()
    act.ai.units = Units([], act.ai)
    assert asyncio.run(act.execute()) is True
    assert act.end_reason == "force_destroyed"


@pytest.mark.parametrize("loaned", [(1,), (1, 2)])
def test_retreat_reclaims_own_members_and_completes_at_home(loaned):
    act, calls = setup(loaned)
    act.ai.bench_emergency_defense_tags.add(99)
    act.update_order("attack", "zone_0", True, 1)
    assert asyncio.run(act.execute()) is True
    assert calls[0] == (UnitTask.Reserved, {1, 2})
    assert act.ai.bench_emergency_defense_tags == {99}
    assert act.end_reason == "withdrawn"
    assert act.ai.bench_group0_tags == {1, 2}


@pytest.mark.parametrize("partial", [False, True])
def test_releasing_members_never_overwrites_a_live_defense_role(partial):
    act, calls = setup((1,))
    if partial:
        assert act._release_members(list(act.ai.units)) is True
    else:
        assert act._release("withdrawn") is True
    assert calls == [(UnitTask.Idle, {2})]
    assert act.ai.bench_group0_tags == {2}
    assert act.ai.bench_emergency_defense_tags == {1}
    assert not act.ai.bench_combat_tags
