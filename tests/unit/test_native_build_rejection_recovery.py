"""A positive placement query must not override a later native rejection."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock
import pytest

from sc2bench_env.backends.sharpy.backend import SharpyBackend, _ensure_runtime_paths
_ensure_runtime_paths()
from sc2.data import ActionResult, Race
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.plans.acts import GridBuilding, Expand
from sc2bench_env.adapters.llm.observation import platform_messages
from sc2bench_env.backends.sharpy.races import get_adapter
from sc2bench_env.interface.actions import AdvanceAction, DecisionBatch, GameAction
from sc2bench_env.interface.observation_text import render_feedback_text
from sc2bench_env.interface.observations import render_observation_text
from sc2bench_env.runtime.task import DemandState
from sc2bench_env.runtime.task_manager import DemandUpdate, TaskManager


@pytest.mark.parametrize("race,source,ability,target,prereq", [
    ("terran", U.COMMANDCENTER, A.UPGRADETOORBITAL_ORBITALCOMMAND, "orbital_command", "barracks"),
    ("terran", U.COMMANDCENTER, A.UPGRADETOPLANETARYFORTRESS_PLANETARYFORTRESS, "planetary_fortress", "engineering_bay"),
    ("zerg", U.HATCHERY, A.UPGRADETOLAIR_LAIR, "lair", "spawning_pool"),
    ("zerg", U.LAIR, A.UPGRADETOHIVE_HIVE, "hive", "infestation_pit"),
    ("protoss", U.NEXUS, A.NEXUSTRAIN_PROBE, None, None),
])
def test_observed_townhall_orders_distinguish_training_and_morphs(race, source, ability, target, prereq):
    from sc2bench_env.backends.sharpy.state_reader import read_snapshot
    from sc2bench_env.interface.observation_text import section
    from sc2bench_env.runtime.observation_builder import available_targets
    from tests.unit.test_zone_threat import UnitList

    adapter = get_adapter(race)
    name = adapter.normalize_unit_name(source.name)
    hall = NS(type_id=source, tag=100, is_ready=True, build_progress=1,
              orders=[NS(ability=NS(id=ability))])
    halls = UnitList([hall])
    ai = NS(structures=halls, units=UnitList(), townhalls=halls)
    snapshot, *_ = read_snapshot(ai, NS(normalize_unit_name=adapter.normalize_unit_name,
                                        townhall_targets=adapter.townhall_targets))
    rows = snapshot.info["structures"]
    assert rows[0].get("morphing_to") == target
    text = "\n".join(section("structures", rows))
    if not target:
        assert "Morphing to" not in text
        return
    assert f"townhall_0 | {name} | {target}" in text
    buildings = {prereq: {"completed": 1}, name: {"completed": 1}}
    assert target not in available_targets(race=race, building=buildings, structures=rows)["morph_townhall"]
    rows.append({"id": "townhall_1", "type": name})
    assert target in available_targets(race=race, building=buildings, structures=rows)["morph_townhall"]


@pytest.mark.parametrize("race,worker,ability,target", [
    ("terran", "scv", A.TERRANBUILD_COMMANDCENTER, "command_center"),
    ("protoss", "probe", A.PROTOSSBUILD_NEXUS, "nexus"),
    ("zerg", "drone", A.ZERGBUILD_HATCHERY, "hatchery"),
])
def test_native_rejection_does_not_end_a_pending_expansion(race, worker, ability, target):
    backend = SharpyBackend()
    backend._adapter = get_adapter(race)
    manager = TaskManager(race=race)
    manager.submit_decision(DecisionBatch(
        actions=(GameAction("build", target, 1),), advance=AdvanceAction(25)), game_time=352)
    demand = manager.active_demands()[0]
    manager.begin_decision_step(game_time=377)
    manager.apply_updates([DemandUpdate(demand_id=demand.demand_id,
                                        state=DemandState.WORKER_EN_ROUTE)], game_time=377)
    backend._bridge.native_command_errors[(worker, ability.value, ActionResult.CouldntReachTarget.value)] = 2
    manager.record_execution_events(backend.collect_execution_events())
    events = manager.events_since_boundary()
    assert not backend.collect_execution_events()
    assert events[-1]["command"] == ability.name and events[-1]["count"] == 2
    assert events[-1]["reason"] == "CouldntReachTarget"
    assert demand.is_active
    obs = {"game": {"race": race}, "production_priority": manager.production_priority_summary(),
           "recent_events": events}
    for text in (platform_messages("", obs, {"events": events})[-1]["content"],
                 render_observation_text(obs)):
        assert "CouldntReachTarget" not in text
        assert "worker assigned" in text and text.count("build_status") == 1
        assert f"{target} x1 is still active" in text
        assert f"A new build would request another {target}" in text
        assert "demand_failed" not in text
    assert "CouldntReachTarget" in render_feedback_text({"events": events})


@pytest.mark.parametrize("race,target", [
    ("terran", "supply_depot"), ("protoss", "stargate"), ("zerg", "spawning_pool"),
])
def test_placement_recovered_in_same_step_only_hides_resolved_warning(race, target):
    warning = dict(type="execution_warning", placement_target=target, reason="CouldntReachTarget")
    events = [warning, dict(type="build_started", target=target)]
    obs = {"game": {"race": race}, "production_priority": [], "recent_events": events}

    def views():
        return (platform_messages("", obs, {"events": events})[-1]["content"], render_observation_text(obs))

    for text in views():
        assert target in text and "CouldntReachTarget" not in text
    assert "CouldntReachTarget" in render_feedback_text({"events": events})
    events.append(dict(type="demand_failed", target=target, action="build", reason="placement_failed"))
    for text in views():
        assert "placement_failed" in text and "CouldntReachTarget" in text
    events[:] = [dict(type="build_started", target="other"), warning]
    for text in views():
        assert "CouldntReachTarget" in text


@pytest.mark.parametrize("outcome", ["build_started", "demand_failed"])
def test_build_warning_reports_only_current_outstanding_work(outcome):
    warning = dict(type="execution_warning", unit_type="scv", placement_target="command_center",
                   command="TERRANBUILD_COMMANDCENTER", reason="CouldntReachTarget", count=1)
    event = dict(type=outcome, target="command_center")
    if outcome == "demand_failed":
        event.update(action="build", reason="placement_failed")
    feedback = {"events": [event, warning]}
    rows = [dict(action="build", target="barracks", remaining=1, state="waiting_to_start")]
    obs = {"production_priority": rows}
    text = platform_messages("", obs, feedback)[-1]["content"]
    label = "Construction started: command_center" if outcome == "build_started" else outcome
    assert label in text and "still active" not in text
    if outcome == "demand_failed":
        assert "placement_failed" in text
    # A separate order for the same building may still be pending.
    rows.append(dict(action="build", target="command_center", remaining=2, state="waiting_to_start"))
    text = platform_messages("", obs, feedback)[-1]["content"]
    assert label in text and "command_center x2 is still active" in text


@pytest.mark.parametrize("ability,reason", [
    (A.TERRANBUILD_COMMANDCENTER, ActionResult.NotEnoughMinerals),
    (A.TERRANBUILD_REFINERY, ActionResult.CouldntReachTarget),
    (A.MOVE, ActionResult.CouldntReachTarget),
])
def test_unrelated_warnings_keep_the_native_diagnostic(ability, reason):
    backend = SharpyBackend()
    backend._adapter = get_adapter("terran")
    backend._bridge.native_command_errors[("scv", ability.value, reason.value)] = 1
    warning, = backend.collect_execution_events()
    assert "placement_target" not in warning
    assert warning["reason"] == reason.name


def fixture():
    act=GridBuilding(U.SUPPLYDEPOT,1)
    bad,good=Point2((10,10)),Point2((14,10))
    worker=NS(tag=1,orders=[NS(ability=NS(id=A.TERRANBUILD_SUPPLYDEPOT),target=bad)],stop=MagicMock())
    act.ai=NS(time=10,state=NS(action_errors=[]),
              _game_data=NS(units={U.SUPPLYDEPOT.value:NS(creation_ability=NS(id=A.TERRANBUILD_SUPPLYDEPOT,exact_id=A.TERRANBUILD_SUPPLYDEPOT))}),
              can_place=AsyncMock(return_value=[True]),find_placement=AsyncMock(return_value=good))
    act.builder_tag=1
    act.cache=NS(by_tag=lambda _:worker)
    act.clear_worker=MagicMock()
    act._remember_build(worker,bad)
    return act,worker,bad,good


@pytest.mark.parametrize("failure", [ActionResult.CantBuildLocationInvalid,ActionResult.CouldntReachTarget,ActionResult.CantFindPlacementLocation])
def test_rejected_native_order_is_stopped_and_new_position_is_used(failure):
    act,worker,bad,good=fixture()
    act.ai.state.action_errors=[NS(unit_tag=1,ability_id=A.TERRANBUILD_SUPPLYDEPOT.value,result=failure.value)]
    assert asyncio.run(act.execute()) is False
    worker.stop.assert_called_once()
    assert act.waiting_reason=="build_location_rejected"
    assert asyncio.run(act.checked_position(bad))==good
    act.clear_worker.assert_called_once()


@pytest.mark.parametrize("kind,method", [
    (U.BARRACKS, "build_terran"), (U.GATEWAY, "build_protoss"), (U.SPAWNINGPOOL, "build_zerg")
])
def test_grid_recovery_checks_reachability_before_resubmission(kind, method):
    act, worker, bad, good = fixture()
    act.unit_type = kind
    act.ai.state.action_errors = [NS(unit_tag=1, ability_id=A.TERRANBUILD_SUPPLYDEPOT.value,
                                     result=ActionResult.CouldntReachTarget.value)]
    assert act._observe_build_rejection()
    worker.distance_to = lambda _: 20
    worker.build = MagicMock()
    worker.orders = []
    act.ai.client = NS(query_pathing=AsyncMock(side_effect=[None, 23.0]))
    asyncio.run(getattr(act, method)(worker, 0, good))
    worker.build.assert_not_called()
    assert act.waiting_reason == "builder_path_blocked" and act._recently_rejected(good)
    act.get_count = MagicMock(return_value=0)
    act.pending_build = MagicMock(return_value=0)
    act.cache.own = lambda _: NS(not_ready=NS(amount=0))
    assert not asyncio.run(act.execute())
    act.ai.time += 2
    reachable = Point2((18, 10))
    asyncio.run(getattr(act, method)(worker, 0, reachable))
    worker.build.assert_called_once_with(kind, reachable)


def test_native_query_cannot_reselect_a_recently_rejected_point():
    act,worker,bad,good=fixture()
    act.ai.bench_rejected_build_locations={(U.SUPPLYDEPOT.value,tuple(bad)):20}
    act.ai.find_placement=AsyncMock(side_effect=[bad,bad,good])
    assert asyncio.run(act.checked_position(bad))==good
    assert act.ai.find_placement.await_count==3


def test_all_rejected_alternatives_wait_without_claiming_a_build():
    act,worker,bad,good=fixture()
    act.ai.bench_rejected_build_locations={(U.SUPPLYDEPOT.value,tuple(bad)):20}
    act.ai.find_placement=AsyncMock(return_value=bad)
    assert asyncio.run(act.checked_position(bad)) is None
    assert act.waiting_reason=="build_location_rejected"
    act.ai.time=21
    assert asyncio.run(act.checked_position(bad))==bad


def test_unrelated_error_does_not_stop_a_valid_worker_order():
    act,worker,bad,good=fixture()
    act.ai.state.action_errors=[NS(unit_tag=2,ability_id=A.TERRANBUILD_SUPPLYDEPOT.value,result=ActionResult.CantBuildLocationInvalid.value)]
    assert act._observe_build_rejection() is False
    worker.stop.assert_not_called()


def test_unsupported_build_waits_without_blacklisting_the_site():
    act, worker, bad, _ = fixture()
    act.ai.state.action_errors = [NS(unit_tag=1, ability_id=A.TERRANBUILD_SUPPLYDEPOT.value,
                                    result=ActionResult.NotSupported.value)]
    assert asyncio.run(act.execute()) is False
    worker.stop.assert_called_once()
    assert act.waiting_reason == "build_order_rejected"
    assert not act._recently_rejected(bad)
    act.ai.state.action_errors = []
    act.ai.time += 4.9
    assert asyncio.run(act.execute()) is False
    act.ai.time += .2
    assert not act._observe_build_rejection()
    assert asyncio.run(act.checked_position(bad)) == bad


@pytest.mark.parametrize("race,target,required", [
    ("terran", "bunker", "barracks"),
    ("protoss", "photon_cannon", "forge"),
    ("zerg", "spine_crawler", "spawning_pool"),
])
def test_builder_loses_prerequisite_on_way_to_site_and_resumes(race, target, required):
    from sc2bench_env.backends.sharpy.macro import ActOngoingMacroTasks
    from sc2bench_env.interface.observation_text import blocker_text

    act = get_adapter(race).create_act(NS(action="build", target=target), to_count=1)
    act.execute = AsyncMock(return_value=False)
    act.get_count = MagicMock(return_value=0)
    act.release_build_order = MagicMock()
    task = dict(action="build", target=target, _started=True, _act=act,
                _resource_committed=True, _paid=True)
    macro = ActOngoingMacroTasks([task], race=race)
    macro.ai = NS(minerals=500, vespene=200, supply_cap=60, supply_used=15, already_pending=lambda _: 0,
                  structures=lambda _: NS(ready=[]), units=lambda _: NS(ready=[]))
    macro._count_ready = lambda name: 0
    macro._execution_blocker = lambda task: None
    for _ in range(56):
        asyncio.run(macro.execute())
    act.execute.assert_not_awaited()
    act.release_build_order.assert_called_once()
    assert blocker_text(task["_waiting_for"]) == "requires ready " + required
    assert "_paid" not in task and "_resource_committed" not in task
    macro._count_ready = lambda name: int(name == required)
    asyncio.run(macro.execute())
    act.execute.assert_awaited_once()
    assert "_waiting_for" not in task


def test_started_bunker_continues_after_loss_of_barracks():
    from sc2bench_env.backends.sharpy.macro import ActOngoingMacroTasks

    act = GridBuilding(U.BUNKER, 1)
    act.get_count = MagicMock(return_value=1)
    act.release_build_order = MagicMock()
    act.execute = AsyncMock(return_value=True)
    task = dict(action="build", target="bunker", _started=True, _act=act, _resource_committed=True)
    macro = ActOngoingMacroTasks([task])
    macro.ai = NS(minerals=0, vespene=0, supply_cap=60, supply_used=15, structures=lambda _: NS(ready=[]))
    macro._count_ready = lambda name: 0
    asyncio.run(macro.execute())
    act.release_build_order.assert_not_called()
    act.execute.assert_awaited_once()
    assert "_waiting_for" not in task


def test_cached_slot_failure_uses_a_legal_nearby_solver_slot_on_other_parity():
    act,worker,bad,_=fixture()
    valid=bad.offset((3,3))
    far=bad.offset((20,0))
    act.building_solver=NS(buildings2x2=[bad,valid,far])
    act.ai.can_place=AsyncMock(side_effect=[[False],[True]])
    act.ai.find_placement=AsyncMock(return_value=None)
    assert asyncio.run(act.checked_position(bad))==valid
    assert act.ai.can_place.call_args.args[1]==[valid]
    act.ai.find_placement.assert_not_awaited()


def test_other_solver_slot_cannot_overlap_a_pending_structure():
    act,worker,bad,_=fixture()
    blocked=bad.offset((3,3))
    valid=bad.offset((5,0))
    act.building_solver=NS(buildings2x2=[bad,blocked,valid])
    act._pending_build_overlap=lambda p:p==blocked
    act.ai.can_place=AsyncMock(side_effect=[[False],[True]])
    assert asyncio.run(act.checked_position(bad))==valid
    assert act.ai.can_place.call_args.args[1]==[valid]


def test_grid_recovery_can_use_a_further_slot_in_the_same_base_zone():
    act,worker,bad,_=fixture()
    valid=bad.offset((11,0))
    other_zone=bad.offset((12,0))
    class Grid:
        def __getitem__(self,point):return NS(ZoneIndex=2 if point==other_zone else 1)
    act.building_solver=NS(buildings2x2=[bad,valid,other_zone],grid=Grid())
    act.ai.can_place=AsyncMock(side_effect=[[False],[True]])
    assert asyncio.run(act.checked_position(bad))==valid
    assert act.ai.can_place.call_args.args[1]==[valid]


@pytest.mark.parametrize("kind", [U.BARRACKS, U.FACTORY, U.STARPORT])
def test_terran_default_and_cached_slots_require_a_legal_addon_pad(kind):
    act = GridBuilding(kind, 1)
    bad, good = Point2((10.5, 10.5)), Point2((15.5, 10.5))
    blocked_pad = bad.offset((2.5, -.5))
    act.ai = NS(time=0, _game_data=NS(units={kind.value: NS(footprint_radius=1.5)}),
                structures=[], actions=[], workers=[],
                can_place=AsyncMock(side_effect=lambda unit_type, positions:
                    [point != blocked_pad if unit_type == U.SUPPLYDEPOT else True for point in positions]),
                find_placement=AsyncMock(return_value=None))
    act.building_solver = NS(buildings3x3=[bad, good])
    act.clear_worker = MagicMock()
    assert asyncio.run(act.checked_position(bad)) == good
    act.ai.find_placement.assert_not_awaited()


@pytest.mark.parametrize("ability", [
    A.TERRANBUILD_COMMANDCENTER, A.PROTOSSBUILD_NEXUS, A.ZERGBUILD_HATCHERY,
])
def test_expansion_only_crosses_a_stalled_friendly_line_for_its_live_order(ability):
    act = Expand(2)
    site = Point2((20, 20))
    current = NS(ability=NS(id=ability), target=site)
    worker = NS(tag=1, orders=[current], gather=MagicMock(), position=Point2((20, 5)))
    worker.distance_to = lambda point: worker.position.distance_to(point)
    act._last_build_order = dict(worker=1, site=site, point=site, abilities={ability.value})
    act.cache = NS(by_tag=lambda tag: worker)
    act.roles = MagicMock()
    zone = NS(center_location=site, safe_expand_here=True)
    act.zone_manager = NS(expansion_zones=[zone])
    act.ai = NS(time=1, units=[], mineral_field=MagicMock(), unit_tags_received_action=set(),
                state=NS(action_errors=[]))
    assert not act._cross_friendly_line()
    act.ai.time = 5
    assert not act._cross_friendly_line()  # No friendly traffic.
    guard = NS(type_id=U.SIEGETANKSIEGED, is_flying=False, distance_to=lambda _: 1)
    act.ai.units = [guard]
    worker.position = Point2((20, 8))
    assert not act._cross_friendly_line()  # Making progress.
    act.ai.time = 9
    current.target = Point2((32, 32))
    assert not act._cross_friendly_line()
    current.target = site
    zone.safe_expand_here = False
    assert not act._cross_friendly_line()
    zone.safe_expand_here = True
    assert act._cross_friendly_line()
    assert not act._cross_friendly_line()
    worker.gather.assert_called_once()
    assert act.builder_tag == worker.tag
    # The engine can drop the order before the stall timer expires.
    worker.orders = []
    act._last_build_order = dict(worker=1, site=site, point=site, abilities={ability.value})
    assert not act._cross_friendly_line()
    act.ai.state.action_errors = [NS(unit_tag=1, ability_id=ability.value,
                                     result=ActionResult.CouldntReachTarget.value)]
    assert act._cross_friendly_line()
    assert worker.gather.call_count == 2


@pytest.mark.parametrize("race,kind,ability", [
    (Race.Terran,U.COMMANDCENTER,A.TERRANBUILD_COMMANDCENTER),
    (Race.Protoss,U.NEXUS,A.PROTOSSBUILD_NEXUS),
    (Race.Zerg,U.HATCHERY,A.ZERGBUILD_HATCHERY),
])
def test_expansion_recovers_rejected_center_without_reusing_its_bad_order(race,kind,ability):
    act=Expand(2)
    act.knowledge=NS(my_race=race)
    center,nearby=Point2((20,20)),Point2((24,20))
    worker=NS(tag=1,orders=[NS(ability=NS(id=ability),target=center)],stop=MagicMock(),build=MagicMock())
    act.ai=NS(time=10,state=NS(action_errors=[NS(unit_tag=1,ability_id=ability.value,result=ActionResult.CouldntReachTarget.value)]),
              _game_data=NS(units={kind.value:NS(creation_ability=NS(id=ability,exact_id=ability))}),
              can_place=AsyncMock(return_value=[True]),find_placement=AsyncMock(return_value=nearby))
    act.builder_tag=1
    act.cache=NS(by_tag=lambda _:worker)
    act.clear_worker=MagicMock()
    act.set_worker=MagicMock()
    act.get_worker_builder=lambda *_:worker
    act.print=lambda *_:None
    act._remember_build(worker,center)
    assert asyncio.run(act.execute()) is False
    worker.stop.assert_called_once()
    assert act.waiting_reason=="build_location_rejected"
    assert asyncio.run(act.build_expansion(NS(center_location=center))) is True
    worker.build.assert_called_once_with(kind,nearby)
    assert act.ai.find_placement.call_args.kwargs["max_distance"]==4
    act.ai.workers=[NS(orders=[NS(ability=NS(id=ability),target=nearby)])]
    assert act.expanding_in(NS(center_location=center))


@pytest.mark.parametrize("race,kind,ability", [
    (Race.Terran,U.COMMANDCENTER,A.TERRANBUILD_COMMANDCENTER),
    (Race.Protoss,U.NEXUS,A.PROTOSSBUILD_NEXUS),
    (Race.Zerg,U.HATCHERY,A.ZERGBUILD_HATCHERY),
])
def test_rejected_expansion_rotates_builder_then_skips_site_until_retry(race, kind, ability):
    act = Expand(2)
    act.knowledge = NS(my_race=race)
    def site(x, safe=True):
        return NS(center_location=Point2((x, 20)), should_expand_here=True, safe_expand_here=safe)
    first, unsafe, other = site(20), site(40, False), site(60)
    act.zone_manager = NS(expansion_zones=[first, unsafe, other])
    act.ai = NS(time=5, state=NS(action_errors=[]), workers=[], townhalls=[],
                _game_data=NS(units={kind.value: NS(creation_ability=NS(id=ability, exact_id=ability))}),
                can_place=AsyncMock(return_value=[True]),
                find_placement=AsyncMock(return_value=first.center_location.offset((4, 0))))
    act.pending_build = lambda _: 0
    act.print = MagicMock()
    act.roles = MagicMock()
    workers = [NS(tag=i, orders=[], build=MagicMock()) for i in (1, 2)]
    act.cache = NS(by_tag=lambda tag: workers[tag-1])
    act.get_worker_builder = lambda point, tag, roles=None, exclude=None: next(w for w in workers if w.tag != exclude)
    for worker in workers:
        assert asyncio.run(act.build_expansion(first))
        worker.build.assert_called_once()
        act.ai.state.action_errors = [NS(unit_tag=worker.tag, ability_id=ability.value,
                                         result=ActionResult.CouldntReachTarget.value)]
        assert not asyncio.run(act.execute())
        act.ai.time += 1
    assert act._expansion_target()[0] is other
    assert act.execution_blocker() is None
    other.safe_expand_here = False
    assert act.execution_blocker() == "build_location_rejected"
    assert not asyncio.run(act.build_expansion(first))
    act.ai.time += 11
    assert act._expansion_target()[0] is first
    assert act.execution_blocker() is None
