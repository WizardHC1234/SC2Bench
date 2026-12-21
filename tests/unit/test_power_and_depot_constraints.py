"""Constraints observed in native matches must not appear as usable capacity."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
import pytest
import numpy as np
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.ability_id import AbilityId as A
from sc2.position import Point2
from sc2.units import Units
from sharpy.plans.tactics.terran import LowerDepots
from sc2bench_env.backends.sharpy.races import protoss_execution, protoss_production
from sc2bench_env.backends.sharpy.races.protoss import ProtossAdapter
from tests.unit.test_platform_audit_repairs import inventory, unit


def test_lowered_depot_respects_temporary_ability_lock_per_depot():
    first, second = [MagicMock(tag=tag, is_ready=True, orders=[], position=Point2((10, y)))
                     for tag, y in [(1, 10), (2, 13)]]
    enemy = unit(3, U.ZERGLING)
    enemy.position = Point2((13,11))
    enemy.is_flying = enemy.is_burrowed = False
    enemy.radius = .375
    ai = inventory()
    ai._distance_units_to_pos = lambda units, point: np.array([u.position.distance_to(point) for u in units])
    ai.enemy_units = Units([enemy], ai)
    act = LowerDepots()
    act.ai = ai
    act.cache = NS(own=lambda kind: [first, second] if kind == U.SUPPLYDEPOTLOWERED else [])
    raise_depot = A.MORPH_SUPPLYDEPOT_RAISE
    act.cd_manager = NS(available_dict={1: [], 2: [raise_depot]})
    asyncio.run(act.execute())
    first.assert_not_called()
    second.assert_called_once_with(raise_depot)
    act.cd_manager.available_dict = {1: [raise_depot], 2: []}
    asyncio.run(act.execute())
    first.assert_called_once_with(raise_depot)
    second.assert_called_once_with(raise_depot)


@pytest.mark.parametrize('enemy',[False,True])
def test_depot_waits_for_ground_occupant_before_raising(enemy):
    depot=MagicMock(type_id=U.SUPPLYDEPOTLOWERED,is_ready=True,orders=[],position=Point2((10,10)))
    occupant=unit(2,U.ZERGLING if enemy else U.MARINE)
    occupant.position=Point2((10,10));occupant.is_flying=False;occupant.is_burrowed=False;occupant.radius=.375
    nearby=unit(3,U.ZERGLING);nearby.position=Point2((13,10));nearby.is_flying=False;nearby.radius=.375
    ai=inventory(*([] if enemy else [occupant]))
    ai._distance_units_to_pos=lambda units,point:np.array([u.position.distance_to(point) for u in units])
    ai.enemy_units=Units([nearby,*([occupant] if enemy else [])],ai)
    ai.all_units=Units([*ai.units,*ai.enemy_units],ai)
    act=LowerDepots();act.ai=ai
    act.cache=NS(own=lambda kind:Units([depot] if kind==U.SUPPLYDEPOTLOWERED else [],ai))
    asyncio.run(act.execute());depot.assert_not_called()
    occupant.position=Point2((7,10))
    asyncio.run(act.execute());depot.assert_called_once()


@pytest.mark.parametrize('kind,target',[(U.ROBOTICSFACILITY,'immortal'),(U.GATEWAY,'zealot'),(U.WARPGATE,'zealot')])
def test_unpowered_producer_has_explicit_blocker(kind,target):
    producer=unit(1,kind);producer.is_powered=False
    ai=inventory(structures=[producer])
    assert protoss_execution.execution_blocker(ai,{'action':'train','target':target})=='unpowered'


def test_unpowered_robo_has_no_free_production_slots():
    robo=unit(1,U.ROBOTICSFACILITY);robo.is_powered=False;robo.build_progress=1
    ai=inventory(structures=[robo])
    row=next(r for r in protoss_production.read_production_capacity(ai,ProtossAdapter()) if r['facility']=='robotics_facility')
    assert row['free_slots']==0 and row['unpowered']==1


def test_reserved_gateway_capacity_agrees_across_brief_and_queries():
    from sc2bench_env.adapters.llm.tool_results import render_tool_result
    from sc2bench_env.interface.observations import Observation, agent_observation_view, render_brief_observation_text
    from sc2bench_env.runtime.query_tools import query_production_state

    gates = [unit(i, U.GATEWAY) for i in range(1, 5)]
    for gate in gates:
        gate.build_progress = 1
        gate.is_powered = gate.tag != 3
        gate.orders = [object()] if gate.tag in (2, 3) else []
    ai = inventory(structures=gates)
    ai.bench_warp_reserve_tags = {1, 2, 3}
    obs = Observation()
    obs.game.race = "protoss"
    obs.production = protoss_production.read_production_capacity(ai, ProtossAdapter())
    brief = render_brief_observation_text(agent_observation_view(obs).to_dict())
    assert "gateway 1/1 (1 unpowered) (2 reserved for conversion)" in brief
    for targets in ([], ["zealot"]):
        result = query_production_state(obs.to_dict(), race="protoss", targets=targets)
        text = render_tool_result("query_production_state", result)
        assert "gateway 4 (unpowered 1, 2 reserved for conversion, free slots 1/1)" in text
        if targets:
            assert "zealot via gateway: free slots 1/1" in text


def test_brief_production_reports_power_loss_and_distinguishes_unknown():
    from sc2bench_env.interface.observation_text import brief_facility_lines
    assert brief_facility_lines(None)==['unknown']
    assert brief_facility_lines([])==['none']
    row={'facility':'robotics_facility','ready_grounded':1,'capacity':0,'free_slots':0,'unpowered':1}
    text=' '.join(brief_facility_lines([row],race='protoss'))
    assert 'unpowered 1' in text and 'free slots 0/0' in text
