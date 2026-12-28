"""Only an observed Chrono Boost effect identifies its recipient."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.backends.sharpy.backend import SharpyBackend, _ensure_runtime_paths

_ensure_runtime_paths()
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.units import Units
from sc2bench_env.backends.sharpy.acts import ActChrono
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.races.protoss import ProtossAdapter
from sc2bench_env.interface.observation_text import brief_change_lines, event_lines
from sc2bench_env.runtime.task import Demand
from sc2bench_env.runtime.task_manager import TaskManager


def test_chrono_reports_confirmed_recipient_for_each_independent_request():
    ai = NS(time=0, start_location=(0, 0), unit_tags_received_action=set(),
            state=NS(action_errors=[]), _macro_tasks=[])
    buildings = [MagicMock(tag=i, type_id=kind, is_ready=True, is_powered=True, health=500,
                           buffs=[], orders=[] if kind == U.NEXUS else [object()], energy=75)
                 for i, kind in enumerate([U.NEXUS, U.NEXUS, U.GATEWAY, U.CYBERNETICSCORE], 1)]
    ai.structures = ai.all_own_units = Units(buildings, ai)
    nexus, second, gateway, core = buildings
    nexus.distance_to.return_value = second.distance_to.return_value = 1
    backend = SharpyBackend()
    backend._adapter = ProtossAdapter()
    orders = [Demand("chrono_boost", "", order_index=i) for i in range(2)]
    manager = TaskManager(race="protoss", demands={o.demand_id: o for o in orders})
    backend.submit(orders)
    for order in orders:
        act = ActChrono()
        act.ai = ai
        ai._macro_tasks.append({"task_id": order.demand_id, "action": order.action, "_act": act})
        assert not asyncio.run(act.execute())
    ability = AbilityId.EFFECT_CHRONOBOOSTENERGYCOST
    nexus.assert_called_once_with(ability, gateway)
    second.assert_called_once_with(ability, core)
    assert not backend._adapter.read_ability_facts(ai, {})["confirmed_chrono_targets"]

    # Only the second cast is confirmed. A rejected attempt must not claim the Gateway.
    ai.time = 1
    ai.state.action_errors = [NS(unit_tag=nexus.tag, ability_id=ability.value)]
    core.buffs = [BuffId.CHRONOBOOSTENERGYCOST]
    for task in ai._macro_tasks:
        task["_act_done"] = asyncio.run(task["_act"].execute())
    # Even if the recipient is gone at the next decision, its confirmed type is known.
    ai.structures = ai.all_own_units = Units([nexus, second, gateway], ai)
    facts = backend._adapter.read_ability_facts(ai, {})
    assert facts["confirmed_chrono_targets"] == {orders[1].demand_id: "cybernetics_core"}
    backend._bridge.on_frame(
        snapshot=BackendSnapshot(buildings={"nexus": 2}, info=facts),
        in_production_units={}, in_progress_buildings={}, in_progress_research={},
        macro_errors={}, act_completed=BenchBot._collect_act_completed(ai),
    )
    manager.apply_updates(backend.collect_updates(), game_time=1)
    events = manager.recent_events
    assert brief_change_lines(events, [], {}) == ["chrono_boost: cast confirmed on cybernetics_core"]
    assert len(event_lines(events)) == 1 and "confirmed on cybernetics_core" in event_lines(events)[0]
    assert orders[0].is_active


def test_old_chrono_events_without_recipient_remain_unattributed():
    assert brief_change_lines([{"type": "chrono_boost", "target": ""}], [], {}) == [
        "chrono_boost: cast confirmed"
    ]
