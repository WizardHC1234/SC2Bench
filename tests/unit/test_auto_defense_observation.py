"""Temporary home defense remains visible without changing group ownership."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U

from sc2bench_env.adapters.llm.observation import platform_messages
from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.backends.sharpy.bot import BenchBot
from sc2bench_env.backends.sharpy.races.terran import TerranAdapter
from sc2bench_env.interface.observation_text import brief_combat_lines, combat_lines
from sc2bench_env.runtime.observation_builder import (
    combat_summary, compact_observation, own_forces_view,
)
from tests.unit.test_combat_execution import UnitStub


def backend_progress():
    passenger = UnitStub(5)
    members = [UnitStub(1, U.SIEGETANKSIEGED), UnitStub(2),
               UnitStub(3, U.MEDIVAC, flying=True, passengers=[passenger]), passenger]
    unrelated = UnitStub(4)
    act = NS(_tags=[1, 2, 3, 5, 99], _bound=True, phase="fight", style="attack",
             alive_counts={"marine": 2, "siege_tank": 1, "medivac": 1})
    bot = NS(_macro_tasks=[{"action": "combat", "task_id": "task", "_act": act,
                            "target": "zone_9", "units": dict(act.alive_counts)}],
             units=[*members, unrelated], enemy_units=[], enemy_structures=[],
             adapter=TerranAdapter(), zone_registry=None,
             bench_emergency_defense_tags={1, 2, 4, 5, 99})
    return bot, act


def public_summary(row):
    demand = NS(action="combat", demand_id="task", group="group_1", style="attack",
                target="zone_9", units=dict(row["alive"]))
    manager = NS(race="terran", active_demands=lambda: [demand])
    snapshot = BackendSnapshot(units={"marine": 4, "siege_tank": 1, "medivac": 1},
                               info={"combat_progress": {"task": row}})
    groups = combat_summary(snapshot, manager)
    forces = own_forces_view(snapshot, manager, combat=groups)
    return groups, forces


def test_backend_counts_only_live_on_map_members_and_normalizes_alternate_forms():
    bot, act = backend_progress()
    before = dict(act.alive_counts)
    row = BenchBot._collect_combat_progress(bot)["task"]
    assert row["auto_defense_units"] == {"marine": 1, "siege_tank": 1}
    assert row["alive"] == before and act.alive_counts == before
    assert row["member_tags"] == [1, 2, 3, 5, 99]


@pytest.mark.parametrize("tags", [set(), {4, 99}])
def test_backend_omits_empty_auto_defense_counts(tags):
    bot, _ = backend_progress()
    bot.bench_emergency_defense_tags = tags
    assert "auto_defense_units" not in BenchBot._collect_combat_progress(bot)["task"]


def test_auto_defense_preserves_living_ownership_and_does_not_duplicate_home_pool():
    bot, act = backend_progress()
    row = BenchBot._collect_combat_progress(bot)["task"]
    groups, forces = public_summary(row)
    assert groups["group_1"]["auto_defense_units"] == {"marine": 1, "siege_tank": 1}
    assert groups["group_1"]["alive"] == act.alive_counts
    assert groups["group_0"]["alive"] == {"marine": 2}
    assert forces.assigned == act.alive_counts
    assert forces.free == {"marine": 2}


def test_auto_defense_survives_compaction_and_reaches_actual_model_text():
    bot, _ = backend_progress()
    row = BenchBot._collect_combat_progress(bot)["task"]
    groups, forces = public_summary(row)
    data = {"combat": groups, "own_forces": forces.to_dict()}
    before = deepcopy(data)
    compact = compact_observation(data)
    assert compact["combat"]["group_1"]["auto_defense_units"] == {"marine": 1, "siege_tank": 1}
    expected = "Auto-defending: marine 1, siege_tank 1"
    for text in ("\n".join(combat_lines(groups)), "\n".join(brief_combat_lines(groups)),
                 platform_messages("contract", data)[1]["content"]):
        assert text.count(expected) == 1
        assert "Auto defense units:" not in text
    assert data == before


@pytest.mark.parametrize("counts", [None, {}])
def test_empty_auto_defense_adds_no_text(counts):
    row = {"style": "attack", "target": "zone_9", "alive": {"marine": 2}}
    if counts is not None:
        row["auto_defense_units"] = counts
    groups = {"group_1": row}
    for render in (combat_lines, brief_combat_lines):
        text = "\n".join(render(groups))
        assert "Auto-defending" not in text
        assert "Auto defense units" not in text
