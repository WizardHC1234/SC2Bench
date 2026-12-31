"""Queue-time lower bounds use only the proposed work and supplied slots."""
import pytest

from agents.react_agent.initialization.stage import InitializationStage
from sc2bench_env.interface.tools import ToolCall, tool_specs


@pytest.fixture
def calculate(tmp_path, windows_5016_snapshot):
    def run(race="terran", **arguments):
        stage = InitializationStage(tmp_path, windows_5016_snapshot, race, tool_specs(race))
        return stage.call_tool(ToolCall("calculate_production", arguments))

    return run


def test_lab_only_and_mixed_jobs_respect_whole_production_orders(calculate):
    lab = "barracks with tech lab"
    batch = {"units": {"marauder": 6}}
    original = calculate(**batch).data
    assert "queue_bounds" not in original
    assert original["items"]["marauder"]["prerequisites"] == ["barracks", "barracks_techlab"]
    checked = calculate(**batch, ready_slots={lab: 1}, window_seconds=120).data
    assert checked == {**original, "queue_bounds": {lab: {"min_seconds": 126, "min_deficit_seconds": 6}}}

    # Seven jobs of at least 32 seconds on two slots require four waves on one.
    factory = "factory with tech lab"
    mixed = calculate(units={"siege_tank": 6, "thor": 1}, ready_slots={factory: 2}).data
    assert mixed["queue_work_seconds"] == {factory: 235}
    assert mixed["queue_bounds"] == {factory: {"min_seconds": 128}}


@pytest.mark.parametrize("race,inputs,provided", [
    ("terran", {"buildings": {"supply_depot": 8, "command_center": 2, "orbital_command": 3}}, 90),
    ("protoss", {"buildings": {"pylon": 2, "nexus": 1}}, 29),
    ("zerg", {"buildings": {"hatchery": 1, "lair": 1, "hive": 1},
              "units": {"overlord": 2, "overseer": 1, "transport_overlord": 1}}, 20),
])
def test_capacity_gain_excludes_existing_supply_from_morphs(calculate, race, inputs, provided):
    data = calculate(race, **inputs).data
    assert data["added_supply_capacity"] == provided
    assert sum(item.get("added_supply_capacity", 0) for item in data["items"].values()) == provided


def test_capacity_uses_live_version_not_historical_opening(tmp_path):
    from sc2bench_env.catalog.knowledge import require_snapshot_match

    snapshot = require_snapshot_match(game_version="5.0.17.98745", base_build=98745,
                                      data_version="7360F2797C4A59583C27507DFCCC48C6")
    stage = InitializationStage(tmp_path, snapshot, "terran", tool_specs("terran"))
    args = {"buildings": {"supply_depot": 8, "command_center": 2, "orbital_command": 3}}
    data = stage.call_tool(ToolCall("calculate_production", args)).data
    assert 15 + data["added_supply_capacity"] == 109


def test_training_total_includes_restricted_work_but_research_is_independent(calculate):
    lab = "barracks with tech lab"
    batch = {"units": {"marine": 2, "marauder": 4}, "research": {"stimpack": 1}}
    data = calculate(**batch, ready_slots={"barracks": 2, lab: 1, "barracks_techlab": 1},
                     window_seconds=60).data
    assert data["queue_work_seconds"] == {"barracks": 36, lab: 84, "barracks_techlab": 100}
    assert data["queue_bounds"] == {
        "barracks": {"min_seconds": 60, "min_deficit_seconds": 0},
        lab: {"min_seconds": 84, "min_deficit_seconds": 24},
        "barracks_techlab": {"min_seconds": 100, "min_deficit_seconds": 40},
    }
    single = calculate(**batch, ready_slots={"barracks": 1, lab: 1}).data
    assert single["queue_bounds"]["barracks"]["min_seconds"] == 120


@pytest.mark.parametrize("race,units,producer,seconds", [
    ("zerg", {"queen": 3, "zergling": 5, "ravager": 2}, "hatchery", 72),
    ("protoss", {"probe": 3, "stalker": 5, "archon": 2}, "nexus", 24),
])
def test_only_queue_jobs_use_supplied_slots(calculate, race, units, producer, seconds):
    data = calculate(race, units=units, ready_slots={producer: 2}).data
    assert data["queue_bounds"] == {producer: {"min_seconds": seconds}}
    assert set(data["queue_work_seconds"]) == {producer}


def test_time_window_without_supplied_slots_and_base_factory_key(calculate):
    # A single batch can include both general and Tech Lab training.
    batch = dict(units={"marine": 8, "marauder": 4, "siege_tank": 2, "medivac": 1},
                 research={"stimpack": 1, "combat_shield": 1}, window_seconds=300)
    first = calculate(**batch)
    assert first.status == "ok"
    assert first.data["queue_bounds"]["factory with tech lab"]["min_slots"] == 1
    second = calculate(**batch, ready_slots={"barracks": 2, "barracks_techlab": 1, "factory": 1, "starport": 1})
    assert second.status == "ok"
    assert second.data["queue_bounds"]["factory"]["min_seconds"] == 64
    assert second.data["queue_bounds"]["factory with tech lab"] == {"min_slots": 1}
    assert second.data["queue_bounds"]["barracks with tech lab"] == {"min_slots": 1}
    assert second.data["minerals"] == first.data["minerals"]
    assert second.data["gas"] == first.data["gas"]


def test_window_cannot_split_a_job_or_a_shared_research_queue(calculate):
    batch = dict(units={"marauder": 6}, window_seconds=120)
    label = "barracks with tech lab"
    assert calculate(**batch).data["queue_bounds"][label]["min_slots"] == 2
    short = calculate(units={"marauder": 1}, window_seconds=20)
    assert short.data["queue_bounds"][label] == {"single_job_exceeds_window_by_seconds": 1}
    research = {f"infantry_{kind}_{level}": 1 for kind in ("weapons", "armor") for level in (1, 2, 3)}
    full = calculate(research=research, ready_slots={"engineering_bay": 1}, window_seconds=510)
    assert full.data["queue_bounds"]["engineering_bay"] == {"min_seconds": 814, "min_deficit_seconds": 304}


def test_extra_idle_slots_do_not_discard_valid_costs_or_claim_capacity(calculate):
    result = calculate(units={"siege_tank": 2}, research={"infantry_weapons_1": 1},
                       ready_slots={"factory with tech lab": 1, "barracks_techlab": 1}, window_seconds=100)
    assert result.status == "ok"
    assert result.data["unmatched_slot_labels"] == ["barracks_techlab"]
    assert result.data["queue_bounds"]["factory with tech lab"]["min_seconds"] == 64
    assert result.data["queue_bounds"]["engineering_bay"] == {"single_job_exceeds_window_by_seconds": 14}


@pytest.mark.parametrize("options", [
    {"window_seconds": 0}, {"ready_slots": {}}, {"ready_slots": {"barracks": 0}},
    {"ready_slots": {"barracks": True}}, {"ready_slots": {"barracks": 1.5}},
    {"ready_slots": {"barracks_reactor": 1}},
    {"ready_slots": {"barracks": 1, "barracks with tech lab": 2}},
    {"ready_slots": {"barracks": 1}, "window_seconds": -1},
])
def test_invalid_capacity_inputs_are_rejected(calculate, options):
    result = calculate(units={"marine": 1, "marauder": 1}, **options)
    assert result.status == "rejected"


def test_calculator_recognizes_platform_spellings_and_suggests_unknown_research(calculate):
    result = calculate(units={"Siege Tank": 1}, research={"stim_pack": 1})
    assert set(result.data["items"]) == {"siege_tank", "stimpack"}
    assert calculate(units={"siege_tank": 1, "Siege Tank": 2}).status == "rejected"
    unknown = calculate(research={"infantry_weapons_level_1": 1})
    assert unknown.status == "rejected"
    assert "infantry_weapons_1" in unknown.data["error"]["message"]
