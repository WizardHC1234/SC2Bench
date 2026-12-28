"""Snapshot-backed knowledge: client numbers, static tech paths, fail closed."""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("windows_5016_snapshot")

from sc2bench_env.catalog.knowledge import game_data, list_manifests, record_fields, require_snapshot_match
from sc2bench_env.catalog.registry import get_catalog, get_target
from sc2bench_env.adapters.llm.tool_results import render_tool_result
from sc2bench_env.runtime.query_tools import (
    query_building_data, query_prerequisite_path, query_race_data,
    query_research_data, query_unit_data,
)


def test_advanced_ballistics_uses_the_runtime_research_facility(windows_5016_snapshot):
    from sc2bench_env.catalog.knowledge import game_data

    linux = require_snapshot_match(
        game_version="4.10.0.75689", data_version="B89B5D6FA7CBF6452E721311BFBC6CB2",
        base_build=75689,
    )
    with game_data(linux):
        spec = get_target("advanced_ballistics")
        row = query_research_data(["advanced_ballistics"], race="terran")["results"][0]
        path = query_prerequisite_path("advanced_ballistics", race="terran")["path"]
        assert row["facility"] == spec.produced_at == "starport_techlab"
        assert set(row["prerequisites"]) == {"starport_techlab", "fusion_core"}
        assert set(row["prerequisites"]).issubset(path[:-1])
    assert get_target("advanced_ballistics").produced_at == "fusion_core"


@pytest.mark.parametrize("version, data_version, supply", [
    ("4.10.0.75689", "B89B5D6FA7CBF6452E721311BFBC6CB2", 6),
    ("5.0.16.97563", "F364D7C8BB1A0444ABC9BEE547B3FBB3", 4),
    ("5.0.17.98745", "7360F2797C4A59583C27507DFCCC48C6", 6),
])
def test_race_descriptions_agree_with_versioned_tool_results(version, data_version, supply):
    from sc2bench_env.catalog.knowledge import game_data
    from sc2bench_env.catalog.registry import render_action_catalog, render_system_prompt
    from sc2bench_env.interface.tools import tool_specs

    snapshot = require_snapshot_match(game_version=version, data_version=data_version,
                                      base_build=int(version.split(".")[-1]))
    with game_data(snapshot):
        halls = query_building_data(["hatchery", "lair", "hive"], race="zerg")
        assert [row["food_provided"] for row in halls["results"]] == [supply] * 3
        text = render_tool_result("query_building_data", halls)
        assert f"Supply provided when complete: {supply}" in text
        assert "4 supply" not in text and "6 supply" not in text
        archon = render_tool_result("query_unit_data", query_unit_data(["archon"], race="protoss"))
        assert "8.57 seconds" in archon and "group_0" in archon
        assert "build_time" not in archon and "1766" not in archon
        gateway, warp = query_building_data(["gateway", "warpgate"], race="protoss")["results"]
        research = query_research_data(["warp_gate"], race="protoss")["results"][0]
        assert warp["morph_from"] == "gateway"
        for text in (render_system_prompt(race="protoss"), render_action_catalog(race="protoss"),
                     gateway["description"], research["description"]):
            assert "convert" in text and "automatically" in text
            assert "does not morph" not in text and "Gateway conversions and chrono_boost require" not in text
        build = next(tool for tool in tool_specs("protoss") if tool.name == "build")
        for text in (build.description, warp["description"]):
            assert "one additional conversion" in text and "completed idle Gateway" in text
        for form in ("overseer", "transport_overlord"):
            text = render_tool_result("query_unit_data", query_unit_data([form], race="zerg"))
            assert "Morphs from: overlord" in text
            assert "Supply provided by completed form: 8; net cap change: 0" in text
        larvae = render_tool_result("query_unit_data", query_unit_data(["zergling", "roach"], race="zerg"))
        assert larvae.count("Hatches from: larva") == 2
        assert "Produced at: hatchery" not in larvae
        for race, unit, producers, extra in (
            ("terran", "scv", "command_center or orbital_command or planetary_fortress", None),
            ("protoss", "stalker", "gateway or warpgate", "cybernetics_core"),
            ("zerg", "queen", "hatchery or lair or hive", "spawning_pool"),
        ):
            result = query_unit_data([unit], race=race)
            text = render_tool_result("query_unit_data", result)
            assert f"Produced at: {producers}" in text
            assert "Prerequisites: " not in text
            if extra:
                assert f"Also requires: {extra}" in text
            assert result["results"][0]["produced_at"] == producers.split()[0]


@pytest.mark.parametrize("manifest", list_manifests(), ids=lambda row: row["game_version"])
def test_lurker_range_requires_a_supported_lurker_den_upgrade(manifest):
    from sc2bench_env.catalog.registry import known_target_names
    from sc2bench_env.interface.actions import ActionValidationError, parse_game_action
    from sc2bench_env.runtime.observation_builder import available_targets

    snapshot = require_snapshot_match(**{k: manifest[k] for k in ("game_version", "data_version", "base_build")})
    supported = manifest["game_version"] != "4.10.0.75689"
    request = {"name": "research", "arguments": {"target": "lurker_range"}}
    with game_data(snapshot):
        buildings = {name: {"completed": 1} for name in ("lurker_den", "hive")}
        targets = available_targets(race="zerg", building=buildings)["research"]
        research = known_target_names("research", race="zerg")
        assert "grooved_spines" in research
        assert ("lurker_range" in research) == supported
        assert ("lurker_range" in targets) == supported
        assert ("lurker_range" in query_race_data("zerg")["research"]) == supported
        den = query_building_data(["lurker_den"], race="zerg")["results"][0]
        assert ("lurker_range" in den.get("unlocks", {}).get("research", {})) == supported
        row = query_research_data(["lurker_range"], race="zerg")["results"][0]
        path = query_prerequisite_path("lurker_range", race="zerg")
        if supported:
            assert row["availability"] == "controllable"
            assert path["steps"][-1]["target"] == "lurker_range"
            assert parse_game_action(request, race="zerg").target == "lurker_range"
        else:
            assert row["availability"] == "unavailable"
            assert path["error"] == "unavailable"
            with pytest.raises(ActionValidationError):
                parse_game_action(request, race="zerg")


def test_linux_profile_uses_its_extracted_snapshot():
    profile = json.loads(Path("data/sc2/profiles/linux_official.json").read_text(encoding="utf-8"))
    assert profile["status"] == "extracted"
    assert profile["snapshot_dir"] == "4.10.0.75689_B89B5D6FA7CBF6452E721311BFBC6CB2"
    assert profile["expected_base_build"] == 75689


def test_live_snapshot_stays_on_the_calling_context():
    from sc2bench_env.catalog.knowledge import bound_snapshot, game_data

    windows = bound_snapshot()
    linux = require_snapshot_match(
        game_version="4.10.0.75689",
        data_version="B89B5D6FA7CBF6452E721311BFBC6CB2",
        base_build=75689,
    )
    assert linux["manifest"]["game_version"] == "4.10.0.75689"
    with game_data(linux):
        assert bound_snapshot()["manifest"]["game_version"] == "4.10.0.75689"
        assert bound_snapshot()["profile_id"] == "linux-official-4.10.0"
    assert bound_snapshot()["manifest"]["game_version"] == windows["manifest"]["game_version"]


def test_bound_snapshot_is_recorded_and_a_mismatch_is_refused():
    fields = record_fields()
    assert fields["knowledge_game_version"] == "5.0.16.97563"
    assert fields["knowledge_data_version"]
    assert fields["knowledge_snapshot_hash"]
    with pytest.raises(RuntimeError, match="no knowledge snapshot"):
        require_snapshot_match(game_version="4.10.0.0", data_version="missing", base_build=1)


def test_building_unlocks_separate_host_requirements_from_additional_tech():
    result = query_building_data(["Barracks", "barracks_techlab", "barracks_reactor", "invalid_name"])
    host, lab, reactor, unknown = result["results"]
    assert host["unlocks"]["units"]["marauder"] == ["barracks_techlab"]
    assert lab["unlocks"]["units"] == {"marauder": [], "ghost": ["ghost_academy"]}
    assert set(lab["unlocks"]["research"]) == {"stimpack", "combat_shield", "concussive_shells"}
    assert "unlocks" not in reactor and "unlocks" not in unknown
    text = render_tool_result("query_building_data", {"results": [lab]})
    assert "ghost (also requires ghost_academy)" in text
    assert "Unlocks research: stimpack, combat_shield, concussive_shells" in text


def test_building_unlocks_follow_race_dependencies_and_available_research(monkeypatch):
    from sc2bench_env.catalog import knowledge

    core = query_building_data(["cybernetics_core"], race="protoss")["results"][0]
    assert core["unlocks"]["units"]["stalker"] == ["gateway"]
    assert core["unlocks"]["research"]["warp_gate"] == []
    hatch, pool = query_building_data(["hatchery", "spawning_pool"], race="zerg")["results"]
    assert "zergling" not in hatch["unlocks"]["units"]
    assert pool["unlocks"]["units"]["zergling"] == []
    assert pool["unlocks"]["research"]["adrenal_glands"] == ["hive"]
    original = knowledge.upgrade_row
    monkeypatch.setattr(knowledge, "upgrade_row", lambda race, name: (
        None if name == "stimpack" else original(race, name)
    ))
    lab = query_building_data(["barracks_techlab"])["results"][0]
    assert "stimpack" not in lab["unlocks"]["research"]


def test_unit_query_includes_client_combat_and_unknown_proto_gaps():
    marine = query_unit_data(["marine"], race="terran")["results"][0]
    assert marine["health"] == 45.0
    assert marine["shields"] == "none"
    assert marine["energy_max"] == "none"
    assert marine["can_attack"] == "ground_and_air"
    assert marine["forms"][0]["movement_layer"] == "ground"
    assert "damage" in marine["forms"][0]["weapons"][0]
    text = render_tool_result("query_unit_data", {"results": [marine]})
    assert "Health: 45" in text
    assert "Shields: none" in text
    assert "Energy max: none" in text
    assert "Data gaps:" not in text
    assert "name unknown" not in text
    assert "base_dps" in text
    zergling = query_unit_data(["zergling"], race="zerg")["results"][0]
    assert zergling["supply"] == 1
    assert zergling["client_food_required"] == 0.5


def test_text_results_expose_supply_and_keep_research_fields_semantic():
    depot = query_building_data(["supply_depot"], race="terran")["results"][0]
    assert depot["food_provided"] == 8
    depot_text = render_tool_result("query_building_data", {"results": [depot]})
    assert "Supply provided when complete: 8" in depot_text

    stimpack = query_research_data(["stimpack"], race="terran")["results"][0]
    research_text = render_tool_result("query_research_data", {"results": [stimpack]})
    assert "Effect:" in research_text
    assert "Health:" not in research_text
    assert "Can attack:" not in research_text


@pytest.mark.parametrize("manifest", list_manifests(), ids=lambda m: m["game_version"])
def test_attack_targets_across_client_versions(manifest):
    snapshot = require_snapshot_match(**{
        key: manifest[key] for key in ("game_version", "data_version", "base_build")
    })
    expected = {
        "terran": {
            "battlecruiser": "ground_and_air", "widow_mine": "varies_by_form",
            "siege_tank": "ground", "viking": "varies_by_form", "medivac": "none",
        },
        "protoss": {
            "carrier": "ground_and_air", "oracle": "ground", "disruptor": "ground",
            "sentry": "ground_and_air", "void_ray": "ground_and_air", "observer": "none",
        },
        "zerg": {
            "baneling": "varies_by_form", "swarm_host": "ground", "overlord": "none",
        },
    }
    with game_data(snapshot):
        for race, targets in expected.items():
            rows = query_unit_data(list(targets), race=race)["results"]
            assert {row["name"]: row["can_attack"] for row in rows} == targets
            for row in rows:
                for form in row["forms"]:
                    if form["can_attack"] != "none":
                        assert "none" not in form["weapons"]
        mine, tank, cruiser = query_unit_data(
            ["widow_mine", "siege_tank", "battlecruiser"], race="terran"
        )["results"]
        assert {f["proto_name"]: f["can_attack"] for f in mine["forms"]} == {
            "WidowMine": "none", "WidowMineBurrowed": "ground_and_air",
        }
        assert all(f["can_attack"] == "ground" for f in tank["forms"])
        assert all("damage" in f["weapons"][0] for f in tank["forms"])
        cruiser_text = render_tool_result("query_unit_data", {"results": [cruiser]})
        assert "Can attack: ground_and_air" in cruiser_text
        assert "Weapon: none" not in cruiser_text
        assert "Damage stats unavailable" in cruiser_text
        text = render_tool_result("query_unit_data", query_unit_data(["oracle", "carrier"], race="protoss"))
        assert "Pulsar Beam" in text and "Interceptors" in text
        for name in ("sentry", "void_ray"):
            row = query_unit_data([name], race="protoss")["results"][0]
            form = row["forms"][0]
            raw = snapshot["by_id"][form["unit_id"]]
            assert bool(form["weapons"]) == bool(raw["weapons"])


@pytest.mark.parametrize("race,target", [
    ("terran", "orbital_command"), ("terran", "planetary_fortress"),
    ("protoss", "warpgate"), ("zerg", "lair"), ("zerg", "hive"),
])
def test_building_morph_supply_is_labeled_as_the_completed_form(race, target):
    row = query_building_data([target], race=race)["results"][0]
    text = render_tool_result("query_building_data", {"results": [row]})
    assert "Supply provided by completed form:" in text
    assert "Supply provided when complete:" not in text
    assert f"Morphs from: {row.get('morph_from') or row['builder']}" in text


def test_runtime_vitals_come_from_the_same_client_version():
    stalker = query_unit_data(["stalker"], race="protoss")["results"][0]
    assert stalker["health"] == 80.0
    assert stalker["shields"] == 80.0
    assert stalker["energy_max"] == "none"
    queen = query_unit_data(["queen"], race="zerg")["results"][0]
    assert queen["health"] == 175.0
    assert queen["energy_max"] == 200.0
    assert queen["shields"] == "none"
    medivac = query_unit_data(["medivac"], race="terran")["results"][0]
    assert medivac["health"] == 150.0
    assert medivac["energy_max"] == 200.0
    turret = query_building_data(["missile_turret"], race="terran")["results"][0]
    assert turret["health"] == 250.0
    assert turret["shields"] == "none"
    center = query_building_data(["command_center"], race="terran")["results"][0]
    assert center["health"] == 1500.0
    assert center["food_provided"] == 13
    nexus = query_building_data(["nexus"], race="protoss")["results"][0]
    assert nexus["food_provided"] == 13
    tumor = query_building_data(["creep_tumor"], race="zerg")["results"][0]
    assert tumor["health"] == "unknown"
    reactor = query_building_data(["starport_reactor"], race="terran")["results"][0]
    assert reactor["health"] == "unknown"


def test_roach_text_distinguishes_platform_control_from_snapshot_gaps():
    roach = query_unit_data(["roach"], race="zerg")["results"][0]
    assert roach["roles"] == ["combat"]
    burrowed = next(form for form in roach["forms"] if form["proto_name"] == "RoachBurrowed")
    assert burrowed["movement_layer"] == "ground"
    assert "backend may burrow" in roach["form_note"]
    text = render_tool_result("query_unit_data", {"results": [roach]})
    assert "Supply provided when complete: none" in text
    assert text.count("backend may burrow") == 1


def test_observable_names_stay_inside_their_race():
    terran = query_race_data("terran")
    protoss = query_race_data("protoss")
    assert "mule" in terran["observable_only"]["units"]
    assert "archon" not in terran["observable_only"]["units"]
    assert "archon" not in protoss["observable_only"]["units"]
    assert "archon" in protoss["units"]
    wrong = query_unit_data(["mule"], race="zerg")["results"][0]
    assert wrong["error"] == "unknown_target"


def test_observable_alias_is_queryable_and_unknown_names_suggest_candidates():
    mule = query_unit_data(["mule"], race="terran")["results"][0]
    assert mule["availability"] == "observable_only"
    assert mule["name"] == "mule"
    missing = query_unit_data(["marne"], race="terran")["results"][0]
    assert missing["error"] == "unknown_target"
    assert "marine" in missing["candidates"]
    race = query_race_data("terran")
    assert "mule" in race["observable_only"]["units"]
    assert "marine" in race["units"]


def test_prerequisite_path_is_a_static_table_for_every_controllable_target():
    for race in ("terran", "protoss", "zerg"):
        for spec in get_catalog(race=race).targets:
            if spec.action not in {"train", "build", "research", "morph_townhall"}:
                continue
            result = query_prerequisite_path(spec.name, race=race)
            assert result["static_dependency_path"] is True
            assert result["steps"][-1]["target"] == spec.name
            assert "minerals" in result["steps"][-1]
    tank = query_prerequisite_path("siege_tank", race="terran")
    text = render_tool_result("query_prerequisite_path", tank)
    assert "Static dependency path, not a match build order." in text
    assert "Step | Type | Target | Minerals | Gas | Time | Requires" in text
    typo = query_prerequisite_path("stimpak", race="terran")
    assert "stimpack" in typo["candidates"]
    assert "Close candidates: stimpack" in render_tool_result("query_prerequisite_path", typo)


def test_race_catalog_text_includes_platform_abilities():
    result = query_race_data("terran")
    text = render_tool_result("query_race_data", result)
    assert "Platform abilities:" in text
    assert "scan" in text and "call_mule" in text


def test_client_button_costs_override_stale_catalog_literals():
    assert get_target("queen", race="zerg").minerals == 175
    assert get_target("ultralisk", race="zerg").minerals == 275
    assert get_target("greater_spire", race="zerg").minerals == 100
    assert get_target("greater_spire", race="zerg").vespene == 150
    assert get_target("spire", race="zerg").minerals == 150
    assert get_target("spire", race="zerg").vespene == 150
    assert get_target("barracks_techlab").minerals == 50
    assert get_target("barracks_techlab").vespene == 25
