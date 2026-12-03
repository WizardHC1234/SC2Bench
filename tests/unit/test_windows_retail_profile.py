"""Current Windows data and historical patch data remain independently usable."""
import json
from pathlib import Path

from sc2bench_env.catalog.knowledge import (
    _runtime_stats, bound_snapshot, game_data, require_snapshot_match,
)
from sc2bench_env.runtime.query_tools import query_unit_data


def test_current_windows_profile_has_matching_stats_for_all_races():
    snapshot = bound_snapshot()
    assert snapshot["profile_id"] == "windows-retail-5.0.17"
    assert snapshot["manifest"]["game_version"] == "5.0.17.98745"
    matched = require_snapshot_match(
        game_version="5.0.17.98745",
        data_version="7360F2797C4A59583C27507DFCCC48C6",
        base_build=98745,
    )
    assert matched["folder"] == snapshot["folder"]
    assert _runtime_stats()["game_version"] == "5.0.17.98745"
    for race, unit, health in (
        ("terran", "marine", 45),
        ("protoss", "stalker", 80),
        ("zerg", "queen", 175),
    ):
        assert query_unit_data([unit], race=race)["results"][0]["health"] == health


def test_runtime_stats_cache_follows_the_bound_version(windows_5016_snapshot):
    assert _runtime_stats()["game_version"] == "5.0.16.97563"
    retail = require_snapshot_match(
        game_version="5.0.17.98745",
        data_version="7360F2797C4A59583C27507DFCCC48C6",
        base_build=98745,
    )
    with game_data(retail):
        assert _runtime_stats()["game_version"] == "5.0.17.98745"
    assert _runtime_stats()["game_version"] == "5.0.16.97563"


def test_snapshot_refresh_preserves_curated_observable_aliases():
    from scripts.extract_sc2_snapshot import _aliases

    before = json.loads(Path("data/sc2/common/aliases.json").read_text(encoding="utf-8"))
    refreshed = _aliases()
    for race, proto in (
        ("protoss", "INTERCEPTOR"),
        ("zerg", "BROODLING"),
        ("zerg", "CREEPTUMOR"),
        ("zerg", "LOCUSTMPFLYING"),
    ):
        assert refreshed["units"][race][proto] == before["units"][race][proto]
