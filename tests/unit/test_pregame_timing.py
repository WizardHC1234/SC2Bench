"""Cumulative lower bounds against the active game snapshot."""
import pytest

from agents.react_agent.initialization.timing import production_issues, research_issues, timing_issues
from agents.react_agent.initialization.milestones import Milestone
from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match


_START = {"workers": 12, "bases": 1, "gas": 0}


def issues_at(seconds, economy, production, units, *, opening=None):
    current = Milestone(seconds, production=production, units=units, **economy)
    return timing_issues(current, opening=opening)


def _research_row(seconds, bays, *upgrades):
    buildings = {"engineering_bay": bays, "armory": 1} if bays else {}
    return Milestone(seconds, production={**buildings, **dict.fromkeys(upgrades, 1)}, units={}, **_START)


def test_intermediate_row_cannot_reset_serial_research_time(windows_5016_snapshot):
    first = ("infantry_weapons_1", "infantry_armor_1")
    both = (*first, "infantry_weapons_2", "infantry_armor_2")
    rows = [_research_row(360, 1), _research_row(480, 1, *first), _research_row(630, 1, *both)]
    # Each adjacent pair can fit if one job was already in progress, but one
    # Bay cannot finish the whole sequence within the surrounding 270 seconds.
    assert not research_issues(rows[:2])
    assert not research_issues(rows[1:])
    assert research_issues(rows) == ["10:30: engineering_bay research cannot finish before 12:04."]
    assert not research_issues([*rows[:2], _research_row(630, 2, *both)])
    assert not research_issues([*rows[:2], _research_row(800, 1, *both)])


def test_inflight_research_credit_uses_only_prior_ready_facilities(windows_5016_snapshot):
    one = _research_row(480, 1, "infantry_weapons_1")
    assert not research_issues([_research_row(479, 1), one])
    assert research_issues([_research_row(479, 0), one])
    two = _research_row(480, 2, "infantry_weapons_1", "infantry_armor_1")
    assert not research_issues([_research_row(479, 2), two])
    assert research_issues([_research_row(479, 1), two])
    assert not research_issues([_research_row(360, 0), two])


def test_research_on_different_producers_can_overlap(windows_5016_snapshot):
    row = _research_row(480, 1, "infantry_armor_1")
    row.production.update(barracks_techlab=1, stimpack=1)
    assert not research_issues([_research_row(360, 0), row])


def _tanks(seconds, count, labs=1):
    facilities = {"factory": 2, "factory_techlab": labs, "factory_reactor": 2 - labs}
    return Milestone(seconds, production=facilities, units={"siege_tank": count}, **_START)


def test_intermediate_row_cannot_refresh_inflight_tank_credit(windows_5016_snapshot):
    rows = [_tanks(380, 4), _tanks(420, 6), _tanks(460, 8)]
    assert not production_issues(rows[:2])
    assert not production_issues(rows[1:])
    assert production_issues(rows) == ["7:40: factory with tech lab queue cannot finish before 7:56."]
    assert not production_issues([*rows[:2], _tanks(476, 8)])
    assert not production_issues([*rows[:2], _tanks(460, 8, labs=2)])


def test_new_tech_labs_cannot_have_inflight_tanks(windows_5016_snapshot):
    earlier = _tanks(400, 0, labs=0)
    assert production_issues([earlier, _tanks(401, 1)])
    assert production_issues([_tanks(400, 0), _tanks(401, 2, labs=2)])
    assert not production_issues([earlier, _tanks(433, 2, labs=2)])


def test_reactors_parallelize_basic_training_and_research_is_independent(windows_5016_snapshot):
    facilities = {"barracks": 2, "barracks_reactor": 1, "barracks_techlab": 1}
    before = Milestone(300, production=facilities, units={}, **_START)
    after = Milestone(322, production={**facilities, "stimpack": 1},
                      units={"marine": 4, "marauder": 2}, **_START)
    assert not production_issues([before, after])
    after.units["marine"] = 5
    assert production_issues([before, after]) == ["5:22: barracks queue cannot finish before 5:35."]


def test_morphing_army_or_townhall_cannot_create_extra_queue_work_or_slots(windows_5016_snapshot):
    before = Milestone(400, production={"factory": 1}, units={"hellion": 5}, **_START)
    after = Milestone(401, production={"factory": 1, "orbital_command": 1},
                      units={"hellbat": 5}, **_START)
    assert not production_issues([before, after])
    after.workers += 2
    assert production_issues([before, after]) == ["6:41: command_center queue cannot finish before 6:52."]
    assert before.units == {"hellion": 5} and after.units == {"hellbat": 5}


@pytest.mark.parametrize("bays, earliest", [(1, 839), (2, 450)])
def test_research_needs_queue_time_and_prior_levels(windows_5016_snapshot, bays, earliest):
    # One Bay needs 25s to build and 814s for all six upgrades. Two Bays
    # still wait for the Armory before starting level 2 in parallel.
    production = {"engineering_bay": bays, "armory": 1, **{
        f"infantry_{kind}_{level}": 1 for kind in ("weapons", "armor") for level in (1, 2, 3)
    }}
    issues = issues_at(earliest - 1, _START, production, {})
    assert len(issues) == 1 and "engineering_bay" in issues[0]
    assert not issues_at(earliest, _START, production, {})


def test_factory_reactor_cannot_share_tank_work(windows_5016_snapshot):
    production = {"supply_depot": 1, "barracks": 1, "factory": 2, "factory_techlab": 1, "factory_reactor": 1}
    units = {"siege_tank": 12}
    issues = issues_at(513, _START, production, units)
    assert issues == ["factory with tech lab queue cannot finish before 8:34."]
    assert not issues_at(514, _START, production, units)
    production.pop("factory_reactor")
    production["factory_techlab"] = 2
    assert not issues_at(322, _START, production, units)
    assert issues_at(322, _START, production, {"siege_tank": 13})


def test_addon_construction_blocks_training_but_research_runs_in_parallel(windows_5016_snapshot):
    reactor = {"supply_depot": 1, "barracks": 1, "barracks_reactor": 1}
    assert issues_at(160, _START, reactor, {"marine": 8})
    assert not issues_at(175, _START, reactor, {"marine": 8})
    lab = {"supply_depot": 1, "barracks": 1, "barracks_techlab": 1, "stimpack": 1}
    assert not issues_at(200, _START, lab, {"marauder": 5})
    assert issues_at(200, _START, {**lab, "combat_shield": 1}, {"marauder": 5})
    assert issues_at(200, _START, lab, {"marauder": 5, "marine": 1})


def test_bound_reads_the_current_snapshot_and_avoids_per_job_rounding(windows_5016_snapshot):
    lab = {"supply_depot": 1, "barracks": 1, "barracks_techlab": 1, "stimpack": 1}
    historical = require_snapshot_match(game_version="4.10.0.75689", base_build=75689,
                                        data_version="B89B5D6FA7CBF6452E721311BFBC6CB2")
    with game_data(historical):
        assert issues_at(200, _START, lab, {})
    assert not issues_at(200, _START, lab, {})
    # A Marine takes 17.8571s, displayed as 18s in the action catalog.
    assert not issues_at(425, _START, {"supply_depot": 1, "barracks": 1}, {"marine": 20})


def test_base_training_excludes_expansion_and_morph_time(windows_5016_snapshot):
    two = dict(_START, workers=25, bases=2)
    assert issues_at(100, two, {}, {})
    assert not issues_at(120, two, {}, {})
    one = dict(two, bases=1)
    assert not issues_at(160, one, {}, {})
    assert issues_at(160, one, {"supply_depot": 1, "barracks": 1, "orbital_command": 1}, {})


@pytest.mark.parametrize("opening", [{"economy": {"worker_count": 8}}, {"workers": {"scv": 8}}])
def test_public_worker_count_replaces_the_standard_opening(windows_5016_snapshot, opening):
    assert not issues_at(0, _START, {}, {})
    assert issues_at(47, _START, {}, {}, opening=opening)
    assert not issues_at(48, _START, {}, {}, opening=opening)


def test_credit_starting_bases_buildings_and_units(windows_5016_snapshot):
    opening = {"ready_buildings": {"command_center": 1, "orbital_command": 1, "refinery": 1, "barracks": 1},
               "army": {"marine": 2}}
    economy = dict(_START, bases=2, gas=1, workers=14)
    assert not issues_at(18, economy, {"orbital_command": 1, "barracks": 1},
                             {"marine": 3}, opening=opening)
