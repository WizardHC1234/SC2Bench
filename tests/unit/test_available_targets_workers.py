"""Available Targets distinguishes no living builders from missing unit data."""

import pytest

from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.runtime.observation_builder import (
    available_targets, build_observation, compact_observation,
)
from sc2bench_env.runtime.task_manager import TaskManager


@pytest.mark.parametrize("race,worker,base", [
    ("terran", "scv", "command_center"),
    ("protoss", "probe", "nexus"),
    ("zerg", "drone", "hatchery"),
])
def test_worker_construction_requires_confirmed_zero_to_hide(race, worker, base):
    def targets(units, **info):
        snapshot = BackendSnapshot(units=units, buildings={base: 1}, info=info)
        return build_observation(snapshot, TaskManager(race=race), EpisodeConfig(race=race)).available_targets

    empty = targets({}, supply_workers=0)
    assert empty["build"] == []
    assert worker in empty["train"]
    assert targets({worker: 0})["build"] == []
    assert base in targets({})["build"]  # Partial snapshot, no total.
    assert base in targets({}, supply_workers=1)["build"]  # Inside a gas structure.
    assert base in targets({worker: 0}, supply_workers=1)["build"]
    assert base in targets({worker: 1}, supply_workers=0)["build"]
    assert base in targets({worker: 1}, workers_other=1)["build"]
    for source in ({"units": {worker: 0}}, {"own_forces": {"workers": {worker: 0}}}):
        assert compact_observation({"game": {"race": race}, **source})["available_targets"]["build"] == []


def test_zero_drones_after_lair_loss_does_not_offer_rebuilding():
    # ZvZ 13:41. A surviving hydralisk den used to advertise another lurker den.
    buildings = {name: {"completed": 1} for name in ("extractor", "hydralisk_den", "lurker_den")}
    obs = {"game": {"race": "zerg"}, "building": buildings, "units": {"overlord": 5}}
    assert "hatchery" in compact_observation(obs)["available_targets"]["build"]
    obs["economy"] = {"worker_count": 0}
    targets = compact_observation(obs)["available_targets"]
    assert targets["build"] == []
    assert "grooved_spines" in targets["research"]


@pytest.mark.parametrize("race,structures,expected", [
    ("terran", ["command_center", "barracks"], {"barracks_techlab", "barracks_reactor"}),
    ("protoss", ["nexus", "gateway"], {"warpgate"}),
    ("zerg", ["hive", "spire", "baneling_nest"], {"greater_spire"}),
])
def test_zero_workers_preserves_addons_and_morphs(race, structures, expected):
    options = dict(race=race, building={s: {"completed": 1} for s in structures},
                   research={"warp_gate": "completed"} if race == "protoss" else {},
                   units={"zergling": 2} if race == "zerg" else {})
    empty = available_targets(**options, worker_count=0)
    assert set(empty["build"]) == expected
    baseline = available_targets(**options, worker_count=1)
    for category in ("train", "morph_townhall", "research"):
        assert empty[category] == baseline[category]
    if race == "zerg":
        assert "baneling" in empty["train"]
    if race == "terran":
        assert "orbital_command" in empty["morph_townhall"]
