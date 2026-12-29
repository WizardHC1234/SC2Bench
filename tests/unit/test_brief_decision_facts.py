from copy import deepcopy

import pytest

from sc2bench_env.backends.sharpy.zones import ZoneRegistry
from sc2bench_env.interface.observations import (
    Observation, agent_observation_view, render_brief_observation_text,
)


def test_production_backlog_and_queen_availability_are_distinct_in_brief():
    obs = Observation()
    obs.game.race = "zerg"
    obs.own_forces.army = {"hydralisk": 2, "queen": 2}
    obs.own_forces.free = {"hydralisk": 1, "queen": 2}
    obs.combat = {"group_0": {"alive": obs.own_forces.free, "target": "zone_1"}}
    obs.training = {"hydralisk": {"in_production": 2, "waiting_to_produce": 44}}
    obs.production_priority = [
        dict(action="train", target="hydralisk", remaining=46, in_production=2,
             waiting_to_produce=44, cancellable_count=44, state="in_production")
    ]
    obs.abilities = {"inject_ready": 1, "inject_queens": 1, "inject_pending": 1, "inject_targets": 1}
    text = render_brief_observation_text(agent_observation_view(obs).to_dict())
    assert "Unit totals" not in text
    assert "1. train hydralisk x46 | In production: 2 | Unstarted: 44" in text
    assert "Available for deployment: hydralisk 1\n  Defense only: queen 2" in text
    assert "Unconfirmed inject casts: 1" in text and "Inject ready:" not in text


@pytest.mark.parametrize("race,key,threshold", [
    ("terran", "orbital_energies", 50),
    ("protoss", "nexus_energies", 50),
    ("zerg", "queen_energies", 25),
])
def test_energy_display_never_rounds_up_to_a_cast(race, key, threshold):
    from sc2bench_env.interface.observation_text import brief_ability_lines, section
    data = {key: [threshold - 0.001, threshold, threshold * 2 - 0.015625]}
    expected = f"{threshold - 0.1}, {threshold}, {2 * threshold - 0.1}"
    assert expected in brief_ability_lines(data, race)[0]
    assert expected in section("abilities", data, race=race)[0]


@pytest.mark.parametrize("worker", ["scv", "probe", "drone"])
def test_gas_worker_identity_survives_a_hidden_frame_but_only_native_death_counts(worker):
    reg = ZoneRegistry()
    reg.observe_units({1: worker, 2: worker}, set(), {}, gas_workers={1})
    reg.observe_units({}, set(), {}, hidden_workers=1)
    assert not reg.army_losses
    reg.observe_units({}, {1, 2}, {})
    reg.observe_units({}, {1, 2}, {})
    assert reg.army_losses == {worker: 1}


def test_interval_tracks_deaths_and_new_mules_without_inferring_from_absences():
    reg = ZoneRegistry()
    reg.observe_units({1: "marine", 2: "siege_tank"}, set(), {10: "zone_1"})
    reg.begin_interval()
    reg.observe_units({2: "siege_tank"}, {999}, {10: "zone_0"})
    assert not reg.army_losses and not reg.mule_arrivals
    saved = deepcopy(reg)
    for _ in range(2):
        reg.observe_units({}, {2, 999}, {10: "zone_0", 11: "zone_1"})
    assert reg.army_losses == {"siege_tank": 1}
    assert reg.mule_arrivals == {"zone_1": 1}
    assert not saved.army_losses and not saved.mule_arrivals
    reg.begin_interval()
    reg.observe_units({}, set(), {11: "zone_0"})
    assert not reg.army_losses and not reg.mule_arrivals


@pytest.mark.parametrize("race,facility,label", [
    ("terran", "command_center", "town_halls"),
    ("protoss", "warpgate", "warpgate"),
    ("zerg", "hatchery", "queen_training"),
])
def test_public_slots_preserve_zero_without_exposing_queues(race, facility, label):
    obs = Observation()
    obs.game.race = race
    obs.production = [{"facility": facility, "free_slots": 0, "capacity": 2, "queue_capacity": 10}]
    if race == "zerg":
        obs.production.extend([{"facility": "larva", "free_slots": 0, "capacity": 0},
                               {"facility": "ravager_source", "free_slots": 3, "capacity": 3}])
    public = agent_observation_view(obs)
    text = render_brief_observation_text(public.to_dict())
    assert f"{label} 0/2" in text
    assert "queue_capacity" not in public.production[0]
    if race == "zerg":
        assert "Larva available: 0" in text and "ravager_source" not in text


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_known_enemy_spawn_persists_in_fog_and_worker_losses_are_reported(race, worker):
    obs = Observation()
    obs.game.race = race
    obs.game.game_time_seconds = 0
    obs.zone_state = [{"zone_id": "zone_9", "zone_role": "enemy_main", "known_owner": "unconfirmed",
                       "vision_state": "fogged"},
                      {"zone_id": "zone_7", "zone_role": "enemy_natural", "known_owner": "unconfirmed"}]
    marker = "zone_9 (enemy_main): owner unconfirmed; center fogged"
    initial = render_brief_observation_text(agent_observation_view(obs).to_dict())
    assert marker in initial
    assert "zone_7" not in initial
    obs.game.game_time_seconds = 20
    assert marker in render_brief_observation_text(agent_observation_view(obs).to_dict())
    obs.zone_state[0]["zone_role"] = "other_expansion"
    assert "zone_9" not in render_brief_observation_text(agent_observation_view(obs).to_dict())
    obs.zone_state[0]["zone_role"] = "enemy_main"
    obs.game.game_time_seconds = 30
    obs.own_forces.losses = {worker: 2}
    current = render_brief_observation_text(agent_observation_view(obs).to_dict())
    assert current.count(marker) == 1 and "enemy_natural" not in current
    assert "owned by enemy" not in current and "visible enemy buildings" not in current
    assert f"Own losses since last decision: {worker} 2" in current


def test_brief_separates_new_losses_arrivals_and_construction():
    obs = Observation()
    obs.own_forces.losses = {"marine": 2}
    obs.own_forces.mule_arrivals = {"zone_1": 1}
    obs.recent_events = [{"type": "call_mule", "event_id": 8, "target": ""}]
    obs.research = {"stimpack": "in_progress"}
    obs.building = {"factory": {"completed": 1}, "barracks": {"completed": 1, "under_construction": 1}}
    obs.zone_state = [{"zone_id": "zone_1", "known_owner": "self", "own_contents": {
        "units": {}, "buildings": {"factory": 1, "barracks": 2}}}]
    text = render_brief_observation_text(obs.to_dict(), previous={"game": {"game_time_seconds": 439}})
    assert "Own losses since 07:19: marine 2" in text
    assert "zone_1: factory 1" in text and text.count("factory 1") == 1
    assert "barracks: ready 1; under construction 1" in text
    assert "MULE arrivals by zone: zone_1 1" in text and "Target:" not in text
    assert text.count("stimpack") == 1 and "Research in progress: stimpack" in text
