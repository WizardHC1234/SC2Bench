"""Public observation regressions for mirrored match decision points."""
from copy import deepcopy

import pytest

from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.observation_text import brief_ability_lines, brief_change_lines
from sc2bench_env.interface.observations import (
    Observation, agent_observation_view, render_brief_observation_text, render_observation_text,
)
from sc2bench_env.runtime.observation_builder import build_observation
from sc2bench_env.runtime.task_manager import TaskManager


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_public_economy_separates_gas_sites_from_worker_saturation(race):
    facts = dict(bases_ready=2, bases_building=1, gas_sites_operational=2,
                 gas_sites_building=0, gas_sites_buildable=2,
                 workers_on_vespene=6, vespene_worker_saturation=6)
    obs = build_observation(BackendSnapshot(info=facts), TaskManager(race=race), EpisodeConfig(race=race))
    public = agent_observation_view(obs).to_dict()
    for render in (render_observation_text, render_brief_observation_text):
        text = render(public)
        assert text.count("Bases: 2 completed | 1 under construction") == 1
        assert text.count("Gas sites: 2 operational | 0 under construction | 2 available to build") == 1
        assert "Gas sites operational" not in text
    public["economy"].pop("gas_sites_buildable")
    assert "unknown available to build" in render_brief_observation_text(public)


@pytest.mark.parametrize("free", [0, 5])
def test_all_equipped_barracks_still_offer_preorders(free):
    obs = Observation()
    obs.game.race = "terran"
    obs.available_targets = {"build": ["barracks", "barracks_techlab", "barracks_reactor"]}
    row = dict(facility="barracks", ready_grounded=3, capacity=5, free_slots=free,
               techlab_hosts=1, reactor_hosts=2)
    obs.production = [row]
    text = render_brief_observation_text(agent_observation_view(obs).to_dict())
    assert "Build: barracks, barracks_techlab, barracks_reactor" in text
    assert "All current add-on slots occupied: barracks" in text
    assert f"barracks {free}/5" in text
    for hosts in (1, None):
        row["reactor_hosts"] = hosts
        assert "slots occupied" not in render_brief_observation_text(agent_observation_view(obs).to_dict())


def test_consumable_casts_share_energy_but_each_orbital_pays_separately():
    data = dict(orbital_energies=[103.8, 49.9], scan_ready=1, mule_ready=1, supply_drop_ready=1,
                mule_target_count=0, supply_drop_targets=3, pending_casts={"scan": 1})
    original = deepcopy(data)
    text = "\n".join(brief_ability_lines(data, "terran"))
    assert "2 total casts across scan, call_mule, supply_drop" in text
    assert "0 mineral lines" in text and "3 depots" in text
    assert "Submitted casts awaiting confirmation: scan 1" in text
    assert data == original
    data.update(orbital_energies=[49, 49], scan_ready=0, mule_ready=0, supply_drop_ready=0)
    assert "0 total casts" in "\n".join(brief_ability_lines(data, "terran"))


def test_auto_targeting_and_cast_constraints():
    p = brief_ability_lines(dict(chrono_ready=1, chrono_targets={"gateway": 2}), "protoss")
    z = brief_ability_lines(dict(inject_queens=3, inject_targets=0, inject_pending=0), "zerg")
    assert "Targeting: automatic (no target argument)" in p[0] and "gateway 2" in p[0]
    assert "unavailable" in z[0] and "Eligible town halls: 0" in z[0]
    assert "Targeting: automatic" in z[0]


def test_completions_preserve_order_boundaries_and_odd_ling_batches():
    order = dict(type="train_completed", target="zergling", count=3, requested_count=3, actual_produced=4)
    events = [order, dict(order, event_id=2), dict(type="build_started", target="hatchery"), order]
    assert brief_change_lines(events, [], {}) == [
        "2 training orders completed: zergling x3 each (produced 4 per order)",
        "Construction started: hatchery",
        "Training order completed: zergling x3 total (produced 4)",
    ]


def test_only_exactly_reconciled_inventories_are_elided():
    data = dict(game={"race": "protoss"}, building={"stargate": {"completed": 1, "under_construction": 1}},
                zone_state=[dict(zone_id="zone_0", known_owner="self",
                                 own_contents=dict(buildings={"stargate": 2}, under_construction={"stargate": 1}))],
                own_forces=dict(army={"zealot": 20}, assigned={"zealot": 14}, free={"zealot": 6}),
                combat={"group_0": {"alive": {"zealot": 6}}, "group_1": {"alive": {"zealot": 14}}})
    original = deepcopy(data)
    text = render_brief_observation_text(data)
    assert "Under construction by zone:\nzone_0: stargate 1" in text
    assert "stargate" not in text.split("[Relevant Zones]")[-1]
    assert "Unavailable from group_0" not in text
    assert "Group members: zealot 14" in text and "Available for deployment: zealot 6" in text
    assert original == data
    data["combat"]["group_1"]["alive"]["zealot"] = 10
    data["own_forces"]["home_defense"] = {"zealot": 4}
    text = render_brief_observation_text(data)
    assert "automatic defense outside groups: zealot 4" in text
