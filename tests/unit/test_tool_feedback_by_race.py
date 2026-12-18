"""Decision-time ability, scouting and knowledge feedback for the three races."""
import pytest

from sc2bench_env.adapters.llm.adapter import LLMAdapter
from sc2bench_env.interface.tools import ToolCall, tool_specs
from sc2bench_env.runtime.tool_turn import ToolTurn


def turn(race, abilities=None, scouting=None):
    return ToolTurn(
        race=race, specs=tool_specs(race), game_time_seconds=120, decision_index=3,
        observation={"abilities": abilities or {}, "scouting": scouting or {}},
    )


def invoke(current, name, **arguments):
    call = ToolCall(name, arguments)
    result = current.call(call)
    return result, LLMAdapter(race=current.race).render_tool_result(call, result)


@pytest.mark.parametrize("race,ability,casters,targets", [
    ("terran", "call_mule", "mule_ready", "mule_target_count"),
    ("protoss", "chrono_boost", "chrono_ready", "chrono_targets"),
    ("zerg", "inject_larva", "inject_queens", "inject_targets"),
])
def test_ability_needs_both_a_caster_and_a_target(race, ability, casters, targets):
    from sc2bench_env.interface.observation_text import brief_ability_lines
    for n, m, expected in [(1, 0, "unavailable"), (0, 1, "unavailable"),
                            (1, 1, "available"), (1, None, "unknown")]:
        target = ({"gateway": 1} if m else {}) if race == "protoss" and m is not None else m
        facts = {casters: n, targets: target}
        assert brief_ability_lines(facts, race)[0].startswith(f"{ability}: {expected} |")
        assert facts == {casters: n, targets: target}


@pytest.mark.parametrize("race,unit,worker,gas,cost", [
    ("terran", "siege_tank", "scv", 83, 125),
    ("protoss", "immortal", "probe", 80, 100),
    ("zerg", "hydralisk", "drone", 0, 50),
])
def test_budget_matches_in_obs_command_and_filtered_read(race, unit, worker, gas, cost):
    from sc2bench_env.interface.observation_text import brief_priority_lines
    first = {"action": "train", "target": worker, "remaining": 1, "in_production": 1,
             "waiting_to_produce": 0, "state": "in_production"}
    other = {"action": "train", "target": unit, "remaining": 1, "in_production": 0,
             "waiting_to_produce": 1, "state": "waiting_to_start", "waiting_for": "vespene",
             "shortfall": {"gas": [gas, cost]}}
    rows = [first, other]
    for stock in [gas, cost]:
        obs = {"production_priority": rows, "economy": {"vespene": stock}}
        current = ToolTurn(
            race=race, specs=tool_specs(race), game_time_seconds=420, decision_index=4,
            observation=obs, preview_actions=lambda _: {"before_priority": rows, "after_priority": rows},
        )
        brief = brief_priority_lines(rows, economy=obs["economy"])[2]
        _, receipt = invoke(current, "train", target=worker, count=1)
        _, detail = invoke(current, "query_production_state", targets=[unit])
        expected = (f"Waiting for gas ({cost} required per unit)" if stock < cost
                    else "Waiting for gas due to higher-priority requests")
        for text in [brief, receipt, detail]:
            assert f"2. train {unit}" in text
            assert expected in text and "shortfall=" not in text and "after earlier requests" not in text


def test_mule_rejection_does_not_spend_energy_or_invalidate_turn():
    current = turn("terran", {"orbital_energies": [80, 20], "mule_target_count": 0,
                              "supply_drop_targets": 1})
    result, text = invoke(current, "call_mule")
    assert result.status == "rejected" and "No eligible mineral line" in text
    _, text = invoke(current, "scan", target="zone_1")
    assert "1 requested this turn (50 energy), 0 more covered" in text
    _, text = invoke(current, "supply_drop")
    assert "short by 1" in text and "+8 capacity per depot" in text
    assert "1 eligible at decision start" in text and "no energy spent yet" in text
    invoke(current, "advance", seconds=10)
    assert [action.action for action in current.finish().actions] == ["scan", "supply_drop"]


@pytest.mark.parametrize("abilities,casts", [
    ({"orbital_energies": [100, 54, 46]}, 3),
    ({"orbital_energies": [49, 49]}, 0),
    ({"orbital_energies": [50], "scan_ready": 0}, 0),
    ({"orbital_energies": None}, None),
    ({}, None),
])
def test_unknown_targets_stay_queueable_and_orbitals_do_not_pool(abilities, casts):
    current = turn("terran", abilities)
    result, _ = invoke(current, "call_mule")
    assert result.status == "staged"
    assert result.data["effect"]["ability"]["orbital_casts"] == casts


def test_shared_ability_requests_do_not_claim_a_specific_caster():
    protoss = turn("protoss", {"chrono_ready": 2, "recall_ready": 0})
    invoke(protoss, "chrono_boost")
    _, text = invoke(protoss, "retreat_group", group="group_1", method="recall")
    assert "main Nexus Recall ready=0" in text and "Chrono Boost 1, Recall 1" in text
    zerg = turn("zerg", {"inject_ready": 1, "inject_targets": 2, "spawn_creep_tumor_ready": 3})
    invoke(zerg, "spawn_creep_tumor")
    _, text = invoke(zerg, "inject_larva")
    assert "Inject ready=1 (targets=2)" in text and "3 including tumors" in text
    assert "Inject 1, creep spread 1" in text
    assert "Orbital" not in text


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_scout_route_and_replacement(race, worker):
    current = turn(race)
    _, text = invoke(current, "scout", route=["zone_2", "zone_1"])
    assert "zone_2 -> zone_1" in text and "replace active scout: no" in text
    _, text = invoke(current, "scout", route="all")
    assert "automatic expansion sweep" in text and "replace active scout: yes" in text
    current = turn(race, scouting={worker: {"route": ["zone_4"]}})
    _, text = invoke(current, "scout", route=["zone_1"])
    assert "replace active scout: yes" in text
    result, text = invoke(current, "query_route", from_zone="zone_0", to="zone_4")
    assert result.status == "rejected" and "Required arguments: from_zone, to_zone" in text


def test_knowledge_display_uses_order_cost_and_morph_delta():
    current = turn("zerg")
    result, text = invoke(current, "query_unit_data", race="zerg", names=["Zergling", "Ravager"])
    assert result.data["results"][0]["minerals"] == 25
    assert "Cost per order: 50 minerals" in text and "1 supply total (0.5 per unit)" in text
    assert "Additional supply: 1; final supply per unit: 3" in text
    _, text = invoke(current, "query_prerequisite_path", race="zerg", target="Zergling")
    assert "zergling x2 per order | 50 | 0" in text
    _, text = invoke(current, "query_unit_data", race="terran", names=["Siege Tank", "siege_tnak"])
    assert "- siege_tank" in text and " id 33" not in text and "1.040039" not in text
    assert "siege_tnak: error: unknown_target" in text
    _, text = invoke(current, "query_unit_data", race="protoss", names=["Archon"])
    assert "Additional supply: 0; final supply per unit: 4" in text
    _, text = invoke(current, "query_building_data", race="protoss", names=["Warp Gate"])
    assert "- warpgate" in text
    _, text = invoke(current, "query_research_data", race="protoss", names=["Warp Gate"])
    assert "- warp_gate" in text and "Effect:" in text
