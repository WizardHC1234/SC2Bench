"""Terrain queries expose ramp facts without expanding point visibility claims."""
from copy import deepcopy

import pytest

from sc2bench_env.adapters.llm.tool_results import render_tool_result
from sc2bench_env.interface.tools import tool_specs
from sc2bench_env.interface.observation_text import brief_zone_lines
from sc2bench_env.runtime.query_tools import query_zone_state


def ramp(**overrides):
    return {"ramp_id": "ramp_0", "lower_zone_ids": ["zone_14"],
            "upper_zone_ids": ["zone_15"], **overrides}


def test_map_ramp_relationships_survive_missing_zone_table_without_dynamic_vision():
    data = {"as_of_game_time": 0, "map_topology": {"zones": [], "ramps": [
        ramp(upper_vision="full", upper_visible_points=8, upper_total_points=8),
        ramp(ramp_id="ramp_1", lower_zone_ids=[], upper_zone_ids=["zone_1", "zone_2"]),
    ]}}
    before = deepcopy(data)
    text = render_tool_result("query_map_overview", data)
    assert "ramp_0: lower zone_14 -> upper zone_15" in text
    assert "ramp_1: lower unknown -> upper candidates zone_1, zone_2" in text
    assert "upper vision" not in text
    assert "sampled points" not in text
    assert data == before


@pytest.mark.parametrize("ramps, expected", [(None, "unknown"), ([], "none")])
def test_unknown_ramp_data_is_distinct_from_a_known_empty_list(ramps, expected):
    text = render_tool_result("query_map_overview", {"map_topology": {"zones": [], "ramps": ramps}})
    assert f"Terrain ramps: {expected}" in text
    text = render_tool_result("query_zone_state", {"zones": [{"zone_id": "zone_0", "ramps": ramps}]})
    assert f"Terrain ramps: {expected}" in text


@pytest.mark.parametrize("state, visible, total, expected", [
    ("none", 0, 8, "none (0/8 sampled points)"),
    ("partial", 3, 8, "partial (3/8 sampled points)"),
    ("full", 8, 8, "full (8/8 sampled points)"),
    ("unknown", None, 8, "unknown (unknown/8 sampled points)"),
])
def test_center_visibility_and_upper_point_visibility_are_independent(state, visible, total, expected):
    payload = {"zones": [{"zone_id": "zone_15", "vision_state": "visible", "ramps": [
        ramp(upper_vision=state, upper_visible_points=visible, upper_total_points=total),
    ]}]}
    before = deepcopy(payload)
    text = render_tool_result("query_zone_state", payload)
    assert "center vision=visible" in text
    assert f"upper vision {expected}" in text
    assert "safe" not in text.lower()
    assert "high ground clear" not in text.lower()
    assert payload == before


def test_zone_query_renders_ramps_only_for_returned_requested_zones():
    observation = {"zone_state": [
        {"zone_id": "zone_14", "vision_state": "fogged", "ramps": [
            ramp(upper_vision="partial", upper_visible_points=2, upper_total_points=6),
        ]},
        {"zone_id": "zone_7", "ramps": [ramp(ramp_id="ramp_other", upper_vision="full")]},
    ]}
    result = query_zone_state(observation, ["zone_14"])
    text = render_tool_result("query_zone_state", result)
    assert "ramp_0" in text and "2/6 sampled points" in text
    assert "ramp_other" not in text
    assert "- zone_7:" not in text


def test_missing_ramp_fields_stay_unknown_without_inventing_point_counts():
    text = render_tool_result("query_zone_state", {"zones": [{"zone_id": "zone_0", "ramps": [{}]}]})
    assert "unknown: lower unknown -> upper unknown; upper vision unknown" in text
    assert "0/0" not in text


def test_new_query_terrain_fields_do_not_expand_the_normal_zone_briefing():
    zone = {"zone_id": "zone_15", "zone_role": "enemy_main", "known_owner": "unconfirmed",
            "vision_state": "fogged", "visible_enemy_contents": {"units": {}, "buildings": {}}}
    before = brief_zone_lines([zone])
    enriched = {**zone, "ramps": [ramp(upper_vision="full", upper_visible_points=8, upper_total_points=8)]}
    assert brief_zone_lines([enriched]) == before


def test_existing_query_descriptions_explain_terrain_and_sample_scope():
    specs = {spec.name: spec for spec in tool_specs("terran")}
    assert "terrain ramps" in specs["query_map_overview"].description
    assert "lower/upper zone candidates" in specs["query_map_overview"].description
    description = specs["query_zone_state"].description
    assert "Center vision refers to the zone center" in description
    assert "sampled ramp-top points only" in description
    assert specs["query_map_overview"].parameters["properties"] == {}
    assert set(specs["query_zone_state"].parameters["properties"]) == {"zone_ids"}
