"""Reviewed aliases do not relax the canonical action contract."""
from tests.helpers.drive import drive
from sc2bench_env.adapters.llm import LLMAdapter

import copy
import json

import pytest

from sc2bench_env import Environment, EpisodeConfig, ToolCall
from sc2bench_env.catalog.registry import known_target_names, render_system_prompt
from sc2bench_env.interface.decision_rules import decision_json_schema
from sc2bench_env.interface.actions import (
    ActionValidationError, attach_retry_ids, parse_decision, parse_game_action,
)
from sc2bench_env.interface.decision_rules import DecisionSchemaError, validate_batch_shape
from sc2bench_env.interface.feedback import Feedback
from sc2bench_env.interface.observation_text import render_feedback_text
from sc2bench_env.catalog.aliases import TARGET_ALIASES
from sc2bench_env.adapters.llm.observation import platform_messages


def decision(target="stim_pack"):
    return [{"name": "research", "arguments": {'target': target}}, {"name": "advance", "arguments": {'seconds': 5}}]


@pytest.mark.parametrize("target", ["stim_pack", " STIM_PACK "])
def test_alias_canonicalizes_without_mutating_original(target):
    raw = decision(target)
    original = copy.deepcopy(raw)
    batch = parse_decision(raw)
    assert raw == original
    assert batch.raw == tuple(original)
    assert batch.actions[0].target == "stimpack"
    assert batch.to_dicts()[0]["arguments"]["target"] == "stimpack"
    assert batch.normalizations == ({
        "entry_index": 0, "name": "research", "field": "target",
        "original": target, "canonical": "stimpack",
    },)
    assert parse_game_action(raw[0]).target == "stimpack"
    validate_batch_shape([
        {"action": item["name"], **item["arguments"]} for item in batch.to_dicts()
    ])


def test_canonical_name_and_existing_case_convention_need_no_alias_audit():
    for target in ("stimpack", " Stimpack "):
        assert parse_decision(decision(target)).normalizations == ()


@pytest.mark.parametrize("race,verb,spelling,expected", [
    ("protoss", "build", "cyberneticscore", "cybernetics_core"),
    ("terran", "build", "Supply Depot", "supply_depot"),
    ("zerg", "build", "Spawning-Pool", "spawning_pool"),
    ("terran", "train", "SiegeTank", "siege_tank"),
    ("protoss", "train", "Void Ray", "void_ray"),
    ("zerg", "train", "Brood-Lord", "brood_lord"),
    ("terran", "research", "Infantry Weapons 2", "infantry_weapons_2"),
    ("protoss", "research", "WarpGate", "warp_gate"),
    ("protoss", "build", "warp_gate", "warpgate"),
    ("zerg", "research", "Melee-Attacks3", "melee_attacks_3"),
    ("terran", "research", "stim_pack", "stimpack"),
])
def test_format_is_silent_in_live_tool_turn(tmp_path, race, verb, spelling, expected):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race))
        turn = env.begin_tool_turn()
        adapter = LLMAdapter(race=race)
        args = {"target": spelling}
        if verb == "train":
            args["count"] = 2
        for call in (ToolCall(verb, args), ToolCall("cancel", {"target_action": verb, "target": spelling})):
            result = turn.call(call)
            assert result.status == "staged"
            assert result.data["request"]["target"] == expected
            assert "Normalized:" not in adapter.render_tool_result(call, result)
        turn.call(ToolCall("advance", {"seconds": 1}))
        batch = turn.finish()
        assert batch.raw[0]["arguments"]["target"] == spelling
        assert [a.target for a in batch.actions] == [expected, expected]
        assert "Name normalizations" not in render_feedback_text(env.step(batch)[1].to_dict())
        assert not env.task_manager.active_demands()
    finally:
        env.close()


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
@pytest.mark.parametrize("verb", ["build", "train", "research"])
def test_compact_names_match_their_catalog_entry(race, verb):
    for name in known_target_names(verb, race=race):
        args = {"target": name.replace("_", "")}
        if verb == "train":
            args["count"] = 3
        raw = [{"name": verb, "arguments": args},
               {"name": "advance", "arguments": {"seconds": 1}}]
        batch = parse_decision(raw, race=race)
        assert batch.actions[0].target == name
        if verb == "train":
            assert batch.actions[0].count == 3


def test_research_format_respects_active_game_version(windows_5016_snapshot):
    from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match
    linux = require_snapshot_match(game_version="4.10.0.75689", base_build=75689,
                                   data_version="B89B5D6FA7CBF6452E721311BFBC6CB2")
    with game_data(linux):
        assert parse_decision(decision("MetabolicBoost"), race="zerg").actions[0].target == "metabolic_boost"
        with pytest.raises(ActionValidationError):
            parse_decision(decision("MicrobialShroud"), race="zerg")
    assert parse_decision(decision("MicrobialShroud"), race="zerg").actions[0].target == "microbial_shroud"


@pytest.mark.parametrize("target", ["cyberneticscor", "cybernetics.core", "supplydepot", "core"])
def test_build_format_does_not_guess_names_or_cross_races(target):
    with pytest.raises(ActionValidationError):
        parse_game_action({"name": "build", "arguments": {"target": target}}, race="protoss")


@pytest.mark.parametrize("race,spelling,expected", [
    ("terran", "SiegeTank", "siege_tank"),
    ("protoss", "Dark Templar", "dark_templar"),
    ("zerg", "Swarm-Host", "swarm_host"),
])
@pytest.mark.parametrize("verb,extra", [
    ("dispatch_group", {"order": "attack", "target": "zone_1"}),
    ("reinforce_group", {"destination": "group_1"}),
])
def test_army_unit_spelling_preserves_count_and_source(race, spelling, expected, verb, extra):
    args = {"units": {spelling: 2}, "source": "group_0", **extra}
    action = parse_game_action({"name": verb, "arguments": args}, race=race)
    assert action.units == {expected: 2}
    assert args["units"] == {spelling: 2}
    assert action.source == "group_0"


@pytest.mark.parametrize("units", [
    {"siege_tank": 1, "SiegeTank": 2},
    {"Marine": 1, "marine": 2},
    {"HighTemplar": 1},
    {"SiegeTank": -1},
])
def test_army_spelling_cannot_hide_collisions_or_invalid_entries(units):
    args = {"units": units, "source": "group_0", "order": "attack", "target": "zone_1"}
    with pytest.raises(ActionValidationError):
        parse_game_action({"name": "dispatch_group", "arguments": args}, race="terran")


def test_cancel_uses_same_alias_and_index_is_original_batch_position():
    raw = [{"name": "call_mule", "arguments": {}},
           {"name": "cancel", "arguments": {'target_action': "research", 'target': "stim_pack"}},
           {"name": "advance", "arguments": {'seconds': 5}}]
    batch = parse_decision(raw)
    assert batch.actions[1].target == "stimpack"
    assert batch.normalizations[0]["entry_index"] == 1
    assert batch.normalizations[0]["target_action"] == "research"
    assert raw[1]["arguments"]["target"] == "stim_pack"


@pytest.mark.parametrize("target", ["stim-pack", "stim pack"])
def test_stimpack_format_variants(target):
    assert parse_decision(decision(target)).actions[0].target == "stimpack"


@pytest.mark.parametrize("target", ["stim_pak", "stim_packs", "Infantry Weapons", "Infantry Weapons 4", "Air Armor 2"])
def test_no_fuzzy_name_correction(target):
    with pytest.raises(ActionValidationError):
        parse_decision(decision(target))


@pytest.mark.parametrize("entry", [
    {"name": "train", "arguments": {'target': "stim_pack", 'count': 1}},
    {"name": "build", "arguments": {'target': "stim_pack"}},
    {"name": "research", "arguments": {'target': "stim_pack", 'count': 1}},
    {"name": "research", "arguments": {'target': "stim_pack", 'action_id': "agent-owned"}},
    {"name": "research", "arguments": {'target': "stim_pack", 'unknown': True}},
    {"name": "research", "arguments": {'target': ["stim_pack"]}},
])
def test_alias_does_not_relax_types_actions_or_allowed_fields(entry):
    with pytest.raises(ActionValidationError):
        parse_decision([entry, {"name": "advance", "arguments": {'seconds': 5}}])


@pytest.mark.parametrize("raw", [None, "stim_pack", [], [None, {"name": "advance", "arguments": {'seconds': 5}}],
                                 [{"name": "research", "arguments": {'target': "stim_pack"}}]])
def test_malformed_batch_still_rejected(raw):
    with pytest.raises(ActionValidationError):
        parse_decision(raw)


def test_retry_ids_keep_alias_audit_and_original_submission():
    batch = parse_decision(decision())
    attached = attach_retry_ids(batch, ["harness-retry"])
    assert attached.actions[0].action_id == "harness-retry"
    assert attached.raw == batch.raw
    assert attached.normalizations == batch.normalizations


def test_schema_catalog_and_strict_validator_remain_canonical():
    schema = json.dumps(decision_json_schema())
    assert '"stimpack"' in schema
    assert '"stim_pack"' not in schema
    assert "stim_pack" not in render_system_prompt()
    with pytest.raises(DecisionSchemaError):
        validate_batch_shape(decision())
    for verb, aliases in TARGET_ALIASES.items():
        for alias, canonical in aliases.items():
            assert parse_game_action({"name": verb, "arguments": {"target": canonical}}).target == canonical
            assert alias != canonical


def test_alias_registry_is_read_only():
    with pytest.raises(TypeError):
        TARGET_ALIASES["research"]["guessed"] = "stimpack"


def test_empty_feedback_contract_is_unchanged():
    assert Feedback().to_dict() == {"receipts": [], "events": []}
    assert "Name normalizations" not in render_feedback_text(Feedback().to_dict())


def test_env_alias_record_feedback_and_actual_raw_reply(tmp_path):
    env = Environment(record_dir=tmp_path)
    try:
        env.reset()
        raw = decision()
        assistant = json.dumps(raw)
        obs, feedback, _, _ = drive(env, raw, agent_context={
            "messages": [{"role": "user", "content": "actual input"}],
            "assistant_content": assistant,
        })
        assert feedback.receipts[0].target == "stimpack"
        assert feedback.receipts[0].result != "rejected"
        assert all(event.get("event_id") is not None for event in feedback.events)
        assert {event["event_id"] for event in feedback.events} <= {
            event["event_id"] for event in obs.recent_events if "event_id" in event
        }
        serialized = feedback.to_dict()
        assert serialized["name_normalizations"][0]["original"] == "stim_pack"
        text = platform_messages(LLMAdapter(race=env.config.race if env.config else "terran").system_prompt(), obs.to_dict(), serialized)[1]["content"]
        assert "stim_pack -> stimpack" not in text
        record = env.trajectory()["steps"][-1]
        assert record["validation"]["accepted"] is True
        assert record["submitted_decision"] == raw
        assert record["parsed_decision"][0]["arguments"]["target"] == "stimpack"
        assert record["feedback"]["name_normalizations"] == serialized["name_normalizations"]
        from sc2bench_env.recording.reader import read_episode
        assert read_episode(env.record_path)["messages"][0]["content"] == "actual input"
        # Canonical and alias submissions address the same research request.
        demands = len(env.task_manager.active_demands())
        _, repeated, _, _ = drive(env, decision("stimpack"))
        assert len(env.task_manager.active_demands()) == demands
        assert "name_normalizations" not in repeated.to_dict()
        _, cancelled, _, _ = drive(env, [
            {"name": "cancel", "arguments": {'target_action': "research", 'target': "stim_pack"}},
            {"name": "advance", "arguments": {'seconds': 5}},
        ])
        assert cancelled.receipts[0].target == "stimpack"
        assert not env.task_manager.active_demands()
    finally:
        env.close()


def test_whole_batch_rejection_does_not_apply_or_report_alias(tmp_path):
    env = Environment(record_dir=tmp_path)
    try:
        env.reset()
        raw = [decision()[0], {"name": "train", "arguments": {'target': "marine", 'count': True}},
               {"name": "advance", "arguments": {'seconds': 5}}]
        obs, feedback, _, _ = drive(env, raw)
        assert not env.task_manager.active_demands()
        assert not feedback.name_normalizations
        record = env.trajectory()["steps"][-1]
        assert record["submitted_decision"] == raw
        assert record["parsed_decision"] == []
        assert record["validation"]["accepted"] is False
        assert record["game_time_before_seconds"] == record["game_time_after_seconds"]
    finally:
        env.close()


def test_example_next_actual_request_silently_accepts_alias(tmp_path):
    from agents.llm_agent import LLMAgent
    from examples.llm_vs_ai import run_episode
    from sc2bench_env.interface.config import EpisodeConfig

    env = Environment(record_dir=tmp_path)
    seen = []

    def mock_llm(messages, tools=None):
        seen.append(messages)
        if len(seen) == 1:
            return {
                "tool_calls": [
                    {"id": "r", "name": "research", "arguments": {"target": "stim_pack"}},
                ],
                "content": "Research stim.",
            }
        if len(seen) == 2:
            return {
                "tool_calls": [{"id": "a", "name": "advance", "arguments": {"seconds": 1}}],
                "content": "The name was normalized, so I advance.",
            }
        return {
            "tool_calls": [{"id": "a2", "name": "advance", "arguments": {"seconds": 5}}],
            "content": "The name was normalized, so I advance.",
        }

    try:
        run_episode(env, LLMAgent(mock_llm, verbose=False), EpisodeConfig(game_time_limit_seconds=2))
        assert len(seen) >= 3
        assert not any("stim_pack -> stimpack" in (m.get("content") or "") for m in seen[2])
        assert not any("Rejected decision" in (row.get("content") or "") for row in seen[1])
        assert env.trajectory()["steps"][-2]["validation"]["accepted"] is True
    finally:
        env.close()
