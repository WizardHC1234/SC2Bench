"""Stable army identity, same-frame ordering and return-to-home contracts."""
from sc2bench_env.runtime.observation_builder import combat_summary
from tests.helpers.drive import drive
import pytest
from sc2bench_env import Environment
from sc2bench_env.backends.fake import FakeBackend
from sc2bench_env.interface.actions import ActionValidationError, attach_retry_ids, parse_decision
from sc2bench_env.interface.decision_rules import decision_json_schema


def dispatch(n=6, target="zone_15"):
    return {"name": "combat", "arguments": {'style': "attack", 'target': target, 'units': {"marine": n}}}


def step(env, *commands, seconds=1):
    return drive(env, [*commands, {"name": "advance", "arguments": {'seconds': seconds}}])


@pytest.fixture
def env():
    e = Environment(FakeBackend(), record_trajectory=False)
    e.reset()
    e.backend.units["marine"] = 10
    yield e
    e.close()


def test_dispatch_names_and_pool(env):
    obs, feedback, _, _ = step(env, dispatch())
    assert feedback.receipts[0].group == "group_1"
    assert obs.combat["group_0"]["alive"] == {"marine": 4}
    assert obs.combat["group_0"]["style"] == "defend"
    assert obs.combat["group_1"]["alive"] == {"marine": 6}


def test_group0_observation_uses_backend_home_zone(env):
    snapshot = env.backend.snapshot()
    snapshot.info["group0_zone_id"] = "zone_1"
    assert combat_summary(snapshot, env.task_manager)["group_0"]["target"] == "zone_1"


def test_retarget_retains_survivors_no_new_binding(env):
    step(env, dispatch())
    env.backend.units["marine"] = 8
    step(env)
    # Fake loss attribution is deterministic, not a combat simulation.
    alive = dict(env.backend._queue[0].alive_units)
    original = next(iter(env.task_manager.demands.values()))
    obs, f, _, _ = step(env, {"name": "combat", "arguments": {'group': "group_1", 'style': "attack", 'target': "zone_10"}})
    assert f.receipts[0].result == "accepted"
    assert len(env.task_manager.demands) == 1
    assert next(iter(env.task_manager.demands.values())) is original
    assert obs.combat["group_1"]["alive"] == alive
    assert obs.combat["group_1"]["requested"] == {"marine": 6}
    assert obs.combat["group_1"]["target"] == "zone_10"
    assert obs.own_forces.assigned == alive


def test_return_merges_survivors_and_never_reuses_number(env):
    step(env, dispatch())
    obs, f, _, _ = step(env, {"name": "retreat", "arguments": {'group': "group_1"}})
    assert f.receipts[0].result == "accepted"
    assert obs.combat["group_1"]["phase"] == "withdrawing"
    assert obs.combat["group_0"]["alive"] == {"marine": 4}
    obs, _, _, _ = step(env, seconds=4)
    assert set(obs.combat) == {"group_0"}
    assert obs.combat["group_0"]["alive"] == {"marine": 10}
    assert any(e.get("group") == "group_1" and e.get("end_reason") == "withdrawn" for e in obs.recent_events)
    obs, f, _, _ = step(env, dispatch())
    assert f.receipts[0].group == "group_2"
    assert "group_1" not in obs.combat
    _, f, _, _ = step(env, {"name": "retreat", "arguments": {'group': "group_1"}})
    assert f.receipts[0].reason == "group_not_found"


def test_parallel_order_changes_only_selected_group(env):
    step(env, dispatch(4), dispatch(3, "zone_14"))
    obs, f, _, _ = step(env, {"name": "combat", "arguments": {'group': "group_1", 'style': "attack", 'target': "zone_12"}})
    assert obs.combat["group_2"]["target"] == "zone_14"
    assert obs.combat["group_2"]["alive"] == {"marine": 3}
    obs, f, _, _ = step(env, dispatch(4, "zone_11"))
    assert f.receipts[0].reason == "insufficient_units"
    assert f.receipts[0].details["available"] == {"marine": 3}


def test_same_batch_create_then_update_then_retreat(env):
    obs, f, _, _ = step(env, dispatch(),
        {"name": "combat", "arguments": {'group': "group_1", 'style': "attack", 'target': "zone_10"}},
        {"name": "retreat", "arguments": {'group': "group_1"}})
    assert all(r.result == "accepted" for r in f.receipts)
    assert obs.combat["group_1"]["phase"] == "withdrawing"
    assert obs.combat["group_1"]["target"] == "zone_10"


def test_noop_and_retry_identity(env):
    step(env, dispatch())
    order = {"name": "combat", "arguments": {'group': "group_1", 'style': "attack", 'target': "zone_10"}}
    batch = parse_decision([order, {"name": "advance", "arguments": {'seconds': 5}}])
    assert attach_retry_ids(batch, ["retry"]).actions[0].group == "group_1"
    step(env, order)
    _, f, _, _ = step(env, order)
    assert f.receipts[0].result == "idempotent_noop"
    assert env.task_manager.group_counter == 1


@pytest.mark.parametrize("command", [
    {"name": "retreat", "arguments": {'group': "group_0"}},
    {"name": "retreat", "arguments": {'group': "group_01"}},
    {"name": "retreat", "arguments": {'group': "made_up"}},
    {"name": "retreat", "arguments": {'group': "group_1", 'target': "invalid"}},
    {"name": "combat", "arguments": {'group': "group_1", 'units': {"marine": 1}, 'style': "attack", 'target': "zone_1"}},
    {"name": "combat", "arguments": {'style': "attack", 'target': "zone_1"}},
])
def test_invalid_group_shape_rejects_whole_batch_without_effect(env, command):
    with pytest.raises(ActionValidationError):
        parse_decision([dispatch(), command, {"name": "advance", "arguments": {'seconds': 5}}])
    _, f, _, _ = step(env, dispatch(), command)
    assert not env.task_manager.demands
    assert env.task_manager.group_counter == 0


def test_schema_matches_create_update_return():
    jsonschema = pytest.importorskip("jsonschema")
    for command in [
        {"name": "dispatch_group", "arguments": {"source": "group_0", "units": {"marine": 6}, "order": "attack", "target": "zone_15"}},
        {"name": "attack_group", "arguments": {"group": "group_1", "target": "zone_10"}},
        {"name": "attack_group", "arguments": {"group": "group_1", "mode": "clear"}},
        {"name": "retreat_group", "arguments": {"group": "group_1"}},
    ]:
        jsonschema.validate([command, {"name": "advance", "arguments": {'seconds': 5}}], decision_json_schema())


def test_episode_reset_restarts_group_names(env):
    step(env, dispatch())
    env.reset()
    env.backend.units["marine"] = 10
    _, f, _, _ = step(env, dispatch())
    assert f.receipts[0].group == "group_1"


def test_zone_retreat_keeps_members_after_arrival(env):
    from sc2bench_env.interface.observations import render_brief_observation_text
    step(env, dispatch())
    move = {"name": "retreat_group", "arguments": {"group": "group_1", "target": "zone_2"}}
    obs, f, _, _ = step(env, move)
    assert f.receipts[0].result == "accepted"
    assert "withdrawing to zone_2" in render_brief_observation_text(obs.to_dict())
    obs, f, _, _ = step(env, move, seconds=4)
    assert f.receipts[0].result == "idempotent_noop"
    group = obs.combat["group_1"]
    assert group["style"] == "defend" and group["target"] == "zone_2"
    assert group["alive"] == {"marine": 6} and "withdraw_target" not in group
    obs, f, _, _ = step(env, {"name": "retreat_group", "arguments": {"group": "group_1"}}, seconds=4)
    assert "group_1" not in obs.combat and obs.combat["group_0"]["alive"]["marine"] == 10


def test_bad_retreat_does_not_replace_attack(env):
    step(env, dispatch())
    obs, f, _, _ = step(env, {"name": "retreat_group", "arguments": {"group": "group_1", "target": "zone_9999"}})
    assert f.receipts[0].result == "rejected"
    assert obs.combat["group_1"]["target"] == "zone_15"
    with pytest.raises(ActionValidationError, match="recall"):
        parse_decision([{"name": "retreat_group", "arguments": {
            "group": "group_1", "target": "zone_1", "method": "recall"}},
            {"name": "advance", "arguments": {"seconds": 1}}], race="protoss")
