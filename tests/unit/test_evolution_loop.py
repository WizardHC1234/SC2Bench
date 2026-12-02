"""Permission boundaries, failed updates, and policy consumption across games."""
import json
from pathlib import Path

import pytest

from agents.evolution_agent.agent import PolicyAgent
from agents.evolution_agent.files import FileTools
from agents.evolution_agent.loop import INITIAL_POLICY, policy_digest, run_loop
from agents.evolution_agent.runtime import StageFailed, run_stage
from agents.llm_agent.cli import run_episode
from sc2bench_env import Environment
from sc2bench_env.interface.config import EpisodeConfig


def reply(name, arguments):
    return {"tool_calls": [{"name": name, "arguments": arguments}], "content": "", "model": "test"}


def mount_tools(tmp_path, stage):
    mounts = {name: tmp_path / name for name in ("match", "policy", "analysis", "candidate")}
    for path in mounts.values():
        path.mkdir(exist_ok=True)
    (mounts["match"] / "states.jsonl").write_text('双方\n{"player_id":1}\n{"player_id":2}\n', encoding="utf-8")
    (mounts["policy"] / "policy.md").write_text("original", encoding="utf-8")
    if stage == "analysis":
        mounts.pop("candidate")
        return FileTools(mounts, writable_dirs={"analysis"})
    return FileTools(mounts, writable_files={"candidate/policy.md"})


@pytest.mark.parametrize("path", ["../policy.md", "/etc/passwd", "C:/test", "match/../../outside",
                                  "analysis/../match/states.jsonl", "policy/policy.md", "candidate/policy.md"])
def test_analysis_write_boundary_is_enforced_by_dispatch(tmp_path, path):
    files = mount_tools(tmp_path, "analysis")
    result = files.call("write_file", {"path": path, "content": "changed"})
    assert not result["ok"]
    assert (tmp_path / "policy/policy.md").read_text() == "original"
    assert not files.call("advance", {"seconds": 5})["ok"]


def test_optimization_only_writes_candidate_and_can_read_both_players(tmp_path):
    files = mount_tools(tmp_path, "optimization")
    assert not files.call("write_file", {"path": "analysis/report.md", "content": "changed"})["ok"]
    assert files.call("write_file", {"path": "candidate/policy.md", "content": "learned"})["ok"]
    assert files.call("edit_file", {"path": "candidate/policy.md", "old_text": "learned", "new_text": "updated"})["ok"]
    assert not files.call("edit_file", {"path": "candidate/policy.md", "old_text": "absent", "new_text": "bad"})["ok"]
    result = files.call("search_files", {"path": "match", "pattern": '"player_id":2'})
    hit = result["matches"][0]
    assert '"player_id":2' in files.read_file(hit["path"], offset=hit["offset"])["content"]
    first = files.read_file("match/states.jsonl", limit=3)
    rest = files.read_file("match/states.jsonl", offset=first["next_offset"])
    assert first["content"] + rest["content"] == (tmp_path / "match/states.jsonl").read_text(encoding="utf-8")


def test_symlink_escape_is_rejected(tmp_path):
    files = mount_tools(tmp_path, "analysis")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside")
    try:
        (tmp_path / "analysis/link").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("OS does not allow unprivileged symlinks")
    assert not files.call("read_file", {"path": "analysis/link/secret.txt"})["ok"]
    assert not files.call("write_file", {"path": "analysis/link/secret.txt", "content": "changed"})["ok"]
    assert (outside / "secret.txt").read_text() == "outside"


def test_truncated_model_reply_cannot_write_artifact(tmp_path):
    files = mount_tools(tmp_path, "optimization")
    response = reply("write_file", {"path": "candidate/policy.md", "content": "partial"})
    response["finish_reason"] = "length"
    with pytest.raises(StageFailed, match="budget"):
        run_stage(lambda *a, **k: response, "task", files, tmp_path / "trace.jsonl",
                  required_file="candidate/policy.md", max_calls=1)
    assert not (tmp_path / "candidate/policy.md").exists()


def fake_export(episode, output, **_):
    output.mkdir()
    (output / "match.json").write_text('{"players":[1,2]}', encoding="utf-8")
    return output


def fake_game(call_llm, config, policy, directory, **options):
    trace = directory / "calls.jsonl"
    agent = PolicyAgent(call_llm, policy_text=(policy / "policy.md").read_text(encoding="utf-8"),
                        trace_path=trace, verbose=False)
    env = Environment("fake", record_dir=directory / "game")
    try:
        info = run_episode(env, agent, config)
        return {"record_directory": str(env.record_path), "info": info, "call_trace": str(trace),
                "policy_sha256": agent.policy_hash}
    finally:
        env.close()


def test_two_games_have_fresh_contexts_and_second_consumes_updated_policy(tmp_path):
    gameplay_inputs, stage_inputs = [], []
    def model(messages, tools):
        names = {t["function"]["name"] for t in tools}
        if "advance" in names:
            gameplay_inputs.append(messages)
            return reply("advance", {"seconds": 5})
        stage_inputs.append(messages)
        analysis = messages[1]["content"].startswith("Inspect")
        if len(messages) == 2:
            return reply("read_file", {"path": "match/match.json" if analysis else "analysis/report.md"})
        if len(messages) == 4:
            return reply("write_file", {"path": "analysis/report.md" if analysis else "candidate/policy.md",
                                        "content": "evidence at loop 0" if analysis else "Keep production active; check supply."})
        return {"content": "Done", "tool_calls": [], "model": "test"}
    result = run_loop(model, EpisodeConfig(game_time_limit_seconds=5), tmp_path / "run", model="test",
                      iterations=1, game_runner=fake_game, exporter=fake_export)
    assert result["status"] == "completed"
    assert len(result["games"]) == 2
    assert INITIAL_POLICY in gameplay_inputs[0][0]["content"]
    assert "Keep production active; check supply." in gameplay_inputs[1][0]["content"]
    assert len(gameplay_inputs[1]) == 2
    assert "evidence at loop 0" not in gameplay_inputs[1][0]["content"]
    assert len([m for m in stage_inputs if len(m) == 2]) == 2
    assert result["games"][0]["policy_sha256"] != result["games"][1]["policy_sha256"]
    assert result["updates"][0]["version"]["sha256"] == result["games"][1]["policy_sha256"]
    assert (tmp_path / "run/policies/v000/policy.md").read_text() == INITIAL_POLICY


def test_failed_optimization_leaves_published_policy_unchanged(tmp_path):
    def model(messages, tools):
        if "advance" in {t["function"]["name"] for t in tools}:
            return reply("advance", {"seconds": 5})
        if messages[1]["content"].startswith("Inspect"):
            if len(messages) == 2:
                return reply("write_file", {"path": "analysis/report.md", "content": "report"})
            return {"content": "Done"}
        return reply("write_file", {"path": "candidate/policy.md", "content": "not yet finalized"})
    output = tmp_path / "failed"
    with pytest.raises(StageFailed, match="budget"):
        run_loop(model, EpisodeConfig(game_time_limit_seconds=5), output, model="test", iterations=1,
                 max_stage_calls=2, game_runner=fake_game, exporter=fake_export)
    assert not (output / "policies/v001").exists()
    assert (output / "policies/v000/policy.md").read_text() == INITIAL_POLICY
    manifest = json.loads((output / "run.json").read_text())
    assert manifest["status"] == "failed" and manifest["current_policy"] == "policies/v000"
    assert len(manifest["games"]) == 1


def test_existing_run_directory_is_never_overwritten(tmp_path):
    marker = tmp_path / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        run_loop(None, EpisodeConfig(), tmp_path, model="test")
    assert marker.read_text() == "keep"
