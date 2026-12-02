"""Fixed outer protocol, autonomous file-tool use within postgame phases."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile

from sc2bench_env import Environment
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.recording.text_replay import dump_json, export_match
from agents.llm_agent.cli import run_episode

from .agent import PolicyAgent
from .files import FileTools
from .runtime import StageFailed, run_stage

INITIAL_POLICY = "# Playing policy\n\nNo learned policy yet. Make decisions using the platform contract and current observations.\n"


def policy_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def publish_policy(root: Path, version: int, text: str, *, parent: Path | None, provenance: dict):
    if not text.strip() or len(text) > 16000:
        raise StageFailed("Policy must contain 1 to 16000 nonblank text characters")
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"v{version:03d}"
    if target.exists():
        raise FileExistsError(target)
    staged = Path(tempfile.mkdtemp(prefix=".pending-", dir=root))
    with (staged / "policy.md").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    parent_hash = policy_digest((parent / "policy.md").read_text(encoding="utf-8")) if parent else None
    dump_json(staged / "version.json", {"version": version, "sha256": policy_digest(text),
                                       "parent_sha256": parent_hash, "changed": policy_digest(text) != parent_hash,
                                       "provenance": provenance})
    staged.rename(target)
    return target


def play_game(call_llm, config, policy, directory, *, max_decisions, max_tool_rounds,
              thinking=False, verbose=False):
    trace = directory / "gameplay_calls.jsonl"
    agent = PolicyAgent(call_llm, policy_text=(policy / "policy.md").read_text(encoding="utf-8"),
                        trace_path=trace, max_tool_rounds=max_tool_rounds,
                        thinking_requested=thinking, verbose=verbose)
    env = Environment("sharpy", record_dir=directory / "game")
    try:
        info = run_episode(env, agent, config, max_decisions=max_decisions)
        if info.get("end_reason") not in {"game_ended", "time_limit"}:
            raise StageFailed(f"Game did not complete: {info.get('end_reason')}")
        return {"record_directory": str(env.record_path), "info": info, "call_trace": str(trace),
                "policy_sha256": agent.policy_hash, "model_calls": agent.call_index}
    except BaseException:
        env.close(end_reason="evolution_game_failed")
        raise
    finally:
        env.close()


def run_loop(call_llm, config: EpisodeConfig, output: Path, *, model: str,
             iterations=1, sample_step=112, max_stage_calls=24, max_stage_tools=96,
             max_decisions=500, max_tool_rounds=24, thinking=False, verbose=False,
             temperature=0.5, initial_policy=INITIAL_POLICY,
             game_runner=play_game, exporter=export_match):
    """N updates mean N+1 games. Each stage is a new model session.

    Published policies are validated text artifacts, not performance-selected
    winners. The next game measures their behavior; no improvement is assumed.
    """
    for name, value in {"iterations": iterations, "sample_step": sample_step,
                        "max_stage_calls": max_stage_calls, "max_stage_tools": max_stage_tools,
                        "max_decisions": max_decisions, "max_tool_rounds": max_tool_rounds}.items():
        if type(value) is not int or value < (0 if name == "iterations" else 1):
            raise ValueError(f"Invalid budget: {name}")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": "sc2bench.evolution.v1", "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "model": model, "temperature": temperature, "thinking": thinking,
                "episode_config": config.to_dict(), "optimization_target": "policy.md",
                "budget": {"iterations": iterations, "games": iterations + 1,
                           "max_stage_calls": max_stage_calls, "max_stage_tools": max_stage_tools,
                           "max_decisions_per_game": max_decisions, "max_tool_rounds": max_tool_rounds},
                "sample_step": sample_step, "games": [], "updates": []}

    def save():
        temporary = output / "run.json.tmp"
        dump_json(temporary, manifest)
        temporary.replace(output / "run.json")

    save()
    try:
        policy = publish_policy(output / "policies", 0, initial_policy, parent=None,
                                provenance={"type": "initial"})
        manifest["current_policy"] = policy.relative_to(output).as_posix()
        for index in range(iterations + 1):
            directory = output / "rounds" / f"{index:03d}"
            directory.mkdir(parents=True)
            manifest["phase"] = f"game_{index}"
            save()
            print(f"loop: game={index} policy={policy.name}", flush=True)
            game = game_runner(call_llm, config, policy, directory, max_decisions=max_decisions,
                               max_tool_rounds=max_tool_rounds, thinking=thinking, verbose=verbose)
            game["round"] = index
            game["policy"] = policy.relative_to(output).as_posix()
            manifest["games"].append(game)
            manifest["phase"] = f"export_{index}"
            save()
            bundle = exporter(game["record_directory"], directory / "match", sample_step=sample_step,
                              call_trace=Path(game["call_trace"]))
            game["match"] = Path(bundle).relative_to(output).as_posix()
            save()
            if index == iterations:
                break

            analysis = directory / "analysis"
            candidate = directory / "candidate"
            analysis.mkdir()
            candidate.mkdir()
            update = {"iteration": index + 1, "source_round": index, "parent_policy": policy.name}
            manifest["updates"].append(update)
            manifest["phase"] = f"analysis_{index}"
            save()
            print(f"loop: analysis={index}", flush=True)
            analysis_tools = FileTools({"match": bundle, "policy": policy, "analysis": analysis},
                                       writable_dirs={"analysis"})
            update["analysis"] = run_stage(call_llm, (
                "Inspect this match and the current policy. Start with match/match.json to understand "
                "the evidence schema and coverage. You can read the full game process of both players, "
                "map, events and model interactions using the file tools. Decide which evidence to "
                "inspect. Analyze the agent's decisions and identify justified opportunities for a "
                "better playing policy. Cite game loops or file locations so conclusions can be checked; "
                "separate observed facts from hypotheses. Write analysis/report.md. The policy will be "
                "edited in a separate session that can read your report and all evidence."
            ), analysis_tools, directory / "analysis_trace.jsonl", required_file="analysis/report.md",
                max_calls=max_stage_calls, max_tool_calls=max_stage_tools)
            manifest["phase"] = f"optimization_{index}"
            save()
            print(f"loop: optimization={index}", flush=True)
            optimization_tools = FileTools({"match": bundle, "policy": policy, "analysis": analysis,
                                            "candidate": candidate}, writable_files={"candidate/policy.md"})
            update["optimization"] = run_stage(call_llm, (
                "Read the current policy and analysis/report.md; inspect any original match evidence "
                "you need. Write a complete revised playing policy to candidate/policy.md (1-16000 "
                "characters). This is the only artifact carried into the next game's system prompt. "
                "The next game has a fresh session, the same gameplay tools, and only live observations. "
                "Make the policy self-contained and applicable through those tools. Full enemy replay "
                "information was available for postgame analysis, not for live play. Do not assume "
                "access to these files or a particular hidden enemy state during a game. You may keep "
                "parts unchanged if evidence does not justify a change. Finish after writing the file."
            ), optimization_tools, directory / "optimization_trace.jsonl", required_file="candidate/policy.md",
                max_calls=max_stage_calls, max_tool_calls=max_stage_tools)
            new_text = (candidate / "policy.md").read_text(encoding="utf-8")
            policy = publish_policy(output / "policies", index + 1, new_text, parent=policy,
                                    provenance={"iteration": index + 1, "source_round": index, "model": model})
            update["published"] = policy.relative_to(output).as_posix()
            update["version"] = json.loads((policy / "version.json").read_text(encoding="utf-8"))
            manifest["current_policy"] = policy.relative_to(output).as_posix()
            save()
        manifest.update(status="completed", phase="done")
    except BaseException as error:
        manifest.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        manifest["ended_at"] = datetime.now(timezone.utc).isoformat()
        save()
    return manifest
