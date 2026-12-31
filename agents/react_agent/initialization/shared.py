"""Prepare one policy under the benchmark coordinator lock, before workers start."""
import json
from pathlib import Path

from sc2bench_env import Environment, EpisodeConfig
from sc2bench_env.catalog.knowledge import bound_snapshot, game_data
from sc2bench_env.interface.agent import AgentInput
from sc2bench_env.interface.observations import agent_observation_view

from .files import digest
from .stage import InitializationFailed, public_match, run_initialization


def public_openings(configs):
    """Keep only conditions that are public and shared by the evaluation."""
    matchups = {(c.race, c.enemy_race, c.game_time_limit_seconds) for c in configs}
    if len(matchups) != 1:
        raise ValueError("One pre-game policy requires the same matchup and time limit across the suite")
    race, enemy, limit = matchups.pop()
    return [EpisodeConfig(race=race, enemy_race=enemy, game_time_limit_seconds=limit, map_name=name)
            for name in sorted({c.map_name for c in configs})]


def _opening_reference(openings, backend):
    # Probe public openings only. No evaluation seed, build style, difficulty,
    # live game handle or episode record reaches the planning session.
    states = {}
    for config in openings:
        env = Environment(backend(), record_trajectory=False, record_console=False)
        try:
            obs = agent_observation_view(env.reset(config))
            snapshot = bound_snapshot()
            facts = public_match(obs, snapshot, config.map_name)
            facts["enemy_race"] = config.enemy_race
            states[config.map_name] = facts["starting_state"]
            request = AgentInput(obs, None, tuple(env.tool_specs()))
        finally:
            env.close()
    if len(states) > 1:
        del facts["map_name"]
        facts["map_names"] = list(states)
        if any(state != facts["starting_state"] for state in states.values()):
            del facts["starting_state"]
            facts["starting_state_by_map"] = states
    return request, snapshot, facts


def prepare_run_policy(root, openings, backend, call_llm, *, expected_sha256=None, **settings):
    directory = Path(root) / "initialization"
    if not directory.exists() and expected_sha256 is None:
        request, snapshot, facts = _opening_reference(openings, backend)
        with game_data(snapshot):
            run_initialization(request, call_llm, directory, episode_instance="shared",
                               public_settings=facts, **settings)

    # A partial or edited artifact must never trigger another draw on resume.
    try:
        def read(name):
            return json.loads((directory / name).read_text(encoding="utf-8"))

        submission = read("submission.json")
        config = read("config.json")
        policy = (directory / "policy.md").read_text(encoding="utf-8")
        if "planning_sha256" in submission:
            plan = (directory / "workspace" / "planning.md").read_text(encoding="utf-8")
            if digest(plan) != submission["planning_sha256"]:
                raise InitializationFailed("The planning table does not match the completed submission")
        completed = read("summary.json")["status"] == "completed"
    except (OSError, ValueError, KeyError) as error:
        raise InitializationFailed("The shared planning session is incomplete. No replacement was generated.") from error
    sha = digest(policy)
    if (not completed or not submission.get("accepted") or not policy.strip()
            or submission.get("sha256") != sha or expected_sha256 not in (None, sha)):
        raise InitializationFailed("The shared policy does not match the completed submission")
    return {"policy": policy, "sha256": sha, "knowledge": config["knowledge"]}
