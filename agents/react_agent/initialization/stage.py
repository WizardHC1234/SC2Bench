"""Initial strategy generation adapted from SC2Bench-Agentic's initialization stage.

The live opening and bound game data replace its old fixed scenario. Only the
submitted policy crosses into the gameplay conversation.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time

from agents.llm_agent.tools import tool_schemas
from agents.react_agent.prompts import PLANNING_GUIDANCE, POLICY_GUIDANCE, guidance_settings, planning_prompt_parts
from sc2bench_env.adapters.llm import LLMAdapter
from sc2bench_env.catalog.knowledge import bound_snapshot, game_data, record_fields
from sc2bench_env.interface.platform_prompt import render_prompt
from sc2bench_env.interface.tools import ToolResult, validate_tool_arguments
from sc2bench_env.runtime.query_tools import run_query

from .files import WorkspaceFiles, digest, file_tool_specs
from .production import calculate_production, production_spec
from .runtime import AgentRuntime
from .submission import Submission, submission_spec

TEMPLATE = Path(__file__).with_name("policy.md")
PLANNING_TEMPLATE = Path(__file__).with_name("planning.md")
ECONOMY_REFERENCE = Path(__file__).with_name("economy.md")
MAX_ROUNDS = 200
MAX_TOOL_CALLS = 200
SYSTEM_PROMPT = (
    "You are an expert StarCraft II player. Choose a strategy to defeat your opponent within the time limit.\n\n"
    "Develop and verify your plan in planning.md using the supplied table. "
    "Work back from the forces you need at each stage to determine the income and production capacity required.\n\n"
    "Only policy.md is available during play. Follow its template, keep the headings and replace the placeholders "
    "with concise English instructions, one line per list item.\n\n"
    "Submit policy.md with submit_strategy.\n\n"
    "Gameplay platform reference\n\n"
)
USER_PROMPT = (
    "Public match settings and starting state\n{match}"
    "\n\n{economy}"
    "\n\nPlanning template (planning.md)\n{planning_template}"
    "\n\nPolicy template\n{template}"
    "\n\nGameplay tool reference\n{tools}"
    "\n\nWorkspace references\nreference/platform.md\nreference/public_match.json\n"
    "reference/economy.md\nreference/planning_template.md\nreference/policy_template.md\nreference/gameplay_tools.json"
)


class InitializationFailed(RuntimeError):
    """A separate strategy session did not submit a usable policy."""


def metadata(*, strategic_guidance=False, thinking_requested=False):
    return {"max_model_rounds": MAX_ROUNDS, "max_tool_calls": MAX_TOOL_CALLS,
            "thinking_requested": thinking_requested,
            **guidance_settings(strategic_guidance, text=PLANNING_GUIDANCE),
            "prompt_sha256": digest(SYSTEM_PROMPT + USER_PROMPT),
            "economy_reference_sha256": digest(ECONOMY_REFERENCE.read_text(encoding="utf-8")),
            "planning_template_sha256": digest(PLANNING_TEMPLATE.read_text(encoding="utf-8")),
            "template_sha256": digest(TEMPLATE.read_text(encoding="utf-8")),
            "gameplay_guidance_sha256": digest(POLICY_GUIDANCE)}


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _append(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def public_match(observation, snapshot, map_name=None):
    """Whitelist public opening facts; never serialize the experiment config."""
    if float(observation.game.game_time_seconds) > 1:
        raise InitializationFailed("Initial strategy must be generated before gameplay advances")
    manifest = snapshot["manifest"]
    result = {
        "own_race": observation.game.race, "enemy_race": observation.game.enemy_race,
        "game_version": manifest["game_version"], "base_build": manifest.get("base_build"),
        "data_version": manifest.get("data_version"), "ruleset": manifest.get("ruleset"),
        "game_time_limit_seconds": observation.game.game_time_limit_seconds,
        "maximum_total_supply": 200,
        "starting_state": {
            "game_time_seconds": observation.game.game_time_seconds,
            "economy": observation.economy.to_dict(),
            "workers": dict(observation.own_forces.workers),
            "army": dict(observation.own_forces.army),
            "support": dict(observation.own_forces.support),
            "ready_buildings": dict(observation.buildings),
        },
    }
    if map_name is not None:
        result["map_name"] = map_name
    return result


class InitializationStage:
    def __init__(self, workspace, snapshot, race, gameplay_specs):
        self.snapshot, self.race = snapshot, race
        self.files = WorkspaceFiles(workspace)
        self.tool_specs = tuple(s for s in gameplay_specs if s.kind == "knowledge") + (
            production_spec(), *file_tool_specs(), submission_spec(),
        )
        self.submission = Submission(self.files, race=race, tool_names={s.name for s in gameplay_specs})
        self.specs = {s.name: s for s in self.tool_specs}
        self.adapter = LLMAdapter(race=race)
        self._production_batches = set()
        self._last_calculation = None

    def no_tools_message(self, response):
        return "Continue using the available tools. Finish by submitting the completed policy.md."

    def validate_calls(self, calls):
        # Only interrupt a loop of identical, already answered calculation rounds.
        if calls and all(c.get("name") == "calculate_production" for c in calls):
            batch = tuple(sorted(json.dumps(c["arguments"], sort_keys=True) for c in calls))
            if batch == self._last_calculation and self._production_batches.issuperset(batch):
                return ("These calculations have already succeeded with identical inputs. "
                        "Use the previous totals to write or revise your plan and policy. "
                        "Only recalculate when the proposed work changes.")
            self._last_calculation = batch
        else:
            self._last_calculation = None
        return None

    def call_tool(self, call):
        try:
            if self.submission.accepted:
                raise ValueError("Stage already completed; no further operation was executed")
            spec = self.specs.get(call.name)
            if spec is None:
                raise ValueError("Tool is not available in this stage")
            problem = validate_tool_arguments(spec, call.arguments)
            if problem:
                raise ValueError(problem)
            if spec.kind == "knowledge":
                with game_data(self.snapshot):
                    data = run_query(call.name, call.arguments, race=self.race)
                if data.get("error"):
                    raise ValueError(str(data["error"]))
            elif call.name == "calculate_production":
                with game_data(self.snapshot):
                    data = calculate_production(call.arguments, self.race)
            elif call.name == "submit_strategy":
                with game_data(self.snapshot):
                    data = self.submission.execute(call.arguments["path"])
            else:
                data = self.files.execute(call.name, call.arguments)
            return ToolResult(status="ok", data=data)
        except (ValueError, OSError) as error:
            return ToolResult(status="rejected", data={"error": {
                "code": type(error).__name__, "message": str(error)}})

    def render_result(self, call, result):
        spec = self.specs.get(call.name)
        if spec and spec.kind == "knowledge" and result.status == "ok":
            with game_data(self.snapshot):
                return "Status: ok\n" + self.adapter.render_tool_result(call, result)
        payload = {"status": result.status, "data": result.data}
        if call.name == "calculate_production" and result.status == "ok":
            key = json.dumps(call.arguments, sort_keys=True)
            if key in self._production_batches:
                payload["data"] = {k: v for k, v in result.data.items() if k != "items"}
                payload["note"] = "Repeated batch. The totals are unchanged."
            self._production_batches.add(key)
        return json.dumps(payload, ensure_ascii=False)

    def completed(self, call, result):
        return bool(call.name == "submit_strategy" and result.status == "ok"
                    and self.submission.accepted)


def run_initialization(request, call_llm, directory, *, episode_instance,
                       api_attempts=5, retry_delay=1, verbose=True, map_name=None,
                       strategic_guidance=False, thinking_requested=False):
    """Run a fresh bounded session without advancing or staging gameplay."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    workspace = directory / "workspace"
    reference = workspace / "reference"
    reference.mkdir(parents=True)
    snapshot = bound_snapshot()
    match = public_match(request.observation, snapshot, map_name)
    economy = ECONOMY_REFERENCE.read_text(encoding="utf-8")
    planning_template = PLANNING_TEMPLATE.read_text(encoding="utf-8")
    template = TEMPLATE.read_text(encoding="utf-8")
    race = match["own_race"]
    with game_data(snapshot):
        contract = render_prompt(planning_prompt_parts(race, strategic_guidance=strategic_guidance))
        knowledge = record_fields()
    gameplay = tool_schemas([s for s in request.tool_specs if s.kind != "knowledge"])
    messages = [{"role": "system", "content": SYSTEM_PROMPT + contract},
                {"role": "user", "content": USER_PROMPT.format(
                    match=json.dumps(match, ensure_ascii=False), economy=economy,
                    planning_template=planning_template, template=template,
                    tools=json.dumps(gameplay, ensure_ascii=False))}]
    stage = InitializationStage(workspace, snapshot, race, request.tool_specs)
    (reference / "economy.md").write_text(economy, encoding="utf-8")
    (reference / "planning_template.md").write_text(planning_template, encoding="utf-8")
    (reference / "policy_template.md").write_text(template, encoding="utf-8")
    (reference / "platform.md").write_text(contract, encoding="utf-8")
    _json(reference / "public_match.json", match)
    _json(reference / "gameplay_tools.json", gameplay)
    _json(directory / "config.json", {"episode_instance": episode_instance,
          **metadata(strategic_guidance=strategic_guidance, thinking_requested=thinking_requested),
          "knowledge": knowledge, "public_match": match, "max_api_attempts": api_attempts,
          "initial_messages_sha256": digest(json.dumps(messages, ensure_ascii=False))})
    attempts = []

    def record_attempt(round_number, attempt, response):
        row = {"episode_instance": episode_instance, "round": round_number, "attempt": attempt,
               **{k: deepcopy(v) for k, v in response.items() if k != "actual_messages"}}
        attempts.append(row)
        _append(directory / "model_calls.jsonl", row)

    runtime = AgentRuntime(call_llm, messages=messages, max_api_attempts=api_attempts,
                           api_retry_delay_seconds=retry_delay, max_tool_rounds=MAX_ROUNDS,
                           max_tool_calls=MAX_TOOL_CALLS, verbose=verbose, thinking_requested=thinking_requested,
                           session_scope="initialization", on_attempt=record_attempt,
                           on_tool=lambda event: _append(directory / "tool_events.jsonl", event),
                           on_round=lambda current, _result: _json(directory / "session.json", {
                               "episode_instance": episode_instance, "scope": "initialization",
                               "messages": current.messages}))
    started = time.monotonic()
    status = "failed"
    try:
        if verbose:
            print("\n[Initial strategy generation]", flush=True)
        result = runtime.run(stage)
        status = result.status
        if status != "completed" or not stage.submission.accepted:
            raise InitializationFailed(f"Initial strategy session failed: {status}")
        policy = (workspace / "policy.md").read_text(encoding="utf-8")
        (directory / "policy.md").write_text(policy, encoding="utf-8")
        _json(directory / "submission.json", stage.submission.accepted)
        if verbose:
            print("\n[Initial strategy submitted]\n" + policy, flush=True)
        return {"policy": policy, "sha256": stage.submission.accepted["sha256"],
                "directory": str(directory)}
    finally:
        _json(directory / "session.json", {"episode_instance": episode_instance,
              "scope": "initialization", "messages": runtime.messages})
        _json(directory / "summary.json", {"episode_instance": episode_instance,
              "status": status, "model_rounds": runtime.model_rounds,
              "api_calls": runtime.api_calls, "tool_calls": runtime.tool_calls,
              "elapsed_seconds": time.monotonic() - started,
              "attempt_usage": [a.get("usage") or {} for a in attempts]})
