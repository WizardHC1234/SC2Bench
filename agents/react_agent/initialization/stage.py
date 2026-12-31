"""Initial strategy generation adapted from SC2Bench-Agentic's initialization stage.

The live opening and bound game data replace its old fixed scenario. Only the
submitted policy crosses into the gameplay conversation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import time

from agents.react_agent.prompts import (
    PLANNING_GUIDANCE, POLICY_GUIDANCE, gameplay_tool_schemas, guidance_settings, planning_prompt_parts,
)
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
    "You are an expert StarCraft II player. Prepare one strategy for repeated matches under the public settings below.\n\n"
    "{strategy_review}"
    "Develop and verify your plan in planning.md using the supplied table. "
    "Write policy.md from that plan using the supplied headings, concise English and one line per list item. "
    "Only policy.md is available during play. {final_review}Submit it with submit_strategy.\n\n"
)
TERRAN_STRATEGY_REVIEW = (
    "Choose how to win this matchup within the time limit using the available controls. "
    "Work back from the forces you need at each stage to plan income, production capacity and technology. "
    "Time expansion and research to sustain army growth. "
    "Use the knowledge tools to verify game data as needed.\n\n"
    "Focus policy.md on stage goals, production priorities and key strategic decisions. "
    "Leave individual order sizes and the timing of each decision to the player responding to live conditions.\n\n"
)
TERRAN_FINAL_REVIEW = "Review both drafts together and revise either as needed. "
USER_PROMPT = (
    "Public match settings and starting state\n{match}"
    "\n\n{economy}"
    "\n\nPlanning template (planning.md)\n{planning_template}"
    "\n\nPolicy template\n{template}"
    "\n\nControls available once the match starts\n{tools}"
    "\nMatch reference: reference/platform.md (observations and interaction), "
    "reference/gameplay_tools.json (full tool parameters)."
)


class InitializationFailed(RuntimeError):
    """A separate strategy session did not submit a usable policy."""


def planning_prompt(race):
    return SYSTEM_PROMPT.format(strategy_review=TERRAN_STRATEGY_REVIEW if race == "terran" else "",
                                final_review=TERRAN_FINAL_REVIEW if race == "terran" else "")


def templates(race):
    prefix = "terran_" if race == "terran" else ""
    return tuple(path.with_name(prefix + path.name).read_text(encoding="utf-8")
                 for path in (PLANNING_TEMPLATE, TEMPLATE))


def metadata(*, strategic_guidance=False, thinking_requested=False, model_name=None, race="terran"):
    planning, policy = templates(race)
    return {"max_model_rounds": MAX_ROUNDS, "max_tool_calls": MAX_TOOL_CALLS,
            **({"model": model_name} if model_name else {}),
            "thinking_requested": thinking_requested,
            **guidance_settings(strategic_guidance, text=PLANNING_GUIDANCE),
            "prompt_sha256": digest(planning_prompt(race) + USER_PROMPT),
            "economy_reference_sha256": digest(ECONOMY_REFERENCE.read_text(encoding="utf-8")),
            "planning_template_sha256": digest(planning),
            "template_sha256": digest(policy),
            "gameplay_guidance_sha256": digest(POLICY_GUIDANCE)}


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _append(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def _planning_receipt(data):
    """Show the model one row per checkpoint. Keep the raw columns in the logs."""
    visible = dict(data)
    times = visible.pop("milestone_times")
    army = visible.pop("army_supply_by_row")
    total = visible.pop("supply_by_row")
    cap = visible.pop("supply_cap_by_row")
    costs = {c["end"]: f"{c['minerals']}/{c['gas']}" for c in visible.pop("interval_costs", [])}
    lines = ["Time | SCVs | Army supply | Used / capacity | New work (minerals / gas)"]
    for time, troops, used, provided in zip(times, army, total, cap):
        cost = costs.get(time, "-") if times.count(time) == 1 else "-"
        lines.append(f"{time} | {used - troops:g} | {troops:g} | {used:g}/{provided:g} | {cost}")
    visible["milestones"] = "\n".join(lines)
    return visible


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
    def __init__(self, workspace, snapshot, race, gameplay_specs, *, match=None):
        self.snapshot, self.race = snapshot, race
        self.files = WorkspaceFiles(workspace)
        self.tool_specs = tuple(s for s in gameplay_specs if s.kind == "knowledge") + (
            production_spec(), *file_tool_specs(), submission_spec(race),
        )
        self.submission = Submission(self.files, race=race, tool_names={s.name for s in gameplay_specs}, match=match)
        self.specs = {s.name: s for s in self.tool_specs}
        self.adapter = LLMAdapter(race=race)
        self._production_batches = {}
        self._last_calculation = {}
        self._same_estimates = 0
        self._final_supply = None
        self._redraft_plan = False
        self._planning_write = None

    def no_tools_message(self, response):
        return "Continue using the available tools. Finish by submitting the completed policy.md."

    def _write_plan(self):
        write = self.specs["write_file"]
        params = deepcopy(write.parameters)
        params["properties"]["path"] = {"type": "string", "enum": ["planning.md"]}
        self._planning_write = replace(write, parameters=params)
        return (self._planning_write,)

    def tools_after(self, calls, *, paused=()):
        """One drafting turn after repeated estimates or a recurring invalid row."""
        previous = self._last_calculation
        self._last_calculation = {}
        self._planning_write = None
        redraft, self._redraft_plan = self._redraft_plan, False
        if paused or not calls or any(c.get("name") != "calculate_production" for c in calls):
            self._same_estimates = 0
            if redraft and calls and not paused:
                return self._write_plan()
            return self.tool_specs
        for call in calls:
            key = json.dumps(call["arguments"], sort_keys=True)
            if key not in self._production_batches:
                self._last_calculation = {}
                self._same_estimates = 0
                return self.tool_specs
            self._last_calculation[key] = call["arguments"]
        self._same_estimates = self._same_estimates + 1 if previous == self._last_calculation else 1
        if self._same_estimates >= 3 and self.race == "terran":
            if self.files.path("planning.md").is_file():
                actions = ["edit_file", "write_file"]
                if self.files.path("policy.md").is_file():
                    actions.append("submit_strategy")
                return tuple(self.specs[name] for name in actions)
            return self._write_plan()
        return self.tool_specs

    def call_tool(self, call):
        try:
            if self.submission.accepted:
                raise ValueError("Stage already completed; no further operation was executed")
            spec = self.specs.get(call.name)
            if spec is None:
                raise ValueError("Tool is not available in this stage")
            if call.name == "write_file" and self._planning_write:
                spec = self._planning_write
            problem = validate_tool_arguments(spec, call.arguments)
            if problem:
                raise ValueError(problem)
            if spec.kind == "knowledge":
                with game_data(self.snapshot):
                    data = run_query(call.name, call.arguments, race=self.race)
                if data.get("error"):
                    raise ValueError(str(data["error"]))
            elif call.name == "calculate_production":
                # Only successful calculations within this fixed race and snapshot are reusable.
                key = json.dumps(call.arguments, sort_keys=True)
                if key in self._production_batches:
                    return ToolResult(status="ok", data={**deepcopy(self._production_batches[key]), "cached": True})
                with game_data(self.snapshot):
                    data = calculate_production(call.arguments, self.race)
                self._production_batches[key] = deepcopy(data)
            elif call.name == "submit_strategy":
                with game_data(self.snapshot):
                    data = self.submission.execute(call.arguments["path"])
            else:
                data = self.files.execute(call.name, call.arguments)
                if (data.get("written") or data.get("unchanged")) and data["path"] in ("planning.md", "policy.md"):
                    with game_data(self.snapshot):
                        data.update(self.submission.preview(data["path"]))
                    if data["path"] == "planning.md":
                        self._redraft_plan = data.pop("redraft_plan", False)
                        self._final_supply = None
                        if self.race == "terran" and data.get("army_supply_by_row"):
                            total = data["supply_by_row"][-1]
                            army = data["army_supply_by_row"][-1]
                            self._final_supply = (total - army, army, data["supply_cap_by_row"][-1])
            return ToolResult(status="ok", data=data)
        except (ValueError, OSError) as error:
            # Absolute paths can disclose experiment names and opponent settings.
            if isinstance(error, FileNotFoundError):
                message = "File not found in this workspace. Create a new draft with write_file."
            elif isinstance(error, OSError):
                message = error.strerror or "Workspace file operation failed."
            else:
                message = str(error)
            return ToolResult(status="rejected", data={"error": {
                "code": type(error).__name__, "message": message}})

    def _estimate_receipt(self, args, data):
        """Keep full calculations in the trace. Draft values never enter the arithmetic cache."""
        visible, note = data, None
        if data.get("cached"):
            note = "Repeated batch. The totals are unchanged."
            visible = {k: v for k, v in data.items() if k not in ("items", "cached")}
            if json.dumps(args, sort_keys=True) in self._last_calculation:
                visible = {k: data[k] for k in ("minerals", "gas", "additional_supply", "added_supply_capacity")}
                if self._final_supply:
                    workers, army, cap = self._final_supply
                    saved = f"Saved final row: {workers:g} workers + {army:g} army = {workers + army:g} supply, capacity {cap:g}."
                    if data["additional_supply"] and "scv" not in data["items"]:
                        batch = data["additional_supply"]
                        note = (f"Same inputs and estimates. The listed units use {batch:g} supply. If these are the "
                                f"full army, including the final {workers:g} workers from planning.md gives "
                                f"{workers + batch:g}/200. The current drafts are unchanged. ")
                        if self.files.path("policy.md").is_file():
                            note += "Review the roster and supply capacity in both drafts, then submit."
                        else:
                            note += "Check the final row before writing policy.md."
                        if self._same_estimates >= 2:
                            note += f" {saved} Use edit_file to revise an entry."
                        return note
                    note += " " + saved
                else:
                    note += " Use the previous estimates to check planning.md."
        elif "window_seconds" in args and any(
            dict(old, window_seconds=args["window_seconds"]) == args for old in self._last_calculation.values()
        ):
            seconds = args["window_seconds"]
            visible = {"window_seconds": seconds, "queue_bounds": data["queue_bounds"]}
            note = "Only the time window changed. Costs, supply and workload are unchanged."
            excess = max((v.get("single_job_exceeds_window_by_seconds", 0)
                          for v in data["queue_bounds"].values()), default=0)
            if excess:
                note += f" At least one job needs {seconds + excess:g} seconds even with unlimited slots."
        payload = {"status": "ok", "data": visible}
        if note:
            payload["note"] = note
        return json.dumps(payload, ensure_ascii=False)

    def render_result(self, call, result):
        spec = self.specs.get(call.name)
        if spec and spec.kind == "knowledge" and result.status == "ok":
            with game_data(self.snapshot):
                return "Status: ok\n" + self.adapter.render_tool_result(call, result)
        payload = {"status": result.status, "data": result.data}
        if call.name == "edit_file" and result.status == "ok":
            payload["data"] = {k: v for k, v in result.data.items() if k not in ("old_text", "new_text")}
        if call.name in ("write_file", "edit_file") and "milestone_times" in payload["data"]:
            payload["data"] = _planning_receipt(payload["data"])
        if call.name in ("write_file", "edit_file") and result.data.get("unchanged"):
            payload["data"] = {k: v for k, v in payload["data"].items()
                               if k in ("path", "unchanged", "validation_issue", "supply_issue", "notes",
                                        "budget_notes", "next_step", "supply", "supply_cap", "review_row")}
            payload["note"] = ("File unchanged." if "review_row" in payload["data"] else
                               "File unchanged. Use edit_file to correct individual entries.")
        if call.name == "calculate_production" and result.status == "ok":
            return self._estimate_receipt(call.arguments, result.data)
        return json.dumps(payload, ensure_ascii=False)

    def completed(self, call, result):
        return bool(call.name == "submit_strategy" and result.status == "ok"
                    and self.submission.accepted)


def run_initialization(request, call_llm, directory, *, episode_instance,
                       api_attempts=5, retry_delay=1, verbose=True, map_name=None,
                       strategic_guidance=False, thinking_requested=False, model_name=None,
                       public_settings=None):
    """Run a fresh bounded session without advancing or staging gameplay."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    workspace = directory / "workspace"
    reference = workspace / "reference"
    reference.mkdir(parents=True)
    snapshot = bound_snapshot()
    match = public_settings if public_settings is not None else public_match(request.observation, snapshot, map_name)
    economy = ECONOMY_REFERENCE.read_text(encoding="utf-8")
    race = match["own_race"]
    planning_template, template = templates(race)
    with game_data(snapshot):
        parts = planning_prompt_parts(race, strategic_guidance=strategic_guidance)
        contract = render_prompt(parts)
        knowledge = record_fields()
    # Keep turn-by-turn instructions in the match reference, outside the planning task.
    context = [parts.role_and_objective, "Game basics\n" + parts.game_rules,
               "Platform execution model\n" + parts.execution_rules]
    if parts.strategic_guidance:
        context.append("Strategic guidance\n" + parts.strategic_guidance)
    controls = [s for s in request.tool_specs if s.kind != "knowledge"]
    gameplay = gameplay_tool_schemas(controls)
    messages = [{"role": "system", "content": planning_prompt(race) + "\n\n".join(context)},
                {"role": "user", "content": USER_PROMPT.format(
                    match=json.dumps(match, ensure_ascii=False), economy=economy,
                    planning_template=planning_template, template=template,
                    tools="\n".join(f"- {s.name} — {s.description}" for s in controls))}]
    stage = InitializationStage(workspace, snapshot, race, request.tool_specs, match=match)
    (reference / "economy.md").write_text(economy, encoding="utf-8")
    (reference / "planning_template.md").write_text(planning_template, encoding="utf-8")
    (reference / "policy_template.md").write_text(template, encoding="utf-8")
    (reference / "platform.md").write_text(contract, encoding="utf-8")
    _json(reference / "public_match.json", match)
    _json(reference / "gameplay_tools.json", gameplay)
    _json(directory / "config.json", {"episode_instance": episode_instance,
          **metadata(race=race, strategic_guidance=strategic_guidance, thinking_requested=thinking_requested,
                     model_name=model_name),
          "knowledge": knowledge, "public_match": match, "max_api_attempts": api_attempts,
          "initial_messages_sha256": digest(json.dumps(messages, ensure_ascii=False))})
    attempts = []

    def record_attempt(round_number, attempt, response):
        row = {"episode_instance": episode_instance, "round": round_number, "attempt": attempt,
               **{k: deepcopy(v) for k, v in response.items() if k != "actual_messages"}}
        if len(runtime._sent_tools) != len(stage.tool_specs):
            row["available_tools"] = [t["function"]["name"] for t in runtime._sent_tools]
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
