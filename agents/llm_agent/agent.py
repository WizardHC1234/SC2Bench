"""Session state and tool loop for the example SC2Bench LLM agent."""
from __future__ import annotations


import inspect
from copy import deepcopy
import json
import math
import time
from http.client import HTTPException
from typing import Any, Callable, Mapping, Optional
from uuid import uuid4

from sc2bench_env.adapters.llm import LLMAdapter
from sc2bench_env.interface.agent import AgentInput, AgentStopped, AgentTurn
from sc2bench_env.interface.feedback import Feedback
from sc2bench_env.interface.tools import (
    ACTION_TOOLS,
    KNOWLEDGE_TOOLS,
    READ_TOOLS,
    ToolCall,
)

from .client import make_llm_call
from .config import (
    SAFE_API_ERROR_TYPES,
    llm_api_key,
    llm_base_url,
    llm_model,
)
from .prompts import (
    MAX_TOOL_ROUNDS,
    MIXED_REPLY_HINT,
    NO_TOOL_HINT,
    QUERY_AFTER_ACTIONS_HINT,
    READY_TEXT_HINT,
    example_prompt_parts,
)
from .skills import DEFAULT_SKILL, load_skill, skill_race
from .tools import tool_schemas


class InvalidDecisionLimit(AgentStopped):
    def __init__(self, message: str = "consecutive invalid decisions") -> None:
        super().__init__("invalid_decision_limit")


CONVERSATION_MODES = ("full_session", "per_decision")


def _print_block(title: str, content: str) -> None:
    print(f"\n[{title}]\n{content}", flush=True)


def _pretty_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _tool_query_title(name: str) -> str:
    if name in KNOWLEDGE_TOOLS:
        return "Knowledge query"
    if name in READ_TOOLS:
        return "Read query"
    return "Tool call"


def _optional_usage_token(usage: Mapping[str, Any], *names: str) -> Optional[int]:
    for name in names:
        if name not in usage:
            continue
        value = usage.get(name)
        if type(value) is int and value >= 0:
            return value
        return None
    return None


def _model_call(response: Mapping[str, Any]) -> dict[str, Any]:
    """One provider attempt. Token fields stay null when the provider omits them."""
    usage = response.get("usage") if isinstance(response.get("usage"), Mapping) else {}
    latency = response.get("latency_seconds")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        latency = None
    model = response.get("model")
    result = {
        "call_id": uuid4().hex,
        "role": "main",
        "model": model if isinstance(model, str) and model else None,
        "status": "ok",
        "input_tokens": _optional_usage_token(usage, "prompt_tokens", "input_tokens"),
        "output_tokens": _optional_usage_token(usage, "completion_tokens", "output_tokens"),
        "latency_seconds": None if latency is None else float(latency),
    }
    calls = response.get("tool_calls")
    repairs = [{"tool": call.get("name"), "tool_call_id": call.get("id"), **call["argument_repairs"]}
               for call in calls if isinstance(call, Mapping)
               and isinstance(call.get("argument_repairs"), Mapping)] if isinstance(calls, list) else []
    if repairs:
        result["tool_argument_repairs"] = repairs
    return result


class LLMAgent:
    """One instance serves one episode and keeps that episode's messages."""

    def __init__(
        self, call_llm: Callable[..., dict[str, Any]],
        *, max_api_attempts: int = 3, api_retry_delay_seconds: float = 1.0,
        max_consecutive_rejections: int = 3, thinking_requested: bool = False,
        verbose: bool = True, skill_name: Optional[str] = DEFAULT_SKILL,
        conversation_mode: str = "full_session",
        max_tool_rounds: int = MAX_TOOL_ROUNDS,
    ) -> None:
        if (type(max_api_attempts) is not int or max_api_attempts < 1
                or not math.isfinite(api_retry_delay_seconds) or api_retry_delay_seconds < 0
                or type(max_consecutive_rejections) is not int or max_consecutive_rejections < 1
                or type(max_tool_rounds) is not int or max_tool_rounds < 1):
            raise ValueError(
                "invalid external Agent retry, rejection, or tool-round limits")
        if conversation_mode not in CONVERSATION_MODES:
            raise ValueError(
                f"conversation_mode must be one of {CONVERSATION_MODES}")
        self.call_llm = _require_tools(call_llm)
        self.max_api_attempts = max_api_attempts
        self.api_retry_delay_seconds = api_retry_delay_seconds
        self.max_consecutive_rejections = max_consecutive_rejections
        self.thinking_requested = thinking_requested
        self.verbose = verbose
        self.conversation_mode = conversation_mode
        self.max_tool_rounds = max_tool_rounds
        loaded_skill = load_skill(skill_name)
        self.skill_name = loaded_skill[0] if loaded_skill else None
        self.skill_text = loaded_skill[1] if loaded_skill else ""
        self.messages: list[dict[str, Any]] = []
        self.rejected = 0

    def __call__(self, request: AgentInput) -> AgentTurn:
        self._append_turn_input(request)
        if request.feedback is not None:
            reasons = [str(event.get("reason", "unknown"))
                       for event in request.feedback.events
                       if event.get("type") == "decision_rejected"]
            if reasons:
                self.rejected += 1
                if self.rejected >= self.max_consecutive_rejections:
                    raise InvalidDecisionLimit("consecutive invalid decisions")
            else:
                self.rejected = 0

        if self.verbose:
            for message in self.messages[-1:]:
                if message.get("role") == "user":
                    _print_block("Agent input", message.get("content") or "")

        schemas = tool_schemas(request.tool_specs)
        self._sent_tools = schemas
        race = str(request.observation.game.race or "terran").strip().lower()
        adapter = LLMAdapter(race=race)
        failures: list[dict[str, Any]] = []
        decision_calls: list[dict[str, Any]] = []
        last_attempt = 1
        last_response: dict[str, Any] = {}
        phase = "querying"
        query_names, action_names = _tool_roles(request.tool_specs)
        for _round in range(self.max_tool_rounds):
            response, attempt, round_failures = self._complete_once(schemas)
            last_response = response
            last_attempt = attempt
            failures.extend(round_failures)
            if response.get("error"):
                context = {"agent_calls": decision_calls} if decision_calls else None
                return AgentTurn(context, call_failures=tuple(failures),
                                 stop_after_call_failures=True)
            decision_calls.append(_model_call(response))
            tool_calls = list(response.get("tool_calls") or [])
            content = response.get("content") or ""
            if not tool_calls:
                hint = READY_TEXT_HINT if phase == "ready_to_advance" else NO_TOOL_HINT
                self.messages.append(
                    {"role": "assistant", "content": content})
                if self.verbose:
                    _print_block("Model reply", content or "(empty)")
                    _print_block("Tool reminder", hint)
                self.messages.append({"role": "user", "content": hint})
                continue
            kind, problem = _classify_reply(phase, tool_calls, query_names, action_names)
            self.messages.append(
                self._assistant_tool_message(content, tool_calls))
            if self.verbose:
                if content:
                    _print_block("Model note", content)
            if problem:
                if self.verbose:
                    print(
                        f"Tool round {_round + 1}: submitted none; "
                        f"provider returned {len(tool_calls)} call(s)",
                        flush=True,
                    )
                    _print_block("Tool reminder", problem)
                self._reject_tool_reply(tool_calls, problem)
                continue
            if kind == "actions":
                phase = "acting"
            if self.verbose:
                submitted_name = ", ".join(
                    str(call.get("name") or "") for call in tool_calls)
                print(
                    f"Tool round {_round + 1}: submitted {submitted_name}; "
                    f"provider returned {len(tool_calls)} call(s)",
                    flush=True,
                )
            ready = False
            for index, call in enumerate(tool_calls):
                call_id = str(call.get("id") or f"call_{len(self.messages)}_{index}")
                name = str(call.get("name") or "")
                arguments = call.get("arguments") if isinstance(
                    call.get("arguments"), dict) else {}
                tool_call = ToolCall(name, dict(arguments))
                if self.verbose and name not in {"advance"}:
                    _print_block(
                        _tool_query_title(name),
                        f"{name} {_pretty_json(arguments)}",
                    )
                result = request.call_tool(tool_call)
                rendered_result = adapter.render_tool_result(tool_call, result)
                if self.verbose:
                    _print_block("Tool result", rendered_result)
                self.messages.append({
                    "role": "tool", "tool_call_id": call_id,
                    "content": rendered_result,
                })
                ready = result.status == "decision_ready"
            if kind == "actions":
                phase = "ready_to_advance"
            if ready:
                context = self._turn_context(
                    response, request, last_attempt, failures)
                context["agent_calls"] = list(decision_calls)
                if self.verbose:
                    print(
                        f"LLM game_seconds={request.observation.game.game_time_seconds:.1f} "
                        f"attempt={last_attempt} decision_ready=True",
                        flush=True,
                    )
                return AgentTurn(context, call_failures=tuple(failures))
        context = self._turn_context(
            last_response, request, last_attempt, failures,
        )
        context["agent_calls"] = list(decision_calls)
        raise AgentStopped("tool_round_limit", agent_context=context)

    def _complete_once(self, schemas: list[dict[str, Any]]) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
        response: dict[str, Any] = {}
        failures: list[dict[str, Any]] = []
        attempt = 1
        for attempt in range(1, self.max_api_attempts + 1):
            started = time.perf_counter()
            try:
                response = self._invoke_llm(schemas)
                if not isinstance(response, dict):
                    raise TypeError(
                        "LLM callback must return a response dictionary")
            except Exception as error:
                response = {
                    "error": type(error).__name__,
                    "retryable": isinstance(error, (OSError, HTTPException)),
                    "latency_seconds": time.perf_counter() - started,
                }
            if not response.get("error"):
                break
            error_type = response.get("error")
            status = response.get("http_status")
            failures.append({
                "messages": deepcopy(self.messages), "tools": deepcopy(self._sent_tools),
                "session_scope": (
                    "decision" if self.conversation_mode == "per_decision" else "episode"
                ),
                "assistant_content": "",
                "model": response.get("model", llm_model()),
                "thinking_requested": self.thinking_requested,
                "latency_seconds": response.get("latency_seconds", 0),
                "api_failed": True, "api_attempt": attempt,
                "api_error_type": error_type if isinstance(error_type, str)
                and error_type in SAFE_API_ERROR_TYPES else "unknown",
                "api_http_status": status if type(status) is int and 100 <= status <= 599 else None,
                "api_retryable": bool(response.get("retryable", True)),
            })
            failure = failures[-1]
            print(
                f"LLM API attempt {attempt}/{self.max_api_attempts} failed: "
                f"{failure['api_error_type']}; HTTP={failure['api_http_status'] or 'n/a'}; "
                f"retryable={failure['api_retryable']}",
                flush=True,
            )
            if attempt == self.max_api_attempts or not response.get("retryable", True):
                return response, attempt, failures
            retry_after = response.get("retry_after_seconds")
            if isinstance(retry_after, bool) or not isinstance(retry_after, (int, float)):
                retry_after = 0
            if self.api_retry_delay_seconds or retry_after:
                backoff = self.api_retry_delay_seconds * (2 ** (attempt - 1))
                time.sleep(min(60.0, max(backoff, float(retry_after))))
        return response, attempt, failures

    def _invoke_llm(self, schemas: list[dict[str, Any]]) -> dict[str, Any]:
        messages = [dict(message) for message in self.messages]
        return self.call_llm(messages, tools=schemas)

    def _assistant_tool_message(
        self, content: str, tool_calls: list[dict[str, Any]],
    ) -> dict[str, Any]:
        serialized = []
        for index, call in enumerate(tool_calls):
            arguments = call.get("arguments") if isinstance(
                call.get("arguments"), dict) else {}
            serialized.append({
                "id": str(call.get("id") or f"call_{len(self.messages)}_{index}"),
                "type": "function",
                "function": {
                    "name": str(call.get("name") or ""),
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            })
        return {"role": "assistant", "content": content or None, "tool_calls": serialized}

    def _turn_context(
        self, response: Mapping[str, Any], request: AgentInput, attempt: int,
        failures: list[dict[str, Any]],
    ) -> dict[str, Any]:
        _ = request, failures
        content = response.get("content") or ""
        return {
            "messages": [dict(message) for message in self.messages],
            "tools": list(self._sent_tools),
            "session_scope": (
                "decision" if self.conversation_mode == "per_decision" else "episode"
            ),
            "assistant_content": content,
            "model": response.get("model", llm_model()),
            "usage": response.get("usage") or {},
            "finish_reason": response.get("finish_reason") or "",
            "thinking_requested": response.get("thinking_requested", self.thinking_requested),
            "latency_seconds": response.get("latency_seconds", 0),
            "api_attempt": attempt,
        }

    def _reject_tool_reply(self, tool_calls: list[dict[str, Any]], reason: str) -> None:
        for index, call in enumerate(tool_calls):
            call_id = str(call.get("id") or f"call_{len(self.messages)}_{index}")
            self.messages.append({
                "role": "tool", "tool_call_id": call_id,
                "content": f"status: not_submitted\nreason: {reason}",
            })

    def _append_turn_input(self, request: AgentInput) -> None:
        race = str(request.observation.game.race or "terran").strip().lower()
        if self.skill_name:
            expected_race = skill_race(self.skill_name)
            if race != expected_race:
                raise ValueError(
                    f"skill {self.skill_name!r} requires race {expected_race!r}, "
                    f"but the episode race is {race!r}"
                )
        adapter = LLMAdapter(example_prompt_parts(race), race=race)
        rendered_request = request
        if (
            self.conversation_mode == "per_decision"
            and request.feedback is not None
            and request.feedback.receipts_delivered
        ):
            feedback = Feedback(
                receipts=list(request.feedback.receipts),
                events=list(request.feedback.events),
                name_normalizations=list(request.feedback.name_normalizations),
                receipts_delivered=False,
            )
            rendered_request = AgentInput(
                request.observation, feedback, request.tool_specs, request.call_tool,
            )
        user = {"role": "user", "content": adapter.render_input(rendered_request)}
        if self.conversation_mode == "per_decision":
            # Query/action rounds inside this decision still share context. The
            # next game decision starts from the platform prompt and its current
            # observation/feedback instead of replaying the entire match.
            self.messages = []
        if not self.messages:
            content = adapter.system_prompt().rstrip()
            if self.skill_text:
                content += (
                    f"\n\n[Agent Skill: {self.skill_name}]\n"
                    f"{self.skill_text}\n"
                )
            self.messages = [{"role": "system", "content": content}, user]
            return
        self.messages.append(user)


def _tool_roles(tool_specs) -> tuple[set[str], set[str]]:
    """Use this episode's tools. Race abilities are actions even when absent from the shared list."""
    queries: set[str] = set()
    actions: set[str] = set()
    for spec in tool_specs:
        name = str(getattr(spec, "name", "") or "")
        kind = str(getattr(spec, "kind", "") or "")
        if not name or name == "advance":
            continue
        if kind in {"read", "knowledge"} or name in KNOWLEDGE_TOOLS or name in READ_TOOLS:
            queries.add(name)
        elif kind == "action" or name in ACTION_TOOLS:
            actions.add(name)
    return queries, actions


def _call_kind(name: str, queries: set[str], actions: set[str]) -> str:
    if name == "advance":
        return "advance"
    if name in queries or name in KNOWLEDGE_TOOLS or name in READ_TOOLS:
        return "query"
    if name in actions or name in ACTION_TOOLS:
        return "action"
    return "unknown"


def _classify_reply(
    phase: str, tool_calls: list[dict[str, Any]], queries: set[str], actions: set[str],
) -> tuple[str, Optional[str]]:
    """Accept a query batch, an action batch, or advance alone. Reject every other shape."""
    kinds = [_call_kind(str(call.get("name") or ""), queries, actions) for call in tool_calls]
    if phase == "ready_to_advance" and "query" in kinds:
        return "invalid", QUERY_AFTER_ACTIONS_HINT
    queries = kinds.count("query")
    actions = kinds.count("action")
    advances = kinds.count("advance")
    if advances == 1 and queries == 0 and actions == 0 and len(kinds) == 1:
        return "advance", None
    if queries and not actions and not advances and "unknown" not in kinds:
        return "query", None
    if actions and not queries and not advances and "unknown" not in kinds:
        return "actions", None
    return "invalid", MIXED_REPLY_HINT


def _require_tools(call_llm: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Adapt a test double that only accepts messages. Live providers must take tools."""
    try:
        signature = inspect.signature(call_llm)
    except (TypeError, ValueError):
        return call_llm
    parameters = list(signature.parameters.values())
    if any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters):
        return call_llm
    if "tools" in signature.parameters:
        return call_llm
    if any(item.kind == inspect.Parameter.VAR_POSITIONAL for item in parameters):
        return call_llm

    def adapted(messages, tools=None, **kwargs):
        return call_llm(messages)

    return adapted


def create_agent(call_llm=None, **agent_options) -> LLMAgent:
    """Return a new episode Agent. Inject call_llm in tests; otherwise use env or Commander defaults."""
    if call_llm is None:
        call_llm = make_llm_call(
            api_key=llm_api_key(),
            base_url=llm_base_url(),
            model=llm_model(),
        )
    return LLMAgent(call_llm, **agent_options)




def main(argv=None) -> int:
    """Run the example module entry point."""
    from .cli import main as cli_main

    return cli_main(argv)
