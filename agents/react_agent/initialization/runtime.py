"""Initialization session runtime reused from SC2Bench-Agentic.

Stages own input rendering, tool permissions and the meaning of completion.
A runtime owns one conversation; run() may yield at a gameplay decision boundary.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from http.client import HTTPException
import inspect
import json
import math
import time
from typing import Any, Callable, Mapping, Optional
from uuid import uuid4

from sc2bench_env.interface.tools import KNOWLEDGE_TOOLS, READ_TOOLS, ToolCall, ToolResult
from agents.llm_agent.config import SAFE_API_ERROR_TYPES, llm_model
from agents.llm_agent.prompts import MAX_TOOL_ROUNDS
from agents.llm_agent.tools import tool_schemas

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


@dataclass
class RunResult:
    status: str = "tool_round_limit"
    response: dict = field(default_factory=dict)
    attempt: int = 1
    failures: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    rounds: int = 0


class AgentRuntime:
    """One conversation and one shared execution mechanism for all stages."""

    def __init__(
        self, call_llm, *, messages=None, max_api_attempts=3,
        api_retry_delay_seconds=1.0, max_tool_rounds=MAX_TOOL_ROUNDS, max_tool_calls=200,
        thinking_requested=False, verbose=True, session_scope="stage",
        on_attempt=None, on_tool=None, on_round=None, project_messages=None,
    ):
        if (type(max_api_attempts) is not int or max_api_attempts < 1
                or type(max_tool_rounds) is not int or max_tool_rounds < 1
                or type(max_tool_calls) is not int or max_tool_calls < 1
                or not math.isfinite(api_retry_delay_seconds) or api_retry_delay_seconds < 0):
            raise ValueError("Invalid retry or model-round limits")
        self.call_llm = _require_tools(call_llm)
        self.messages = deepcopy(messages or [])
        self.max_api_attempts = max_api_attempts
        self.api_retry_delay_seconds = api_retry_delay_seconds
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls = max_tool_calls
        self.tool_calls = 0
        self.thinking_requested = thinking_requested
        self.verbose = verbose
        self.session_scope = session_scope
        self.on_attempt, self.on_tool, self.on_round = on_attempt, on_tool, on_round
        self.project_messages = project_messages
        self._sent_tools = []
        self.api_calls = 0
        self.model_rounds = 0

    def _complete_once(self, schemas, round_number):
        failures = []
        response = {}
        messages = self.project_messages(self.messages) if self.project_messages else self.messages
        for attempt in range(1, self.max_api_attempts + 1):
            self.api_calls += 1
            started = time.perf_counter()
            try:
                response = self.call_llm(deepcopy(messages), tools=deepcopy(schemas))
                if not isinstance(response, dict):
                    raise TypeError("LLM callback must return a response dictionary")
            except Exception as error:
                response = {
                    "error": type(error).__name__,
                    "retryable": isinstance(error, (OSError, HTTPException)),
                    "latency_seconds": time.perf_counter() - started,
                }
            if self.on_attempt:
                self.on_attempt(round_number, attempt, response)
            if not response.get("error"):
                break
            error_type, status = response.get("error"), response.get("http_status")
            failure = {
                "messages": deepcopy(messages), "tools": deepcopy(schemas),
                "session_scope": self.session_scope, "assistant_content": "",
                "model": response.get("model", llm_model()),
                "thinking_requested": self.thinking_requested,
                "latency_seconds": response.get("latency_seconds", 0),
                "api_failed": True, "api_attempt": attempt,
                "api_error_type": error_type if isinstance(error_type, str)
                    and error_type in SAFE_API_ERROR_TYPES else "unknown",
                "api_http_status": status if type(status) is int and 100 <= status <= 599 else None,
                "api_retryable": bool(response.get("retryable", True)),
            }
            failures.append(failure)
            if self.verbose:
                print(f"LLM API attempt {attempt}/{self.max_api_attempts} failed: "
                      f"{failure['api_error_type']}; retryable={failure['api_retryable']}", flush=True)
            if attempt == self.max_api_attempts or not failure["api_retryable"]:
                break
            retry_after = response.get("retry_after_seconds")
            if (isinstance(retry_after, bool) or not isinstance(retry_after, (int, float))
                    or not math.isfinite(retry_after)):
                retry_after = 0
            delay = min(60.0, max(self.api_retry_delay_seconds * (2 ** (attempt - 1)), retry_after))
            if delay > 0:
                time.sleep(delay)
        return response, attempt, failures

    def context(self, result):
        response = result.response
        return {
            "messages": deepcopy(self.messages), "tools": deepcopy(self._sent_tools),
            "session_scope": self.session_scope,
            "assistant_content": response.get("content") or "",
            "model": response.get("model", llm_model()), "usage": response.get("usage") or {},
            "finish_reason": response.get("finish_reason", ""),
            "thinking_requested": response.get("thinking_requested", self.thinking_requested),
            "latency_seconds": response.get("latency_seconds", 0),
            "api_attempt": result.attempt, "agent_calls": list(result.calls),
        }

    def _assistant_message(self, response, calls):
        message = {"role": "assistant", "content": response.get("content") or ""}
        if calls:
            message["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                "name": str(c.get("name") or ""),
                "arguments": json.dumps(c.get("arguments") if isinstance(c.get("arguments"), dict)
                                        else {}, ensure_ascii=False),
            }} for c in calls]
        reasoning = response.get("reasoning")
        if self.thinking_requested or reasoning:
            message["reasoning_content"] = reasoning if isinstance(reasoning, str) else ""
        return message

    def _tool_message(self, call, result, rendered, round_number, elapsed=0.0):
        self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": rendered})
        if self.verbose:
            _print_block("Tool result", rendered)
        if self.on_tool:
            self.on_tool({
                "round": round_number, "tool_call_id": call["id"],
                "name": call.get("name"), "arguments": call.get("arguments"),
                "result": result.to_dict(), "model_visible_result": rendered,
                "elapsed_seconds": round(elapsed, 6),
            })

    def _reject_calls(self, calls, message, round_number):
        for call in calls:
            result = ToolResult(status="rejected", data={"error": {
                "code": "not_submitted", "message": message}})
            self._tool_message(call, result, f"status: not_submitted\nreason: {message}", round_number)

    def run(self, stage, *, wall_seconds=None):
        """Run until this stage yields, fails, or exhausts its per-run budget."""
        if wall_seconds is not None and (not math.isfinite(wall_seconds) or wall_seconds <= 0):
            raise ValueError("wall_seconds must be positive")
        next_specs = stage.tool_specs
        result = RunResult()
        started = time.monotonic()

        def finish(status):
            result.status = status
            if self.on_round:
                self.on_round(self, result)
            return result

        for round_number in range(1, self.max_tool_rounds + 1):
            if wall_seconds is not None and time.monotonic() - started >= wall_seconds:
                return finish("wall_limit")
            self._sent_tools = tool_schemas(next_specs)
            paused = stage.specs.keys() - {s.name for s in next_specs}
            response, attempt, failures = self._complete_once(self._sent_tools, round_number)
            result.response, result.attempt = response, attempt
            result.failures.extend(failures)
            if response.get("error"):
                return finish("api_error")
            self.model_rounds += 1
            result.rounds += 1
            result.calls.append(_model_call(response))
            calls = response.get("tool_calls") or []
            content = response.get("content") or ""
            if not isinstance(calls, list) or any(not isinstance(c, dict) for c in calls):
                self.messages.extend([{"role": "assistant", "content": content},
                                      {"role": "user", "content": "The tool-call envelope is invalid."}])
                return finish("invalid_tool_calls")
            calls = [dict(c, id=str(c.get("id") or f"call_{len(self.messages)}_{i}"))
                     for i, c in enumerate(calls)]
            if len({c["id"] for c in calls}) != len(calls):
                self.messages.extend([{"role": "assistant", "content": content},
                                      {"role": "user", "content": "Tool-call IDs must be unique."}])
                return finish("invalid_tool_calls")
            self.messages.append(self._assistant_message(response, calls))
            if self.verbose:
                if content:
                    _print_block("Model note", content)
                if response.get("reasoning"):
                    _print_block("Model reasoning", response["reasoning"])
            if not calls:
                next_specs = stage.tools_after([])
                self.messages.append({"role": "user", "content": stage.no_tools_message(response)})
                if self.on_round:
                    self.on_round(self, result)
                continue

            problem = None
            if response.get("finish_reason") == "length":
                problem = "The reply was truncated. None of these calls was submitted. Submit a complete tool reply."
            elif any(not isinstance(c.get("arguments"), dict) for c in calls):
                problem = "None of these calls was submitted. Tool arguments must be JSON objects."
            if problem:
                next_specs = stage.tools_after([])
                self._reject_calls(calls, problem, round_number)
                self.messages.append({"role": "user", "content": problem})
                if self.on_round:
                    self.on_round(self, result)
                continue

            submitted = [c for c in calls if str(c.get("name")) not in paused]
            if self.tool_calls + len(submitted) > self.max_tool_calls:
                self._reject_calls(calls, "Initialization tool-call budget exhausted.", round_number)
                return finish("tool_call_limit")
            # The model can only see a tool receipt on its next reply.
            review_pending = False
            for index, call in enumerate(calls):
                if review_pending and call.get("name") == "submit_strategy":
                    self._reject_calls([call], "Review the two files returned above before submitting.", round_number)
                    continue
                if str(call.get("name")) in paused:
                    message = ("Continue with the draft using the previous estimates."
                               if paused == {"calculate_production"} else "Tool unavailable for this round.")
                    self._reject_calls([call], message, round_number)
                    continue
                self.tool_calls += 1
                tool_call = ToolCall(str(call.get("name") or ""), deepcopy(call["arguments"]))
                if self.verbose:
                    _print_block(_tool_query_title(tool_call.name),
                                 f"{tool_call.name} {_pretty_json(tool_call.arguments)}")
                before = time.monotonic()
                try:
                    tool_result = stage.call_tool(tool_call)
                    if not isinstance(tool_result, ToolResult):
                        raise TypeError("invalid tool result")
                    rendered = stage.render_result(tool_call, tool_result)
                except Exception as error:
                    # The action may have happened. Never retry it on an unknown outcome.
                    rendered = f"status: execution_unknown\nerror_type: {type(error).__name__}"
                    failed = ToolResult(status="rejected", data={"error": {
                        "code": "execution_unknown", "message": type(error).__name__}})
                    self._tool_message(call, failed, rendered, round_number, time.monotonic() - before)
                    self._reject_calls(calls[index + 1:], "Not submitted after a tool execution error.", round_number)
                    return finish("execution_unknown")
                self._tool_message(call, tool_result, rendered, round_number, time.monotonic() - before)
                if tool_result.status == "ok" and "review" in tool_result.data:
                    review_pending = True
                try:
                    completed = stage.completed(tool_call, tool_result)
                except ValueError:
                    self._reject_calls(calls[index + 1:], "Unexpected decision boundary; remaining calls were not submitted.", round_number)
                    return finish("invalid_boundary")
                if completed:
                    self._reject_calls(calls[index + 1:], "Stage completed; no further operation was executed.", round_number)
                    return finish("completed")
            next_specs = stage.tools_after(calls, paused=paused)
            if self.on_round:
                self.on_round(self, result)
        return finish("tool_round_limit")
