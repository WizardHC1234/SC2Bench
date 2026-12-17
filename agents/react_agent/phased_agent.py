"""Opt-in native-tool ReAct with grouped queries/actions and explicit review."""
from __future__ import annotations

from copy import deepcopy
import json
from typing import Sequence

from agents.llm_agent.agent import InvalidDecisionLimit, _model_call, _print_block
from agents.llm_agent.tools import tool_schemas
from sc2bench_env.adapters.llm import LLMAdapter
from sc2bench_env.interface.agent import AgentInput, AgentStopped, AgentTurn
from sc2bench_env.interface.tools import ToolCall, ToolResult

from .agent import ReActAgent
from .prompts import NO_TOOLS


PHASED_GUIDANCE = """Decision workflow for this interface:
- Read the current Observation. If information is needed, submit independent queries together in one reply. Queries are optional; follow-up queries remain available.
- Submit independent actions together in one reply. Do not mix queries and actions in the same reply. Inspect their feedback before deciding whether to query, add or cancel work, or advance. Successfully staged work remains staged; do not resubmit it merely because another action failed.
- Call advance alone in a separate reply when ready. If no new action is needed, advance alone directly. This interface requires a separate review reply even though the underlying platform can combine actions and advance.
- A reply keeps one result per tool call. Repeated production state may be shown only in a later receipt from that same reply; per-action effects and errors remain separate.
"""


def _reply_kind(calls, specs):
    """Classify before any callback, so mixed replies cannot partially commit."""
    kinds = {spec.name: spec.kind for spec in specs}
    if any(not isinstance(call.get("arguments"), dict) for call in calls):
        return None, "None submitted. Tool arguments must be JSON objects."
    if any(not isinstance(call.get("name"), str) for call in calls):
        return None, "None submitted. Use the offered native tool names."
    if len(calls) == 1 and calls[0].get("name") == "advance":
        return "advance", None
    if any(call.get("name") == "advance" for call in calls):
        return None, "None submitted. Inspect action feedback, then call advance alone in a separate reply."
    roles = set()
    for call in calls:
        kind = kinds.get(call.get("name"))
        if kind not in {"read", "knowledge", "action"}:
            return None, "None submitted. Use the offered native tool names."
        roles.add("query" if kind in {"read", "knowledge"} else "action")
    if len(roles) != 1:
        return None, "None submitted. Group queries together or actions together; do not mix them in one reply."
    return roles.pop(), None


def consolidated_receipts(adapter: LLMAdapter, entries: Sequence[tuple[ToolCall, ToolResult]]) -> list[str]:
    """Factor only repeated state; retain native result order and distinct facts.

    An earlier queue is redundant only if its rows are an exact ordered prefix
    of a later complete queue. Cancellation, reordering or changed rows therefore
    retain the earlier snapshot. Native production is omitted only on equality.
    """
    eligible = [i for i, (_, result) in enumerate(entries)
                if result.status in {"staged", "no_op", "rejected"}]
    final_queue = next((i for i in reversed(eligible)
                        if isinstance(entries[i][1].data.get("production_tasks"), list)), None)
    final_native = next((i for i in reversed(eligible)
                         if isinstance(entries[i][1].data.get("production_in_progress"), dict)), None)
    texts = []
    for i, (call, result) in enumerate(entries):
        full = adapter.render_tool_result(call, result)
        if i not in eligible:
            texts.append(full)
            continue
        data = dict(result.data)
        references = []
        queue = data.get("production_tasks")
        if final_queue is not None and i < final_queue and isinstance(queue, list):
            last = entries[final_queue][1].data["production_tasks"]
            if len(queue) <= len(last) and queue == last[:len(queue)]:
                data.pop("production_tasks")
                references.append(f"Queue: first {len(queue)} row{'s' if len(queue) != 1 else ''} below."
                                  if queue else "Queue: empty.")
        native = data.get("production_in_progress")
        if (final_native is not None and i < final_native
                and isinstance(native, dict)
                and native == entries[final_native][1].data["production_in_progress"]):
            data.pop("production_in_progress")
            if any(value is None or value for value in native.values()):
                references.append("Observed work unchanged.")
        if references:
            short = adapter.render_tool_result(call, ToolResult(
                status=result.status, data=data, decision_boundary=result.decision_boundary,
            ))
            short += "\n" + "\n".join(references)
            # Do not expand a short native receipt merely to replace it by a reference.
            if len(short) < len(full):
                full = short
        texts.append(full)
    return texts


class PhasedReActAgent(ReActAgent):
    """Keep native tools and full history; change only reply organization."""

    def _append_turn_input(self, request: AgentInput) -> None:
        fresh = not self.messages or self.conversation_mode == "per_decision"
        super()._append_turn_input(request)
        if fresh:
            self.messages[0]["content"] += "\n\n" + PHASED_GUIDANCE.rstrip()

    def __call__(self, request: AgentInput) -> AgentTurn:
        self._append_turn_input(request)
        if request.feedback is not None:
            rejected = any(event.get("type") == "decision_rejected" for event in request.feedback.events)
            self.rejected = self.rejected + 1 if rejected else 0
            if self.rejected >= self.max_consecutive_rejections:
                raise InvalidDecisionLimit()
        if self.verbose:
            _print_block("Agent input", self.messages[-1]["content"])

        adapter = LLMAdapter(race=str(request.observation.game.race or "terran").strip().lower())
        schemas = tool_schemas(request.tool_specs)
        self._sent_tools = schemas
        failures, decision_calls = [], []
        response, attempt = {}, 1
        seen_queries = set()

        def context():
            value = self._turn_context(response, request, attempt, failures)
            value["agent_calls"] = list(decision_calls)
            return value

        for _round in range(self.max_tool_rounds):
            response, attempt, round_failures = self._complete_once(schemas)
            failures.extend(round_failures)
            if response.get("error"):
                return AgentTurn(context(), tuple(failures), True)
            decision_calls.append(_model_call(response))
            content, calls = response.get("content") or "", response.get("tool_calls") or []
            if not isinstance(calls, list) or any(not isinstance(c, dict) for c in calls):
                self.messages.append({"role": "assistant", "content": content})
                self.messages.append({"role": "user", "content": "The tool-call envelope is invalid."})
                raise AgentStopped("agent_stopped", agent_context=context())
            calls = [dict(c, id=str(c.get("id") or f"call_{len(self.messages)}_{i}"))
                     for i, c in enumerate(calls)]
            if len({call["id"] for call in calls}) != len(calls):
                self.messages.append({"role": "assistant", "content": content})
                self.messages.append({"role": "user", "content": "Tool-call IDs must be unique."})
                raise AgentStopped("agent_stopped", agent_context=context())
            assistant = self._assistant_tool_message(content, calls)
            if not calls:
                assistant["content"] = content
            self.messages.append(assistant)
            if self.verbose and content:
                _print_block("Model note", content)
            if not calls:
                reasoning = response.get("reasoning") or ""
                hint = "OK." if content.strip() or isinstance(reasoning, str) and reasoning.strip() else NO_TOOLS
                self.messages.append({"role": "user", "content": hint})
                continue
            kind, problem = _reply_kind(calls, request.tool_specs)
            if response.get("finish_reason") == "length":
                problem = "None submitted. The reply was truncated; submit a complete tool reply."
            if problem:
                self._reject_tool_reply(calls, problem)
                self.messages.append({"role": "user", "content": problem})
                continue

            entries = []

            def append_receipts():
                texts = consolidated_receipts(adapter, entries)
                for source, (tool_call, _result), rendered in zip(calls, entries, texts):
                    if kind == "query":
                        key = (tool_call.name, json.dumps(tool_call.arguments, sort_keys=True))
                        if key in seen_queries:
                            rendered += ("\nFrozen decision snapshot: this query has already been read. "
                                         "Repeating it does not advance time or finish pending work. "
                                         "Call advance when this decision is complete.")
                        seen_queries.add(key)
                    self.messages.append({"role": "tool", "tool_call_id": source["id"], "content": rendered})
                    if self.verbose:
                        _print_block("Tool result", rendered)

            for index, call in enumerate(calls):
                native = ToolCall(call["name"], deepcopy(call["arguments"]))
                try:
                    if self.verbose:
                        _print_block("Tool call", native.name + " " + json.dumps(native.arguments))
                    result = request.call_tool(native)
                    if not isinstance(result, ToolResult):
                        raise TypeError("invalid tool result")
                    # Detect a malformed result while its native call is known,
                    # before advancing to any later action in the reply.
                    adapter.render_tool_result(native, result)
                except Exception as error:
                    append_receipts()
                    self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                          "content": f"status: execution_unknown\nerror_type: {type(error).__name__}"})
                    self._reject_tool_reply(calls[index + 1:], "Not submitted after a tool execution error.")
                    raise AgentStopped("agent_stopped", agent_context=context()) from error
                entries.append((native, result))
                if result.status == "decision_ready":
                    append_receipts()
                    if native.name != "advance":
                        self._reject_tool_reply(calls[index + 1:], "Unexpected decision boundary; remaining calls were not submitted.")
                        raise AgentStopped("agent_stopped", agent_context=context())
                    return AgentTurn(context(), tuple(failures))
            append_receipts()
        raise AgentStopped("tool_round_limit", agent_context=context())
