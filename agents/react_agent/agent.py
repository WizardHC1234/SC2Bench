"""Zero-shot ReAct: reason or act, append observations, and continue."""
from copy import deepcopy

from agents.llm_agent.agent import (
    LLMAgent, InvalidDecisionLimit, _model_call, _pretty_json, _print_block,
    _tool_query_title,
)
from agents.llm_agent.client import make_llm_call
from agents.llm_agent.config import DEFAULT_TEMPERATURE, llm_api_key, llm_base_url, llm_model
from sc2bench_env.adapters.llm import LLMAdapter
from sc2bench_env.interface.agent import AgentInput, AgentStopped, AgentTurn
from sc2bench_env.adapters.llm.react import query_receipt
from sc2bench_env.interface.tools import ToolCall, ToolResult

from .prompts import (
    ADVANCE_REMINDER, NO_TOOLS, POLICY_GUIDANCE, REPEATED_READS,
    gameplay_tool_schemas, react_prompt_parts,
)


class ReActAgent(LLMAgent):
    """Allow interleaved tools and require a separate reply to advance."""

    strategy_heading = None

    def __init__(self, call_llm, *, strategic_guidance: bool = False, **agent_options):
        super().__init__(call_llm, **agent_options)
        self.strategic_guidance = strategic_guidance
        self._mixed_advance = False

    def __call__(self, request: AgentInput) -> AgentTurn:
        self._append_turn_input(request)
        if request.feedback is not None:
            rejected = any(event.get("type") == "decision_rejected"
                           for event in request.feedback.events)
            self.rejected = self.rejected + 1 if rejected else 0
            if self.rejected >= self.max_consecutive_rejections:
                raise InvalidDecisionLimit()
        if self.verbose:
            _print_block("Agent input", self.messages[-1]["content"])

        race = str(request.observation.game.race or "terran").strip().lower()
        adapter = LLMAdapter(race=race)
        schemas = gameplay_tool_schemas(request.tool_specs)
        self._sent_tools = schemas
        failures, decision_calls = [], []
        response, attempt = {}, 1
        seen_queries = {}

        def context():
            result = self._turn_context(response, request, attempt, failures)
            result["agent_calls"] = list(decision_calls)
            return result

        for _round in range(self.max_tool_rounds):
            response, attempt, round_failures = self._complete_once(schemas)
            failures.extend(round_failures)
            if response.get("error"):
                return AgentTurn(context(), tuple(failures), True)
            decision_calls.append(_model_call(response))
            content = response.get("content") or ""
            calls = response.get("tool_calls") or []
            if not isinstance(calls, list) or any(not isinstance(c, dict) for c in calls):
                self.messages.append({"role": "assistant", "content": content})
                self.messages.append({"role": "user", "content": "The tool-call envelope is invalid."})
                raise AgentStopped("agent_stopped", agent_context=context())
            calls = [dict(c, id=str(c.get("id") or f"call_{len(self.messages)}_{i}"))
                     for i, c in enumerate(calls)]
            if len({c["id"] for c in calls}) != len(calls):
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
                self.messages.append({"role": "user", "content": NO_TOOLS})
                continue

            advances = [i for i, c in enumerate(calls) if c.get("name") == "advance"]
            problem = None
            if response.get("finish_reason") == "length":
                problem = "The reply was truncated. None of these calls was submitted. Submit a complete tool reply."
            elif advances and advances != [len(calls) - 1]:
                self._mixed_advance = True
                problem = "None of these calls was submitted. Call advance alone in a separate reply."
            elif any(not isinstance(c.get("arguments"), dict) for c in calls):
                problem = "None of these calls was submitted. Tool arguments must be JSON objects."
            if problem:
                if self.verbose:
                    _print_block("Tool reminder", problem)
                self._reject_tool_reply(calls, problem)
                self.messages.append({"role": "user", "content": problem})
                continue

            only_repeats = not advances
            for index, call in enumerate(calls):
                # Preserve the preceding receipts, but never submit an advance
                # chosen before the model could see them.
                if call.get("name") == "advance" and len(calls) > 1:
                    self._mixed_advance = True
                    self._reject_tool_reply([call], (
                        "Game time is unchanged. Review the results above. Staged actions are retained. "
                        "Make any corrections, then call advance alone."
                    ))
                    break
                tool_call = ToolCall(str(call.get("name") or ""), deepcopy(call["arguments"]))
                if self.verbose:
                    _print_block(
                        _tool_query_title(tool_call.name),
                        f"{tool_call.name} {_pretty_json(tool_call.arguments)}",
                    )
                try:
                    result = request.call_tool(tool_call)
                    if not isinstance(result, ToolResult):
                        raise TypeError("invalid tool result")
                    full = adapter.render_tool_result(tool_call, result)
                    rendered = query_receipt(seen_queries, tool_call, result, full)
                    only_repeats = only_repeats and rendered != full
                except Exception as error:
                    # The callback may have applied the action before failing.
                    # Stop rather than replaying an action of unknown outcome.
                    error_text = f"status: execution_unknown\nerror_type: {type(error).__name__}"
                    self.messages.append({
                        "role": "tool", "tool_call_id": call["id"],
                        "content": error_text,
                    })
                    if self.verbose:
                        _print_block("Tool result", error_text)
                    self._reject_tool_reply(calls[index + 1:], "Not submitted after a tool execution error.")
                    raise AgentStopped("agent_stopped", agent_context=context()) from error
                self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": rendered})
                if self.verbose:
                    _print_block("Tool result", rendered)
                if result.status == "decision_ready":
                    if tool_call.name != "advance":
                        self._reject_tool_reply(calls[index + 1:], "Unexpected decision boundary; remaining calls were not submitted.")
                        raise AgentStopped("agent_stopped", agent_context=context())
                    return AgentTurn(context(), tuple(failures))
            if only_repeats:
                self._note_repeated_reads(_round)
        raise AgentStopped("tool_round_limit", agent_context=context())

    def _note_repeated_reads(self, round_index: int) -> None:
        """Only intervene after two entire replies with no new read result."""
        if self._last_repeated_round == round_index - 1:
            self.messages.append({"role": "user", "content": REPEATED_READS})
            self._last_repeated_round = None
        else:
            self._last_repeated_round = round_index

    def _append_turn_input(self, request: AgentInput) -> None:
        self._last_repeated_round = None
        fresh = not self.messages or self.conversation_mode == "per_decision"
        super()._append_turn_input(request)
        if self._mixed_advance and not fresh:
            self.messages[-1]["content"] += "\n\n" + ADVANCE_REMINDER
        self._mixed_advance = False
        if fresh:
            race = str(request.observation.game.race or "terran").strip().lower()
            parts = react_prompt_parts(race, strategic_guidance=self.strategic_guidance)
            content = LLMAdapter(parts, race=race).system_prompt().rstrip()
            if self.skill_text:
                heading = self.strategy_heading or f"[Agent Skill: {self.skill_name}]"
                content += f"\n\n{POLICY_GUIDANCE}\n\n{heading}\n{self.skill_text}\n"
            self.messages[0] = {"role": "system", "content": content}

    def _complete_once(self, schemas):
        self._save_pending_reasoning()
        response, attempt, failures = super()._complete_once(schemas)
        reasoning = response.get("reasoning")
        if not response.get("error") and (self.thinking_requested or reasoning):
            reasoning = reasoning if isinstance(reasoning, str) else ""
            # The shared loop appends the assistant message after this returns.
            # Save the provider field before the next request or final snapshot.
            self._pending_reasoning = (len(self.messages), reasoning)
            if self.verbose and reasoning:
                _print_block("Model reasoning", reasoning)
        return response, attempt, failures

    def _save_pending_reasoning(self):
        pending = getattr(self, "_pending_reasoning", None)
        if pending is not None:
            index, reasoning = pending
            if index < len(self.messages) and self.messages[index].get("role") == "assistant":
                self.messages[index]["reasoning_content"] = reasoning
            self._pending_reasoning = None

    def _turn_context(self, response, request, attempt, failures):
        self._save_pending_reasoning()
        return super()._turn_context(response, request, attempt, failures)


def create_agent(call_llm=None, **agent_options) -> ReActAgent:
    """Create an isolated episode; accept the same options as LLMAgent."""
    if call_llm is None:
        call_llm = make_llm_call(
            api_key=llm_api_key(), base_url=llm_base_url(), model=llm_model(),
            temperature=DEFAULT_TEMPERATURE,
            thinking=bool(agent_options.get("thinking_requested", False)),
            preserve_think_tags=True,
        )
    return ReActAgent(call_llm, **agent_options)
