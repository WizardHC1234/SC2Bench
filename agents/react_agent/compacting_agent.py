"""Optional history compaction around the unchanged native ReAct tool loop.

``messages`` remains the complete gameplay transcript used by the recorder.
Only the messages sent to the model use the current historical summary.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

from sc2bench_env.interface.agent import AgentInput

from .agent import ReActAgent


SUMMARY_PREFIX = "[Earlier game history]\n"
SUMMARY_INSTRUCTION = """Summarize the supplied earlier StarCraft II history for continuation. State the last supplied Observation's game time as the history cutoff. The current Observation and any retained recent decisions are supplied separately. Newer observations override this history.

Preserve the latest stated plan, consequential actions and outcomes, important enemy sightings with times, and unresolved work. Use observations and tool results for facts; label the agent's plans and hypotheses. Keep staged, started, and completed work distinct. Keep ready and under-construction counts separate. Preserve quantity scope, locations, identifiers, and units; do not add totals and their subsets.

Update earlier summaries with newer evidence, removing outdated claims and resolved tasks. Omit routine opening/build history, repeated inventories and obsolete resource snapshots. Add no new tactical advice or unsupported causes.

Write concise English Markdown under Strategic intent, Important observations and outcomes, Actions and unresolved work, and Uncertainty. Aim for 1000–1400 tokens when needed, using fewer when sufficient; finish within {max_tokens} output tokens. Return only the summary.
"""

# A truncated refresh often copies an already long summary, then expands it.
# Change only the next eligible summary request, never the gameplay messages.
RECOVERY_SYSTEM = (
    "Write a short English handover for the next StarCraft II decision. "
    "Use one sentence for the history cutoff and strategic intent, up to four bullet points for key events "
    "and enemy sightings, and up to four for outstanding actions, blockers and uncertainty. "
    "Use observations and tool results for facts. Distinguish orders from results. "
    "Combine repeated events and keep only details that still affect decisions. "
    "The current observation and recent decisions are supplied separately."
)
RECOVERY_INSTRUCTION = "Write the handover in at most nine bullets. Use your own words."


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


class CompactingReActAgent(ReActAgent):
    """Summarize retired complete decisions before a new decision's first call.

    ``token_counter(messages, tools)`` measures the active messages and tools in reference tokens.
    ``summarize_llm`` has the same messages/tools signature as ``call_llm``.
    Its transport should enforce ``summary_max_tokens``. The summarizer sees
    historical tool calls and results without any callable tools.

    Pass ``audit_dir=None`` for single games without separate audit files.
    Each audit row otherwise carries ``episode_instance`` for joining logs.
    """

    def __init__(
        self, call_llm: Callable[..., dict[str, Any]], *, trigger_tokens: int,
        token_counter: Callable[[list[dict], list[dict]], int], audit_dir: Optional[Path],
        summarize_llm: Optional[Callable[..., dict[str, Any]]] = None,
        keep_recent_decisions: int = 10, summary_max_tokens: int = 1600,
        episode_instance: Optional[str] = None, **agent_options: Any,
    ) -> None:
        if type(trigger_tokens) is not int or trigger_tokens < 0:
            raise ValueError("trigger_tokens must be a nonnegative integer")
        if type(keep_recent_decisions) is not int or keep_recent_decisions < 0:
            raise ValueError("keep_recent_decisions must be a nonnegative integer")
        if type(summary_max_tokens) is not int or summary_max_tokens < 1:
            raise ValueError("summary_max_tokens must be a positive integer")
        if not callable(token_counter) or (summarize_llm is not None and not callable(summarize_llm)):
            raise TypeError("token_counter and summarizer must be callable")
        if episode_instance is not None and (not isinstance(episode_instance, str) or not episode_instance):
            raise ValueError("episode_instance must be a nonempty string")
        super().__init__(call_llm, **agent_options)
        if self.conversation_mode != "full_session":
            raise ValueError("History compaction requires full_session conversation mode")
        self.trigger_tokens = trigger_tokens
        self.keep_recent_decisions = keep_recent_decisions
        self.summary_max_tokens = summary_max_tokens
        self.token_counter = token_counter
        self.summarize_llm = summarize_llm if summarize_llm is not None else self.call_llm
        self.episode_instance = episode_instance or uuid4().hex
        self.audit_dir = Path(audit_dir) if audit_dir is not None else None
        if self.audit_dir is not None:
            self.audit_dir.mkdir(parents=True, exist_ok=True)
        self._active_start = 1
        self._summary = ""
        self._summary_version = 0
        self._recover_truncation = False
        self._request_index = 0
        self._event_index = 0
        self._summary_attempt_index = 0
        self._decision_index = 0
        self._game_time_seconds = 0.0
        self._check_compaction = False
        self._write_audit("events.jsonl", {
            "event": "instance_started", "trigger_tokens": trigger_tokens,
            "keep_recent_decisions": keep_recent_decisions,
            "summary_max_tokens": summary_max_tokens,
        })

    def _write_audit(self, filename: str, values: dict[str, Any]) -> None:
        if self.audit_dir is None:
            return
        row = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "episode_instance": self.episode_instance, **values,
        }
        with (self.audit_dir / filename).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _append_turn_input(self, request: AgentInput) -> None:
        super()._append_turn_input(request)
        self._decision_index += 1
        self._game_time_seconds = request.observation.game.game_time_seconds
        self._check_compaction = True

    def _context_messages(
        self, *, start: Optional[int] = None, end: Optional[int] = None,
        summary: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        start = self._active_start if start is None else start
        summary = self._summary if summary is None else summary
        result = [deepcopy(self.messages[0])]
        if summary:
            result.append({"role": "user", "content": SUMMARY_PREFIX + summary})
        result.extend(deepcopy(self.messages[start:end]))
        return result

    def _count(self, messages: list[dict], schemas: list[dict]) -> int:
        count = self.token_counter(messages, schemas)
        if type(count) is not int or count < 0:
            raise ValueError("token_counter must return a nonnegative integer")
        return count

    def _retirement_cut(self) -> Optional[int]:
        starts = [
            index for index, message in enumerate(self.messages)
            if message.get("role") == "user"
            and isinstance(message.get("content"), str)
            and message["content"].startswith("[Current Observation]")
        ]
        # The final Observation begins the current decision. Retain it and
        # the requested number of completed decisions with all their tool pairs.
        if len(starts) <= self.keep_recent_decisions + 1:
            return None
        cut = starts[-(self.keep_recent_decisions + 1)]
        return cut if cut > self._active_start else None

    def _compact(self, schemas: list[dict], before_tokens: int) -> None:
        self._event_index += 1
        event = {
            "event": "compaction", "event_index": self._event_index,
            "decision_index": self._decision_index,
            "game_time_seconds": self._game_time_seconds,
            "before_tokens": before_tokens, "after_tokens": before_tokens,
            "old_active_start": self._active_start,
            "new_active_start": self._active_start,
            "raw_message_count": len(self.messages),
            "old_summary_version": self._summary_version,
            "new_summary_version": self._summary_version,
        }
        cut = self._retirement_cut()
        if cut is None:
            self._write_audit("events.jsonl", {
                **event, "status": "skipped", "reason": "no_retirable_complete_decisions",
            })
            return
        request_messages = self._context_messages(end=cut)
        if self._recover_truncation:
            request_messages[0] = {"role": "system", "content": RECOVERY_SYSTEM}
            instruction = RECOVERY_INSTRUCTION
        else:
            instruction = SUMMARY_INSTRUCTION.format(max_tokens=self.summary_max_tokens)
        request_messages.append({"role": "user", "content": instruction})
        event.update(
            truncation_recovery=self._recover_truncation,
            requested_active_start=cut, summary_system=request_messages[0]["content"], summary_instruction=instruction,
            summary_request_sha256=_fingerprint(request_messages),
            tools_sha256=_fingerprint([]), summary_call_attempted=False,
        )
        try:
            event["summary_request_tokens"] = self._count(request_messages, [])
            self._summary_attempt_index += 1
            event["summary_call_attempted"] = True
            event["summary_attempt_index"] = self._summary_attempt_index
            response = self.summarize_llm(request_messages, tools=[])
        except (OSError, HTTPException, ValueError, TypeError, KeyError, IndexError, RuntimeError) as error:
            response = {"error": type(error).__name__}
        if not isinstance(response, dict):
            response = {"error": "InvalidSummaryResponse"}
        event["response"] = {
            key: response.get(key) for key in (
                "model", "usage", "finish_reason", "error", "latency_seconds", "content", "tool_calls",
            )
        }
        content = response.get("content")
        reason = None
        if response.get("error"):
            reason = "summary_request_failed"
        elif response.get("tool_calls"):
            reason = "summary_returned_tool_calls"
        elif response.get("finish_reason") == "length":
            reason = "summary_truncated"
        elif not isinstance(content, str) or not content.strip():
            reason = "empty_summary"
        if reason is None:
            content = content.strip()
            candidate = self._context_messages(start=cut, summary=content)
            try:
                after_tokens = self._count(candidate, schemas)
            except (ValueError, TypeError, KeyError, IndexError, RuntimeError) as error:
                reason = "candidate_count_failed"
                event["count_error_type"] = type(error).__name__
            else:
                event["candidate_tokens"] = after_tokens
                if after_tokens >= before_tokens:
                    reason = "candidate_not_smaller"
        if reason is not None:
            if reason == "summary_truncated":
                self._recover_truncation = True
            self._write_audit("events.jsonl", {
                **event, "status": "rejected", "reason": reason,
            })
            print(f"Compaction retained history: {reason}; input={before_tokens}", flush=True)
            return
        # Persist the accepted summary and cut before changing the model context.
        self._write_audit("events.jsonl", {
            **event, "status": "completed", "reason": None,
            "new_active_start": cut, "new_summary_version": self._summary_version + 1,
            "after_tokens": after_tokens, "summary_text": content,
        })
        self._active_start = cut
        self._summary = content
        self._summary_version += 1
        self._recover_truncation = False
        print(f"Compaction completed: {before_tokens} -> {after_tokens} input tokens", flush=True)

    def _invoke_llm(self, schemas: list[dict[str, Any]]) -> dict[str, Any]:
        check = self._check_compaction
        self._check_compaction = False
        current = self._context_messages()
        counted = None
        count_error = None
        try:
            counted = self._count(current, schemas)
        except (ValueError, TypeError, KeyError, IndexError, RuntimeError) as error:
            count_error = type(error).__name__
        if check and self.trigger_tokens and counted is not None and counted >= self.trigger_tokens:
            self._compact(schemas, counted)
            current = self._context_messages()
            try:
                counted = self._count(current, schemas)
            except (ValueError, TypeError, KeyError, IndexError, RuntimeError) as error:
                counted = None
                count_error = type(error).__name__
        self._request_index += 1
        self._write_audit("requests.jsonl", {
            "request_index": self._request_index,
            "decision_index": self._decision_index,
            "game_time_seconds": self._game_time_seconds,
            "raw_message_count": len(self.messages), "active_start": self._active_start,
            "summary_version": self._summary_version,
            "input_tokens_counted": counted, "count_error_type": count_error,
            "context_sha256": _fingerprint(current), "tools_sha256": _fingerprint(schemas),
        })
        return self.call_llm(current, tools=schemas)
