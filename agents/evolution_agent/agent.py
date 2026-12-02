"""Existing gameplay agent with a frozen, versioned policy and exact call trace."""
from copy import deepcopy
import hashlib
from pathlib import Path

from agents.react_agent.agent import ReActAgent
from sc2bench_env.recording.text_replay import LOOPS_PER_SECOND, write_row


class PolicyAgent(ReActAgent):
    def __init__(self, call_llm, *, policy_text: str, trace_path: Path, **options):
        super().__init__(call_llm, skill_name=None, **options)
        self.policy_text = policy_text
        self.policy_hash = hashlib.sha256(policy_text.encode("utf-8")).hexdigest()
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.decision_index = -1
        self.call_index = 0
        self.game_time_seconds = 0.0

    def _append_turn_input(self, request):
        fresh = not self.messages or self.conversation_mode == "per_decision"
        super()._append_turn_input(request)
        self.decision_index += 1
        self.game_time_seconds = request.observation.game.game_time_seconds
        if fresh:
            self.messages[0]["content"] += (
                f"\n\n[Policy version sha256={self.policy_hash}]\n"
                "Apply this learned policy within the platform contract and current live observations.\n"
                f"{self.policy_text}\n[End policy]\n"
            )

    def _invoke_llm(self, schemas):
        request = deepcopy(self.messages)
        response = self.call_llm(request, tools=schemas)
        with self.trace_path.open("a", encoding="utf-8", newline="\n") as stream:
            write_row(stream, {"call_index": self.call_index, "decision_index": self.decision_index,
                               "game_time_seconds": self.game_time_seconds,
                               "game_loop": round(self.game_time_seconds * LOOPS_PER_SECOND),
                               "time_basis": "platform_game_clock", "policy_sha256": self.policy_hash,
                               "request": {"messages": request, "tools": schemas},
                               "response": {k: v for k, v in response.items() if k != "actual_messages"}})
        self.call_index += 1
        return response
