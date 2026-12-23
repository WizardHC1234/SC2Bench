"""Reusable benchmark runtime; records contain data, never code or tokenizer assets."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

from agents.llm_agent import client as client_module
from agents.llm_agent.config import DEFAULT_TEMPERATURE
from agents.llm_agent.tools import CLEAR_NOTE
from agents.react_agent.compacting_agent import CompactingReActAgent
from .token_counting import ReferenceTokenCounter

PROJECT = Path(__file__).resolve().parents[2]
API_ROLE = ContextVar("sc2bench_benchmark_api_role", default="main")
_NATIVE_PAYLOAD = client_module.build_chat_payload
_NATIVE_CALL = client_module.make_llm_call
_NATIVE_OPEN = client_module.urlopen


def reasoning_options(model):
    effort = model.get("reasoning_effort")
    if effort is not None and effort not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("reasoning_effort must be low, medium, high, xhigh or max")
    thinking = bool(model.get("is_reasoning", False)) or effort is not None
    if thinking and effort is None:
        raise ValueError("Thinking models require an explicit reasoning_effort in the model config")
    return {"thinking_requested": thinking, "reasoning_effort": effort}


def install_worker_hooks(options):
    directory = Path(options["temp_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(directory)
    tempfile.tempdir = str(directory)

    def payload(**kwargs):
        pregame_thinking = API_ROLE.get() == "initialization" and options.get("pregame_thinking", False)
        result = _NATIVE_PAYLOAD(**{**kwargs, "thinking": pregame_thinking})
        effort = options.get("reasoning_effort")
        if effort is not None:
            result.pop("chat_template_kwargs", None)
            result["reasoning_effort"] = effort
        else:
            result["thinking"] = {"type": "enabled" if pregame_thinking else "disabled"}
        if API_ROLE.get() == "compaction":
            limit_key = "max_completion_tokens" if effort is not None else "max_tokens"
            result[limit_key] = options["summary_max_tokens"]
        return result

    def direct_open(request, timeout, context=None):
        from urllib.request import HTTPSHandler
        handlers = [ProxyHandler({})]
        if context is not None:
            handlers.append(HTTPSHandler(context=context))
        return build_opener(*handlers).open(request, timeout=timeout)

    client_module.build_chat_payload = payload
    client_module.urlopen = direct_open if options.get("direct_http") else _NATIVE_OPEN


@contextmanager
def startup_lock(directory):
    """Serialize SC2 initialization only; all ready games run concurrently."""
    path = Path(directory) / "sc2_startup.lock"
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if path.stat().st_size == 0:
                stream.write(b"0")
                stream.flush()
            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(.1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def backend_factory(options):
    install_worker_hooks(options)
    if options.get("backend") == "fake":
        return "fake"
    from sc2bench_env.backends.sharpy.backend import SharpyBackend

    class SerializedBackend(SharpyBackend):
        def start_episode(self, config):
            with startup_lock(options["temp_dir"]):
                return super().start_episode(config)

    return SerializedBackend()


class EpisodeAudit:
    """One append-only file per isolated agent; no duplicated conversation text."""
    def __init__(self, root, instance):
        self.instance = instance
        self.path = Path(root) / "audits" / f"{instance}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind, values):
        row = {"recorded_at": datetime.now(timezone.utc).isoformat(),
               "episode_instance": self.instance, "pid": os.getpid(),
               "record_type": kind, **values}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


class RecordedCompactingAgent(CompactingReActAgent):
    def __init__(self, call, options, audit):
        self._audit_log = audit
        self._debug_requests = options.get("debug_requests", False)
        self._pregame_enabled = bool(options.get("pregame_strategy", False))
        self._pregame_thinking = bool(options.get("pregame_thinking") or options.get("thinking_requested"))
        skill_name = options.get("skill_name", "none")
        if self._pregame_enabled and skill_name != "none":
            raise ValueError("Pre-game strategy generation and a built-in skill cannot be combined")
        self._initialization_dir = Path(options["record_dir"]) / "initialization" / audit.instance
        self._initialization_call = getattr(call, "initialize", None)
        self._initialization_attempted = False
        self._public_map_name = options.get("public_map_name")
        self._policy = None
        super().__init__(
            call, trigger_tokens=options["trigger_tokens"],
            token_counter=ReferenceTokenCounter(),
            summarize_llm=call.summarize,
            keep_recent_decisions=options["keep_recent_decisions"],
            summary_max_tokens=options["summary_max_tokens"],
            episode_instance=audit.instance, audit_dir=Path(options["record_dir"]) / "audits",
            thinking_requested=options.get("thinking_requested", False), max_api_attempts=options["api_attempts"],
            api_retry_delay_seconds=1, max_consecutive_rejections=3,
            max_tool_rounds=options["max_tool_rounds"],
            verbose=options.get("debug_logs", True), skill_name=skill_name,
            conversation_mode="full_session", strategic_guidance=options.get("strategic_guidance", False),
        )
        if options.get("skill_sha256"):
            actual_sha256 = hashlib.sha256((self.skill_text or "").encode("utf-8")).hexdigest()
            if actual_sha256 != options["skill_sha256"]:
                raise ValueError("The loaded skill changed after benchmark preflight")

    def __call__(self, request):
        if self._pregame_enabled and not self._initialization_attempted:
            from .initialization import run_initialization
            from sc2bench_env.interface.agent import AgentStopped

            self._initialization_attempted = True
            try:
                if not callable(self._initialization_call):
                    raise ValueError("The initial-strategy model callback is unavailable")
                self._policy = run_initialization(
                    request, self._initialization_call, self._initialization_dir,
                    episode_instance=self.episode_instance, api_attempts=self.max_api_attempts,
                    retry_delay=self.api_retry_delay_seconds, verbose=self.verbose,
                    map_name=self._public_map_name, strategic_guidance=self.strategic_guidance,
                    thinking_requested=self._pregame_thinking,
                )
            except Exception as error:
                self._audit_log.write("event", {"event": "initialization_failed",
                    "reason": str(error), "error_type": type(error).__name__})
                raise AgentStopped("agent_stopped", agent_context={
                    "episode_instance": self.episode_instance, "stage": "initialization",
                    "initialization_failed": True, "initialization_error": str(error),
                }) from error
            self._audit_log.write("event", {"event": "initialization_completed",
                "policy_sha256": self._policy["sha256"], "directory": self._policy["directory"]})
        if self._pregame_enabled and self._policy is None:
            from sc2bench_env.interface.agent import AgentStopped
            raise AgentStopped("agent_stopped", agent_context={
                "episode_instance": self.episode_instance, "initialization_failed": True})
        return super().__call__(request)

    def _turn_context(self, response, request, attempt, failures):
        context = super()._turn_context(response, request, attempt, failures)
        context["episode_instance"] = self.episode_instance
        if self._policy is not None:
            context["policy_sha256"] = self._policy["sha256"]
        return context

    def _append_turn_input(self, request):
        fresh = not self.messages
        super()._append_turn_input(request)
        if fresh and self._policy is not None:
            from .prompts import POLICY_GUIDANCE
            self.messages[0]["content"] += (
                "\n\n[Pre-game strategy]\n" + POLICY_GUIDANCE + "\n\n"
                + self._policy["policy"] + "\n[End pre-game strategy]\n"
            )

    def _write_audit(self, filename, values):
        if filename == "requests.jsonl" and not self._debug_requests:
            return
        self._audit_log.write("request" if filename == "requests.jsonl" else "event", values)


def agent_factory(model, options):
    options = {**options, **reasoning_options(model)}
    install_worker_hooks(options)
    audit = EpisodeAudit(options["record_dir"], uuid4().hex)
    settings = dict(api_key=model["api_key"], base_url=model["api_url"],
                    model=model["model_name"], timeout=options["api_timeout"],
                    temperature=model.get("temperature", DEFAULT_TEMPERATURE), preserve_think_tags=True)
    native = _NATIVE_CALL(**settings, thinking=options["thinking_requested"])
    pregame_only = options.get("pregame_thinking", False) and not options["thinking_requested"]
    initialize = _NATIVE_CALL(**settings, thinking=True) if pregame_only else native
    counts = {"main": 0, "compaction": 0, "initialization": 0}

    def invoke(role, messages, tools=None):
        counts[role] += 1
        started = datetime.now(timezone.utc).isoformat()
        tick = time.perf_counter()
        response = {}
        error = None
        token = API_ROLE.set(role)
        try:
            callback = initialize if role == "initialization" else native
            response = callback(messages, tools=tools)
            return response
        except Exception as failure:
            error = type(failure).__name__
            raise
        finally:
            API_ROLE.reset(token)
            observation = next((m.get("content", "") for m in reversed(messages)
                                if m.get("role") == "user" and str(m.get("content", "")).startswith("[Current Observation]")), "")
            match = re.search(r"^Time (\d+):(\d+)/", observation, re.MULTILINE)
            audit.write("api_call", {
                "role": role, "call_index": counts[role], "started_at": started,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "input_game_time_seconds": 60 * int(match[1]) + int(match[2]) if match else None,
                "usage": response.get("usage") or {}, "model_reported": response.get("model"),
                "thinking_requested": options["thinking_requested"] or (role == "initialization" and pregame_only),
                "reasoning_effort_requested": options.get("reasoning_effort"),
                "error": error or response.get("error"), "http_status": response.get("http_status"),
                "wall_time_seconds": round(time.perf_counter() - tick, 6),
            })

    def call(messages, tools=None):
        return invoke("main", messages, tools)

    call.summarize = lambda messages, tools=None: invoke("compaction", messages, tools)
    call.initialize = lambda messages, tools=None: invoke("initialization", messages, tools)
    return RecordedCompactingAgent(call, options, audit)
