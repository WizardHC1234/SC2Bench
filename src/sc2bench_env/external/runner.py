"""Drive one match. The match thread executes tools while the external Agent is running."""
from __future__ import annotations


import json
import threading
import uuid
from contextvars import copy_context
from pathlib import Path
from typing import Any, Optional, Sequence

from sc2bench_env.external.adapters.codex_session import export_codex_session
from sc2bench_env.external.channel import Command, PlayerChannel, _error
from sc2bench_env.external.config import MatchFile, load_match_file
from sc2bench_env.external.mcp_server import MatchMcpServer, tool_payload
from sc2bench_env.external.turn import AgentContext, TurnInput
from sc2bench_env.env import Environment
from sc2bench_env.paths import match_agent_directory, remove_agent_workspace
from sc2bench_env.interface.agent import AgentInput
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.observations import agent_observation_view
from sc2bench_env.interface.tools import ToolCall
from sc2bench_env.runtime.tool_turn import ToolTurnError
from sc2bench_env.versus.match import VersusMatch


def _print_block(title: str, text: str) -> None:
    print(f"\n[{title}]\n{text}", flush=True)


def execute_command(channel: PlayerChannel, match: VersusMatch, player: int, command: Command) -> None:
    with channel._lock:
        if channel.match_closed or command.turn_id != channel.active_turn_id:
            command.respond(_error("stale_turn", "This tool call belongs to a decision that is no longer active"))
            return
        if channel.closed_turn or channel.active_input is None:
            command.respond(_error("turn_closed", "This decision was already submitted"))
            return
        agent_input = channel.active_input
    call = ToolCall(command.name, dict(command.arguments))
    result = agent_input.call_tool(call)
    if not result.decision_boundary:
        command.respond(tool_payload(channel, call, result))
        return
    try:
        batch = match.finish_turn(player)
        match.submit(player, batch)
    except (ToolTurnError, RuntimeError) as error:
        channel.close_turn()
        command.respond(_error("turn_closed", str(error)))
        return
    channel.mark_committed()
    channel.close_turn()
    command.respond({
        "status": "committed",
        "data": result.data,
        "turn_id": command.turn_id,
        "decision_boundary": True,
    })


class EpisodeDrive:
    """The decision the builtin-AI match will apply after the Agent returns."""

    def __init__(self) -> None:
        self.turn: Any = None
        self.batch: Any = None
        self.terminated = False
        self.info: dict[str, Any] = {}
        self.end_reason: Optional[str] = None
        self.error: Optional[str] = None
        self.model: Optional[str] = None
        self.messages: list[dict[str, Any]] = []
        self._notes_lock = threading.Lock()
        self._commentary: list[str] = []
        self._final_answer: list[str] = []

    def note_assistant(self, text: str, phase: str) -> None:
        """Keep the model's visible reply. Encrypted reasoning never reaches this method."""
        with self._notes_lock:
            if phase == "final_answer":
                self._final_answer.append(text)
            else:
                self._commentary.append(text)
        _print_block("Model note", text)

    def _take_commentary(self) -> Optional[str]:
        with self._notes_lock:
            if not self._commentary:
                return None
            text = "\n\n".join(self._commentary)
            self._commentary.clear()
            return text

    def flush_assistant(self) -> None:
        """Append text that arrived after the tool calls, including the turn's final answer."""
        with self._notes_lock:
            pending = self._commentary + self._final_answer
            self._commentary.clear()
            self._final_answer.clear()
        for text in pending:
            self.messages.append({"role": "assistant", "content": text})

    def agent_context(self) -> dict[str, Any]:
        return {
            "messages": self.messages,
            "model": self.model,
            "session_scope": "episode",
        }

    def add_observation(self, turn_input: TurnInput, model: str) -> None:
        """The recorded dialogue matches the in-process agent: system once, then each observation."""
        self.model = model
        if not self.messages:
            self.messages.append({"role": "system", "content": turn_input.system_prompt()})
        content = turn_input.render(first=False)
        self.messages.append({"role": "user", "content": content})
        _print_block("Agent input", content)

    def add_tool(self, name: str, arguments: dict[str, Any], payload: dict[str, Any]) -> None:
        from sc2bench_env.external.mcp_server import _agent_visible_text

        call_id = "call_{0}".format(len(self.messages))
        self.messages.append({
            "role": "assistant",
            "content": self._take_commentary(),
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }],
        })
        content = _agent_visible_text(name, payload)
        self.messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": content,
        })
        _print_block("Tool call", f"{name} {json.dumps(arguments, ensure_ascii=False, indent=2)}")
        _print_block("Tool result", content)


def execute_environment_command(channel: PlayerChannel, drive: EpisodeDrive, command: Command) -> None:
    def reply(payload: dict[str, Any]) -> None:
        drive.add_tool(command.name, dict(command.arguments), payload)
        command.respond(payload)

    with channel._lock:
        if channel.match_closed or command.turn_id != channel.active_turn_id:
            reply(_error("stale_turn", "This tool call belongs to a decision that is no longer active"))
            return
        if channel.closed_turn or channel.active_input is None:
            reply(_error("turn_closed", "This decision was already submitted"))
            return
        agent_input = channel.active_input
    call = ToolCall(command.name, dict(command.arguments))
    result = agent_input.call_tool(call)
    if not result.decision_boundary:
        reply(tool_payload(channel, call, result))
        return
    turn = drive.turn
    if turn is None:
        channel.close_turn()
        reply(_error("turn_closed", "This decision was already submitted"))
        return
    try:
        drive.batch = turn.finish()
    except (ToolTurnError, RuntimeError) as error:
        channel.close_turn()
        reply(_error("turn_closed", str(error)))
        return
    channel.mark_committed()
    channel.close_turn()
    reply({
        "status": "committed",
        "data": result.data,
        "turn_id": command.turn_id,
        "decision_boundary": True,
    })


_ADVANCE_REMINDERS = 3
_ADVANCE_REMINDER = (
    "This decision is still open. advance was not submitted, so the game has not continued. "
    "Staged actions are unchanged. Review the results, then call advance alone in a separate reply."
)


def _prompt_for_advance(adapter: Any, handle: Any, channel: PlayerChannel, execute, drive: Optional[EpisodeDrive] = None) -> bool:
    """Ask the Agent to submit the open decision. A new observation is not sent."""
    remind = getattr(adapter, "remind", None)
    if remind is None or handle is None or channel.closed_turn:
        return False
    if drive is not None:
        drive.messages.append({"role": "user", "content": _ADVANCE_REMINDER})
        _print_block("Tool reminder", _ADVANCE_REMINDER)
    _drive(lambda: remind(handle, _ADVANCE_REMINDER), channel, execute)
    return True


def _drive(function, channel: PlayerChannel, execute) -> Any:
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = function()
        except BaseException as error:
            box["error"] = error

    # Adapters render their own first turn. Carry this match's game-data
    # snapshot into the worker instead of looking up the machine default.
    thread = threading.Thread(target=copy_context().run, args=(work,), name="sc2bench-external-agent")
    thread.start()
    while thread.is_alive():
        command = channel.take(0.05)
        if command is not None:
            execute(command)
    thread.join()
    while True:
        command = channel.take(0)
        if command is None:
            break
        execute(command)
    if "error" in box:
        raise box["error"]
    return box.get("value")


def run_versus_mcp(
    match: VersusMatch,
    adapters: Sequence[Any],
    contexts: Sequence[AgentContext],
    *,
    server: MatchMcpServer,
    channels: Sequence[PlayerChannel],
    max_decisions: int = 500,
    marker: Optional[str] = None,
) -> dict[str, Any]:
    """Serve whichever player is paused. One player never has two turns at once."""
    if len(adapters) != 2 or len(contexts) != 2 or len(channels) != 2:
        raise ValueError("a match has two external Agents")
    handles: list[Any] = [None, None]
    calls = [0, 0]
    try:
        while True:
            player = match.wait_next()
            if player is None:
                break
            if calls[player] >= max_decisions:
                match.close(end_reason="decision_limit")
                break
            agent_input = match.request(player)
            turn_id = uuid.uuid4().hex
            channels[player].publish(turn_id, agent_input)
            server.publish_specs(player, tuple(agent_input.tool_specs))
            turn_input = TurnInput(
                turn_id,
                agent_input.observation.to_dict(),
                None if agent_input.feedback is None else agent_input.feedback.to_dict(),
                marker if calls[player] == 0 else None,
                previous=getattr(agent_input.observation, "text_previous", None),
            )
            adapter = adapters[player]
            try:
                if handles[player] is None:
                    handles[player] = _drive(
                        lambda adapter=adapter, context=contexts[player], turn_input=turn_input: adapter.open(context, turn_input),
                        channels[player],
                        lambda command, channel=channels[player], player=player: execute_command(channel, match, player, command),
                    )
                else:
                    handle = handles[player]
                    _drive(
                        lambda adapter=adapter, handle=handle, turn_input=turn_input: adapter.run_turn(handle, turn_input),
                        channels[player],
                        lambda command, channel=channels[player], player=player: execute_command(channel, match, player, command),
                    )
            except Exception as error:
                from sc2bench_env.external.codex_quota import codex_quota_exhausted

                reason = "codex_quota_exhausted" if codex_quota_exhausted(error) else "agent_protocol_error"
                match.record_protocol_error(player, reason)
                match.close(end_reason=reason)
                break
            channel = channels[player]
            handle = handles[player]
            reminded = 0
            while not channel.committed and not channel.closed_turn and reminded < _ADVANCE_REMINDERS:
                reminded += 1
                try:
                    if not _prompt_for_advance(
                        adapter, handle, channel,
                        lambda command, channel=channel, player=player: execute_command(channel, match, player, command),
                    ):
                        break
                except Exception as error:
                    from sc2bench_env.external.codex_quota import codex_quota_exhausted

                    reason = "codex_quota_exhausted" if codex_quota_exhausted(error) else "agent_protocol_error"
                    match.record_protocol_error(player, reason)
                    match.close(end_reason=reason)
                    channel = None
                    break
            if channel is None:
                break
            if not channel.committed:
                match.record_protocol_error(player, "missing_advance")
                match.close(end_reason="agent_protocol_error")
                break
            calls[player] += 1
    finally:
        for index, handle in enumerate(handles):
            if handle is not None:
                try:
                    adapters[index].close(handle)
                except Exception:
                    pass
        match.close()
    outcome = match.outcome()
    _attach_codex_sessions(contexts, outcome)
    return outcome


def run_builtin_mcp(
    env: Environment,
    adapter: Any,
    context: AgentContext,
    *,
    server: MatchMcpServer,
    channel: PlayerChannel,
    max_decisions: int = 500,
    marker: Optional[str] = None,
) -> dict[str, Any]:
    """One external Agent against the builtin computer. The computer plays during step."""
    handle = None
    calls = 0
    drive = EpisodeDrive()
    observation = env.latest_observation
    feedback = None
    try:
        while True:
            if drive.terminated or env._closed:
                break
            if calls >= max_decisions:
                drive.end_reason = "decision_limit"
                env.close(end_reason="decision_limit")
                break
            drive.turn = env.begin_tool_turn()
            drive.batch = None
            agent_input = AgentInput(
                agent_observation_view(observation),
                feedback,
                tuple(env.tool_specs()),
                drive.turn.call,
            )
            turn_id = uuid.uuid4().hex
            channel.publish(turn_id, agent_input)
            server.publish_specs(0, tuple(agent_input.tool_specs))
            turn_input = TurnInput(
                turn_id,
                agent_input.observation.to_dict(),
                None if feedback is None else feedback.to_dict(),
                marker if calls == 0 else None,
                previous=getattr(agent_input.observation, "text_previous", None),
            )
            drive.add_observation(turn_input, context.model)
            bind = getattr(adapter, "bind_transcript", None)
            if bind is not None:
                bind(drive.note_assistant)
            try:
                if handle is None:
                    handle = _drive(
                        lambda adapter=adapter, context=context, turn_input=turn_input: adapter.open(context, turn_input),
                        channel,
                        lambda command, channel=channel, drive=drive: execute_environment_command(channel, drive, command),
                    )
                else:
                    _drive(
                        lambda adapter=adapter, handle=handle, turn_input=turn_input: adapter.run_turn(handle, turn_input),
                        channel,
                        lambda command, channel=channel, drive=drive: execute_environment_command(channel, drive, command),
                    )
            except Exception as error:
                from sc2bench_env.external.codex_quota import codex_quota_exhausted

                drive.error = "{0}: {1}".format(type(error).__name__, error)
                drive.end_reason = (
                    "codex_quota_exhausted" if codex_quota_exhausted(drive.error) else "agent_protocol_error"
                )
                drive.flush_assistant()
                env.record_protocol_error(drive.end_reason, agent_context=drive.agent_context())
                env.close(end_reason=drive.end_reason)
                break
            drive.flush_assistant()
            reminded = 0
            aborted = False
            while (not channel.committed or drive.batch is None) and not channel.closed_turn and reminded < _ADVANCE_REMINDERS:
                reminded += 1
                try:
                    if not _prompt_for_advance(
                        adapter, handle, channel,
                        lambda command, channel=channel, drive=drive: execute_environment_command(channel, drive, command),
                        drive,
                    ):
                        break
                except Exception as error:
                    from sc2bench_env.external.codex_quota import codex_quota_exhausted

                    drive.error = "{0}: {1}".format(type(error).__name__, error)
                    drive.end_reason = (
                        "codex_quota_exhausted" if codex_quota_exhausted(drive.error) else "agent_protocol_error"
                    )
                    drive.flush_assistant()
                    env.record_protocol_error(drive.end_reason, agent_context=drive.agent_context())
                    env.close(end_reason=drive.end_reason)
                    aborted = True
                    break
                drive.flush_assistant()
            if aborted:
                break
            if not channel.committed or drive.batch is None:
                drive.end_reason = "agent_protocol_error"
                env.record_protocol_error("missing_advance", agent_context=drive.agent_context())
                env.close(end_reason="agent_protocol_error")
                break
            observation, feedback, terminated, info = env.step(
                drive.batch, agent_context=drive.agent_context(),
            )
            drive.terminated = bool(terminated)
            drive.info = dict(info)
            calls += 1
            if drive.terminated:
                drive.end_reason = info.get("end_reason")
                break
    finally:
        if handle is not None:
            try:
                adapter.close(handle)
            except Exception:
                pass
        record = env.record_path
        copied = export_codex_session(context.work_dir, record) if record is not None else []
        remove_agent_workspace(context.work_dir, record)
        snapshot = env.backend.snapshot()
        outcome = {
            "mode": "builtin",
            "opponent": env.config.opponent if env.config is not None else None,
            "enemy_style": env.config.enemy_style if env.config is not None else None,
            "result": drive.info.get("result", snapshot.result),
            "end_reason": drive.end_reason or drive.info.get("end_reason"),
            "error": drive.error,
            "record_dir": None if record is None else str(record),
            "codex_session": [str(path) for path in copied],
        }
        env.close()
    return outcome


def _attach_codex_sessions(contexts: Sequence[AgentContext], outcome: dict[str, Any]) -> None:
    players = outcome.get("players")
    saved: list[str] = []
    if isinstance(players, list):
        for index, player in enumerate(players):
            if not isinstance(player, dict) or index >= len(contexts):
                continue
            record = player.get("record_dir")
            copied = export_codex_session(contexts[index].work_dir, Path(record)) if isinstance(record, str) else []
            player["codex_session"] = [str(path) for path in copied]
            saved.extend(player["codex_session"])
            if isinstance(record, str):
                remove_agent_workspace(contexts[index].work_dir, record)
    outcome["codex_session"] = saved


def build_adapter(adapter: str, options: dict[str, Any]) -> Any:
    from sc2bench_env.external.adapters import CodexCliAdapter, CodexSdkAdapter, NativeMcpCliAdapter

    if adapter == "codex_cli":
        return CodexCliAdapter()
    if adapter == "codex_sdk":
        python = options.get("python")
        return CodexSdkAdapter(python=python if isinstance(python, str) else None)
    if adapter == "native_mcp_cli":
        return NativeMcpCliAdapter(options)
    raise ValueError("unknown external adapter {0}".format(adapter))


def run_config_file(path: str | Path, *, record_dir: Optional[str | Path] = None) -> dict[str, Any]:
    spec = load_match_file(path)
    return run_match_file(spec, record_dir=record_dir)


def run_match_file(spec: MatchFile, *, record_dir: Optional[str | Path] = None) -> dict[str, Any]:
    root = Path(record_dir).resolve() if record_dir is not None else Path("records").resolve()
    root.mkdir(parents=True, exist_ok=True)
    if spec.plays_builtin:
        return _run_builtin_file(spec, root)
    channels = (PlayerChannel(), PlayerChannel())
    server = MatchMcpServer(channels, port=spec.port)
    server.start()
    match_id = uuid.uuid4().hex
    urls = server.urls()
    tokens = server.tokens()
    contexts = []
    for index in range(2):
        contexts.append(AgentContext(
            mcp_url=urls[index],
            mcp_token=tokens[index],
            match_id=match_id,
            player_id="player_{0}".format(index),
            work_dir="",
            model=spec.model,
            reasoning_effort=spec.reasoning_effort,
            player_index=index,
        ))
    adapters = [build_adapter(item.adapter, item.options) for item in spec.players]
    match = VersusMatch(backend=spec.backend, record_dir=root)
    try:
        match.reset(EpisodeConfig(
            race=spec.race,
            enemy_race=spec.enemy_race,
            map_name=spec.map_name,
            game_time_limit_seconds=spec.game_time_limit_seconds,
            seed=spec.seed,
            blocking_decisions=True,
        ))
        for context, side in zip(contexts, match._sides):
            record = side.record_path
            if record is None:
                raise RuntimeError("the match has no record directory for {0}".format(context.player_id))
            context.work_dir = str(match_agent_directory(record))
        return run_versus_mcp(
            match, adapters, contexts,
            server=server, channels=channels,
            max_decisions=spec.max_decisions, marker=spec.marker,
        )
    finally:
        server.stop()


def _run_builtin_file(spec: MatchFile, root: Path) -> dict[str, Any]:
    agent = spec.external_agents[0]
    channel = PlayerChannel()
    server = MatchMcpServer((channel,), port=spec.port)
    server.start()
    match_id = uuid.uuid4().hex
    context = AgentContext(
        mcp_url=server.urls()[0],
        mcp_token=server.tokens()[0],
        match_id=match_id,
        player_id="player_0",
        work_dir="",
        model=spec.model,
        reasoning_effort=spec.reasoning_effort,
        player_index=0,
    )
    env = Environment(backend=spec.backend, record_dir=root)
    try:
        env.reset(EpisodeConfig(
            race=spec.race,
            enemy_race=spec.enemy_race,
            map_name=spec.map_name,
            opponent=spec.opponent,
            enemy_style=spec.enemy_style,
            game_time_limit_seconds=spec.game_time_limit_seconds,
            seed=spec.seed,
            blocking_decisions=True,
        ))
        if env.record_path is None:
            raise RuntimeError("the match has no record directory")
        context.work_dir = str(match_agent_directory(env.record_path))
        return run_builtin_mcp(
            env, build_adapter(agent.adapter, agent.options), context,
            server=server, channel=channel,
            max_decisions=spec.max_decisions, marker=spec.marker,
        )
    finally:
        server.stop()


def concurrent_match_worker(config_path: str, record_dir: str, index: int, queue: Any) -> None:
    """One match process. A second game must not share this process's client."""
    try:
        outcome = run_config_file(config_path, record_dir=record_dir or None)
        outcome["index"] = index
    except Exception as error:
        outcome = {
            "index": index,
            "error": "{0}: {1}".format(type(error).__name__, error),
            "end_reason": "worker_failed",
        }
    queue.put(outcome)


def run_concurrent_matches(
    path: str | Path,
    count: int,
    *,
    record_dir: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    """Run several copies of one match config at the same time, one process each."""
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if count == 1:
        outcome = run_config_file(path, record_dir=record_dir)
        outcome["index"] = 0
        return [outcome]
    import multiprocessing as mp
    import queue as queue_module

    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    child_record = "" if record_dir is None else str(Path(record_dir).resolve())
    processes = []
    for index in range(count):
        process = ctx.Process(
            target=concurrent_match_worker,
            args=(str(path), child_record, index, results),
            name="sc2bench-match-{0}".format(index),
        )
        process.start()
        processes.append(process)
    outcomes: list[dict[str, Any]] = []
    while len(outcomes) < count:
        try:
            outcomes.append(results.get(timeout=5))
        except queue_module.Empty:
            if all(process.exitcode is not None for process in processes):
                break
    for process in processes:
        process.join()
    found = {item.get("index") for item in outcomes}
    for index, process in enumerate(processes):
        if index in found:
            continue
        outcomes.append({
            "index": index,
            "error": "match process exited without a result",
            "end_reason": "worker_failed",
            "exit_code": process.exitcode,
        })
    outcomes.sort(key=lambda item: int(item.get("index") or 0))
    return outcomes
