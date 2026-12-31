"""Two agents, one match. Each side waits on its own advance."""
from __future__ import annotations


from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from sc2bench_env.interface.actions import DecisionBatch
from sc2bench_env.interface.agent import AgentInput, AgentStopped, AgentTurn
from sc2bench_env.env import Environment
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.races import require_supported_own_race
from sc2bench_env.paths import resolve_record_dir
from sc2bench_env.recording.trajectory import _ConsoleLog, episode_folder_name
from sc2bench_env.runtime.tool_turn import ToolTurn, ToolTurnError
from sc2bench_env.versus.fake_game import FakeVersusGame
from sc2bench_env.versus.results import reports_agree


def _player_config(config: EpisodeConfig, *, race: str, enemy_race: str) -> EpisodeConfig:
    return replace(config, race=race, enemy_race=enemy_race, blocking_decisions=True)


def _consistent_client_reports(clients, players, *, cutoff: bool) -> bool:
    """Cross-check both SC2 result tables by physical player, independent of seat order."""
    if not isinstance(clients, list) or len(clients) != 2 or not all(isinstance(c, dict) for c in clients):
        return False
    reports = [(c.get("sc2_player_id"), c.get("raw_result"), c.get("reported_results")) for c in clients]
    if not reports_agree(reports, cutoff=cutoff):
        return False
    clocks = [c.get("game_loop") for c in clients]
    if any(type(frame) is not int or frame < 0 for frame in clocks) or clocks[0] != clocks[1]:
        return False
    if clients[0].get("iteration") != clients[1].get("iteration"):
        return False
    has_terminal_rows = any("terminal_results" in c for c in clients)
    # A later terminal packet is not another simulation step. Beyond the
    # legacy one-frame trailer require both original, ended SC2 responses.
    paired_end = not cutoff and all(
        c.get("terminal_ended") is True and c.get("terminal_step_loop") == clocks[0]
        and "terminal_results" in c and "terminal_last_action_loop" in c for c in clients
    )
    for client in clients:
        if "terminal_results" in client:
            rows = client["terminal_results"]
            if not isinstance(rows, list) or len(rows) != 2 or not all(isinstance(r, dict) for r in rows):
                return False
            table = {str(r.get("player_id")): r.get("result") for r in rows}
            if len(table) != 2 or table != client["reported_results"]:
                return False
        elif has_terminal_rows and not cutoff:
            return False
        step, observed = client.get("terminal_step_loop"), client.get("terminal_observation_loop")
        if "terminal_step_loop" in client and step is None and observed is None:
            return False
        if step is not None and step != clocks[0]:
            return False
        last_action = client.get("terminal_last_action_loop")
        if last_action is not None and (type(last_action) is not int or not 0 <= last_action <= clocks[0]):
            return False
        if observed is not None:
            if type(observed) is not int or observed < clocks[0]:
                return False
            if observed > clocks[0] + int(step is not None) and not paired_end:
                return False
    if any("sc2_player_id" in row for row in players):
        if {str(row.get("sc2_player_id")) for row in players} != {"1", "2"}:
            return False
    if cutoff:
        return True
    own = {str(pid): result for pid, result, _ in reports}
    if sorted(map(str, own.values())) != sorted(str(p.get("result")) for p in players):
        return False
    return all("sc2_player_id" not in p or own.get(str(p["sc2_player_id"])) == p.get("result")
               for p in players)


def valid_versus_outcome(info: dict[str, Any]) -> bool:
    """Accept only a completed, consistent pair of player results."""
    players = info.get("players") if isinstance(info, dict) else None
    if not isinstance(players, (list, tuple)) or len(players) != 2:
        return False
    engine = info.get("engine", {})
    if (not isinstance(engine, dict) or engine.get("clock_mismatch") is not None
            or engine.get("owner_conflict") is not None):
        return False
    if not all(isinstance(row, dict) for row in players):
        return False
    if any("player" in row for row in players):
        if tuple(row.get("player") for row in players) not in ((0, 1), (1, 0)):
            return False
    reasons = tuple(row.get("end_reason") for row in players)
    results = tuple(row.get("result") for row in players)
    cutoff = reasons == ("time_limit", "time_limit")
    if "clients" not in engine and any("sc2_player_id" in row for row in players):
        return False
    if "clients" in engine and not _consistent_client_reports(engine["clients"], players, cutoff=cutoff):
        return False
    if cutoff:
        return results == ("Result.Tie", "Result.Tie")
    return reasons == ("game_ended", "game_ended") and results in (
        ("Result.Victory", "Result.Defeat"),
        ("Result.Defeat", "Result.Victory"),
        ("Result.Tie", "Result.Tie"),
    )


class VersusMatch:
    """Shared game. ``wait_next`` returns whichever side is paused."""

    def __init__(
        self, *, backend: str = "sharpy",
        record_trajectory: bool = True,
        record_dir: Optional[str | Path] = None,
        evaluation_interval_seconds: float = 1.0,
        order_by_spawn: bool = False,
    ) -> None:
        from sc2bench_env.recording.engine import validate_interval
        self._evaluation_interval_seconds = validate_interval(evaluation_interval_seconds)
        if backend == "fake":
            if order_by_spawn:
                raise ValueError("Spawn-ordered seats require the SC2 backend")
            self._game = FakeVersusGame()
        elif backend == "sharpy":
            from sc2bench_env.backends.sharpy.versus import SharpyVersusGame
            self._game = SharpyVersusGame(order_by_spawn=order_by_spawn)
        else:
            raise ValueError("versus backend must be 'fake' or 'sharpy'")
        self._record_trajectory = record_trajectory
        self._record_root = resolve_record_dir(record_dir)
        self._match_dir: Optional[Path] = None
        self._console: Optional[_ConsoleLog] = None
        self._sides: list[Environment] = []
        self._tool_turns: dict[int, ToolTurn] = {}
        self._finished_turns: dict[int, DecisionBatch] = {}
        self._cursor = 0
        self._closed_match = False
        self._outcome: Optional[dict[str, Any]] = None

    def reset(self, config: EpisodeConfig) -> tuple[Any, Any]:
        if not isinstance(config, EpisodeConfig):
            raise TypeError("reset requires an EpisodeConfig")
        require_supported_own_race(config.race)
        require_supported_own_race(config.enemy_race)
        if not config.blocking_decisions:
            raise ValueError("versus matches require blocking decisions")
        if config.realtime:
            raise ValueError("versus matches require realtime=False for both decision clocks")
        if self._sides:
            self.close()
        # A previous close may have happened before either seat opened.
        # Detach the old records before anything in the new startup can fail.
        self._closed_match = False
        self._outcome = None
        self._sides = []
        self._tool_turns = {}
        self._finished_turns.clear()
        self._match_dir = None
        try:
            self._match_dir = self._allocate_dir(config)
            return self._open_players(config)
        except BaseException:
            try:
                self.close(end_reason="backend_error")
            except Exception:
                pass  # Preserve the original startup failure.
            raise

    def _open_players(self, config: EpisodeConfig) -> tuple[Any, Any]:
        replay = self._match_dir / "replay.SC2Replay" if self._record_trajectory else None
        self._game.set_replay_path(replay)
        snapshots = self._game.start(config)
        configs = (
            _player_config(config, race=config.race, enemy_race=config.enemy_race),
            _player_config(config, race=config.enemy_race, enemy_race=config.race),
        )
        observations = []
        for index, (backend, player_config, snapshot) in enumerate(
            zip(self._game.backends, configs, snapshots)
        ):
            environment = Environment(
                backend, record_trajectory=self._record_trajectory, record_dir=self._match_dir,
                evaluation_interval_seconds=self._evaluation_interval_seconds, record_console=False,
            )
            try:
                observations.append(environment.open_player(
                    player_config, snapshot, folder_name=f"player_{index}",
                ))
            finally:
                if not environment._closed:
                    self._sides.append(environment)
        # stdout and stderr belong to the shared process, not either agent's session.
        if self._record_trajectory:
            self._console = _ConsoleLog(self._match_dir / "log.txt")
            self._console.start()
        self._cursor = 0
        return observations[0], observations[1]

    def waiting(self) -> list[int]:
        return list(self._game.waiting())

    def wait_next(self, *, cancel_event=None) -> Optional[int]:
        """Block until one side needs a decision. None when the match is over."""
        while True:
            finished = self._game.finished()
            error = self._game.failure()
            if error is not None:
                raise RuntimeError(f"versus game failed: {error}") from error
            if finished:
                return None
            if cancel_event is not None and cancel_event.is_set():
                self.close(end_reason="caller_interrupted")
                return None
            waiting = self._game.waiting()
            if waiting:
                return self._choose(waiting)
            self._game.wait_for_change(1.0)

    def request(self, player: int) -> AgentInput:
        environment = self._side(player)
        if player not in self._game.waiting():
            raise RuntimeError(f"player {player} is not waiting for a decision")
        if player in self._finished_turns:
            raise RuntimeError(f"player {player} has a decision awaiting submission")
        self.collect(player)
        if environment.latest_observation is None:
            raise RuntimeError("player has no observation")
        turn = self._tool_turns.get(player)
        if turn is None:
            turn = environment.begin_tool_turn()
            self._tool_turns[player] = turn
        from sc2bench_env.interface.observations import agent_observation_view
        return AgentInput(
            agent_observation_view(environment.latest_observation), environment.latest_feedback,
            tuple(environment.tool_specs()), turn.call,
        )

    def finish_turn(self, player: int) -> DecisionBatch:
        turn = self._tool_turns.pop(player, None)
        if turn is None:
            raise ToolTurnError("missing_advance")
        decision = turn.finish()
        self._finished_turns[player] = decision
        return decision

    def record_protocol_error(
        self, player: int, code: str, *, agent_context: Optional[dict[str, Any]] = None,
    ) -> None:
        self._tool_turns.pop(player, None)
        self._finished_turns.pop(player, None)
        self._side(player).record_protocol_error(code, agent_context=agent_context)

    def collect(self, player: int) -> None:
        environment = self._side(player)
        if not environment.has_pending_decision:
            return
        snapshot = environment.backend.snapshot()
        if player in self._game.waiting() or snapshot.terminated or self._game.finished():
            environment.complete_pending()

    def submit(
        self, player: int, decision: DecisionBatch, *, agent_context: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Release this side with a finished DecisionBatch."""
        if not isinstance(decision, DecisionBatch):
            raise TypeError("submit requires a DecisionBatch from finish_turn")
        if player not in self._game.waiting():
            raise RuntimeError(f"player {player} is not waiting for a decision")
        # In mirror matches both players may have identical orders.
        if self._finished_turns.get(player) is not decision:
            raise RuntimeError(f"batch does not belong to player {player}'s current decision")
        del self._finished_turns[player]
        self.collect(player)
        return self._side(player).release_decision(decision, agent_context=agent_context)

    def outcome(self) -> dict[str, Any]:
        if self._outcome is not None:
            return self._outcome
        return self._read_outcome()

    def close(self, *, end_reason: str = "closed_by_caller") -> None:
        if self._closed_match:
            return
        try:
            self._close_players(end_reason)
        finally:
            self._finished_turns.clear()
            self._tool_turns.clear()
            if self._console is not None:
                self._console.stop()
                self._console = None

    def _close_players(self, end_reason: str) -> None:
        self._game.close(end_reason=end_reason)
        for player in range(len(self._sides)):
            if self._sides[player].has_pending_decision:
                self._sides[player].complete_pending()
        for side in self._sides:
            if not side._closed:
                side.close(end_reason=end_reason)
        self._outcome = self._read_outcome()
        self._closed_match = True

    def _side(self, player: int) -> Environment:
        if player not in (0, 1) or player >= len(self._sides):
            raise IndexError("versus player must be 0 or 1")
        return self._sides[player]

    def _choose(self, waiting: list[int]) -> int:
        for offset in range(2):
            player = (self._cursor + offset) % 2
            if player in waiting:
                self._cursor = (player + 1) % 2
                return player
        return waiting[0]

    def _allocate_dir(self, config: EpisodeConfig) -> Path:
        root = self._record_root
        root.mkdir(parents=True, exist_ok=True)
        name = episode_folder_name({**config.to_dict(), "opponent": "agent"})
        suffix = 1
        while True:
            directory = root / (name if suffix == 1 else f"{name}_{suffix}")
            try:
                directory.mkdir()
            except FileExistsError:
                suffix += 1
                continue
            return directory

    def _read_outcome(self) -> dict[str, Any]:
        players = []
        seat_info = getattr(self._game, "seat_info", ())
        for index, side in enumerate(self._sides):
            summary = side.recorder.summary if side.recorder is not None else None
            snapshot = None
            try:
                snapshot = side.backend.snapshot()
            except Exception:
                snapshot = None
            result = None if summary is None else summary.get("result")
            reason = None if summary is None else summary.get("end_reason")
            if reason is None and snapshot is not None and getattr(snapshot, "terminated", False):
                result = getattr(snapshot, "result", None)
                reason = side._episode_end_reason(snapshot)
            players.append({
                "player": index,
                "episode_id": side.recorder.episode_id if side.recorder is not None else None,
                **(seat_info[index] if seat_info else {}),
                "result": result,
                "end_reason": reason,
                "record_dir": None if side.record_path is None else str(side.record_path),
            })
        diagnostics = getattr(self._game, "diagnostics", None)
        return {
            "record_dir": None if self._match_dir is None else str(self._match_dir),
            "players": players,
            **({"engine": diagnostics()} if diagnostics else {}),
        }


def run_versus(
    match: VersusMatch,
    agent: Any,
    opponent: Any,
    config: EpisodeConfig,
    *,
    max_decisions: int = 500,
    verbose: bool = True,
    cancel_event=None,
) -> dict[str, Any]:
    """Ask whichever side is paused. The two agents are independent.

    ``agent`` plays the configured race and ``opponent`` plays ``enemy_race``.
    They do not have to be the same class or share a model. Each is called with
    an ``AgentInput`` and must return an ``AgentTurn``. Self-play with chat
    agents requires a separate conversation for each seat.
    ``max_decisions`` is counted per side.
    """
    agents = (agent, opponent)
    if agent is opponent and isinstance(getattr(agent, "messages", None), list):
        raise ValueError("Use separate agent instances for the two players' message histories")
    if type(max_decisions) is not int or max_decisions < 1:
        raise ValueError("max_decisions must be a positive integer")
    match.reset(config)
    calls = [0, 0]
    try:
        while True:
            player = match.wait_next(cancel_event=cancel_event)
            if player is None:
                break
            if cancel_event is not None and cancel_event.is_set():
                match.close(end_reason="caller_interrupted")
                break
            if calls[player] >= max_decisions:
                match.close(end_reason="decision_limit")
                break
            request = match.request(player)
            if verbose:
                label = getattr(agents[player], "__name__", None) or type(agents[player]).__name__
                print(
                    f"player={player} agent={label} round={calls[player] + 1} "
                    f"game_seconds={request.observation.game.game_time_seconds:.1f}",
                    flush=True,
                )
            try:
                turn = agents[player](request)
            except AgentStopped as stop:
                if stop.agent_context is not None:
                    match.record_protocol_error(
                        player, stop.end_reason, agent_context=stop.agent_context,
                    )
                match.close(end_reason=stop.end_reason)
                break
            if not isinstance(turn, AgentTurn):
                if cancel_event is not None and cancel_event.is_set():
                    match.close(end_reason="caller_interrupted")
                    break
                match.record_protocol_error(player, "agent_protocol_error")
                match.close(end_reason="agent_protocol_error")
                break
            for failure in turn.call_failures:
                info = match._side(player).record_agent_call_failure(failure)
                if info["terminated"]:
                    break
            else:
                info = None
            if info and info["terminated"]:
                match._tool_turns.pop(player, None)
                break
            cancelled = cancel_event is not None and cancel_event.is_set()
            if cancelled or turn.stop_after_call_failures:
                # Account for returned calls even if their actions are discarded.
                match._side(player).record_agent_calls(turn.agent_context)
                match._tool_turns.pop(player).abort()
                match.close(end_reason="caller_interrupted" if cancelled else "agent_call_failed")
                if not cancelled and turn.call_failures:
                    failure = turn.call_failures[-1]
                    if failure.get("api_retryable") is False and failure.get("api_http_status") in (401, 402, 403):
                        return {**match.outcome(), "blocked_player": player,
                                "http_status": failure["api_http_status"]}
                break
            try:
                batch = match.finish_turn(player)
            except ToolTurnError as error:
                match.record_protocol_error(player, error.code, agent_context=turn.agent_context)
                match.close(end_reason="agent_protocol_error")
                break
            match.submit(player, batch, agent_context=turn.agent_context)
            calls[player] += 1
    finally:
        match.close()
    return match.outcome()
