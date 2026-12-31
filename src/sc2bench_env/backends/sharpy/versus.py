"""One SC2 game, two BenchBots. Each bot pauses on its own advance."""
from __future__ import annotations


import asyncio
import logging
import math
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

from sc2bench_env.backends.base import Backend, BackendSnapshot
from sc2bench_env.backends.sharpy.backend import SharpyBackend, _parse_race
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.runtime.scheduler import DecisionTrigger
from sc2bench_env.runtime.task import Demand
from sc2bench_env.runtime.task_manager import DemandUpdate
from sc2bench_env.versus.results import FRAMES_PER_SECOND, deadline_loop

logger = logging.getLogger("sc2bench_env.backends.sharpy.versus")

# Use the same multiplayer client as the Linux benchmark. BurnySC2's
# run_game(sc2_version=...) only passes that option to the host.
VERSUS_BUILD = 75689
VERSUS_DATA = "B89B5D6FA7CBF6452E721311BFBC6CB2"


def _verify_pair(pings):
    builds = [(int(p.base_build), p.data_version.upper(), int(p.data_build)) for p in pings]
    if builds != [(VERSUS_BUILD, VERSUS_DATA, VERSUS_BUILD)] * 2:
        raise RuntimeError(f"Unexpected SC2 multiplayer clients (expected 4.10.0): {builds}")


async def _run_clients(clients, games, *, peer_exit_timeout=30.0):
    tasks = [asyncio.create_task(game) for game in games]
    try:
        # wait() leaves the tasks alone if the parent is cancelled. BurnySC2
        # tries to drain a reply even on cancellation, so close sockets first.
        # FIRST_EXCEPTION ignores a cancelled child. Its peer may be waiting
        # for that child at either step barrier, with no further wakeup.
        pending = set(tasks)
        while pending:
            # A live match can wait for inference. Once one client has
            # finished, only the final response and replay export remain.
            timeout = None if len(pending) == len(tasks) else peer_exit_timeout
            done, pending = await asyncio.wait(pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                raise RuntimeError("SC2 peer did not finish after the other client exited")
            for task in done:
                task.result()
        return [task.result() for task in tasks]
    except BaseException:
        await asyncio.gather(*(c._ws.close() for c in clients), return_exceptions=True)
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _play_pair(game_map, players, seed, sync):
    """Keep both clients alive until each has received its final observation."""
    from sc2.client import Client
    from sc2.main import _play_game, _setup_host_game
    from sc2.paths import BINPATH, PF, Paths
    from sc2.portconfig import Portconfig
    from sc2.sc2process import SC2Process

    build = f"Base{VERSUS_BUILD}"
    executable = Paths.BASE / "Versions" / build / BINPATH[PF]
    if not executable.is_file():
        raise RuntimeError(f"SC2 4.10.0 is required for agent vs agent: {executable}")
    options = dict(base_build=build, data_hash=VERSUS_DATA)
    async with SC2Process(**options) as host, SC2Process(**options) as guest:
        replies = await asyncio.gather(host.ping(), guest.ping())
        _verify_pair([r.ping for r in replies])
        sync.build = dict(base_build=VERSUS_BUILD, data_version=VERSUS_DATA,
                          data_build=int(replies[0].ping.data_build))
        clients = (await _setup_host_game(host, game_map, players, False, seed), Client(guest._ws))
        ports = Portconfig()

        async def play(player, client):
            client.raw_affects_selection = getattr(player.ai, "raw_affects_selection", False)
            result = await _play_game(player, client, False, ports, None, None)
            # BurnySC2 also returns Defeat on a failed on_start/step. Only
            # the two actual player results constitute a natural finish.
            if not player.ai.bridge.should_leave() and set(client._game_result or {}) != {1, 2}:
                raise RuntimeError("SC2 multiplayer client exited without a terminal observation")
            sync.stop_stepping()
            return result

        results = await _run_clients(clients, (play(p, c) for p, c in zip(players, clients)))
        await asyncio.gather(*(c.leave() for c in clients))
        await asyncio.gather(*(c.quit() for c in clients))
        return results


def _disconnect_after_recorded_result(exc: BaseException, players) -> bool:
    """python-sc2 quits both clients, and the first cleanup closes the other socket."""
    if not isinstance(exc, ConnectionError):
        return False
    return all(
        player._bridge.snapshot.terminated
        and player._bridge.snapshot.end_reason not in {None, "backend_error"}
        and not str(player._bridge.snapshot.end_reason).startswith("error:")
        for player in players
    )


def _side_config(config: EpisodeConfig, *, race: str, enemy_race: str) -> EpisodeConfig:
    return replace(config, race=race, enemy_race=enemy_race, blocking_decisions=True)


class _VersusSync:
    """Pair only these two clients, which run on the same asyncio loop."""

    def __init__(self) -> None:
        self._gates = {}
        self.frames = {}
        self.terminal_clocks = {}
        self.bridges = {}
        self._unpaired = {}
        self.mismatch = None
        self.owner_conflict = None
        self.build = None
        self._step_gates = {}
        self._stopping = False
        self._deadline_has_result = False
        self.partial_steps = 0

    def stop_stepping(self):
        self._stopping = True
        # A peer may still be paused for a decision on an unmatched live
        # frame. Never turn leave()'s synthetic Defeat into a real outcome.
        for pid, _, _, terminal in self._unpaired.values():
            if terminal:
                continue  # The peer can still be reading its final observation.
            bridge = self.bridges[pid]
            if not self._requested_exit(bridge):
                bridge.request_leave(end_reason="desync")
        for gate in self._step_gates.values():
            gate.set()
        self._step_gates.clear()

    @staticmethod
    def _requested_exit(bridge):
        return any(b.should_leave() for b in (bridge, *bridge.companions))

    async def ready_to_step(self):
        """Neither client advances while its peer is deciding or submitting actions."""
        return await self._pair_step("actions")

    async def _pair_step(self, phase):
        if self._stopping:
            return False
        gate = self._step_gates.pop(phase, None)
        if gate is None:
            self._step_gates[phase] = gate = asyncio.Event()
            await gate.wait()
        else:
            gate.set()
        return not self._stopping

    def can_request_decision(self):
        return (not self._stopping and not self._unpaired
                and self.mismatch is None and self.owner_conflict is None)

    def observe(self, player_id, iteration, game_loop, bridge, own_tags=frozenset(), *, terminal=False):
        """Compare engine observations for the same SC2 step, independent of agent turns."""
        if self.mismatch is not None or self.owner_conflict is not None:
            return False
        peer = self._unpaired.get(iteration)
        if self._stopping and peer is None and not terminal and not self._requested_exit(bridge):
            return False
        self.bridges.setdefault(player_id, bridge)
        self.frames[player_id] = (iteration, game_loop)
        # Callbacks need not alternate. Keep an observation until its peer
        # reaches the same iteration, even if another frame has arrived.
        if peer is None:
            self._unpaired[iteration] = (player_id, game_loop, own_tags, terminal)
            return True
        # A platform leave can produce a terminal reply for the other
        # client on the very same frame as the departing client's cutoff.
        if peer[1] != game_loop or (peer[3] != terminal and not self._requested_exit(bridge)):
            self.mismatch = {"iteration": iteration, "game_loops": {
                str(peer[0]): peer[1], str(player_id): game_loop}}
            if peer[3] != terminal:
                self.mismatch["terminal"] = {str(peer[0]): peer[3], str(player_id): terminal}
            logger.error("Versus clock mismatch: %s", self.mismatch)
            return False
        elif not peer[2].isdisjoint(own_tags):
            # The same live unit cannot belong to both players. This check
            # works even when fog hides each army from the other client.
            self.owner_conflict = {"iteration": iteration, "game_loop": game_loop,
                                   "tag": min(peer[2] & own_tags)}
            logger.error("Conflicting SC2 unit owners: %s", self.owner_conflict)
            return False
        # The first bot may already be paused at this frame. Publish the
        # pair only after validation, even if the second bot keeps playing.
        del self._unpaired[iteration]
        first = self.bridges[peer[0]]
        if first is not None and first.notify is not None and first.decision_reached.is_set():
            first.notify.set()
        return True

    async def _meet(self, phase):
        gate = self._gates.get(phase)
        if gate is not None:
            gate.set()
            return
        self._gates[phase] = gate = asyncio.Event()
        try:
            await asyncio.wait_for(gate.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("Versus peer did not reach %s during shutdown", phase)

    def bind(self, client, player_id=None):
        leave, quit_client = client.leave, client.quit
        left = False
        if player_id is not None:
            step, observation = client.step, client.observation
            target = step_loop = None
            at_deadline = False

            async def advance_frames(step_size=None):
                nonlocal target, step_loop, at_deadline
                # A short step must finish before either bot gets an observation.
                # Otherwise the other SC2 process may still be blocking in Step.
                start = self.frames[player_id][1]
                target = start + (step_size or client.game_step)
                limit = self.bridges[player_id].max_game_time
                at_deadline = limit is not None and target / FRAMES_PER_SECOND >= limit
                if at_deadline:
                    target = deadline_loop(limit)
                    if target <= start:
                        # BurnySC2 interprets a step of zero as a full step.
                        raise RuntimeError(f"SC2 player {player_id} attempted to step past the deadline")
                current = start
                while True:
                    response = await step(target - current)
                    step_loop = (response.step.simulation_loop
                                 if response.step.HasField("simulation_loop") else None)
                    if not client.in_game or step_loop is None or step_loop == target:
                        break
                    if not current < step_loop < target:
                        raise RuntimeError(f"SC2 player {player_id} advanced {current} -> {step_loop}, expected {target}")
                    self.partial_steps += 1
                    current = step_loop
                # BurnySC2 requests an observation as soon as step() returns.
                # The peer may still need another RequestStep to reach this frame.
                await self._pair_step("simulation")
                return response

            async def read_observation(*args, **kwargs):
                response = await observation(*args, **kwargs)
                if target is not None and not response.observation.player_result:
                    # Both clients can return the same old frame. Read again
                    # without stepping or issuing commands on that frame.
                    if response.observation.observation.game_loop < target:
                        response = await observation(*args, **kwargs)
                    if not response.observation.player_result:
                        frame = response.observation.observation.game_loop
                        if frame != target or step_loop not in (None, frame):
                            raise RuntimeError(f"Invalid live SC2 frame for player {player_id}: "
                                               f"step={step_loop}, observation={frame}, target={target}")
                if at_deadline:
                    # A natural result on the last frame takes precedence over
                    # leaving for time. Confirm it before either bot sees a draw.
                    self._deadline_has_result |= bool(response.observation.player_result)
                    await self._pair_step("deadline")
                    if self._deadline_has_result and not response.observation.player_result:
                        response = await observation(*args, **kwargs)
                        if not response.observation.player_result:
                            raise RuntimeError(f"SC2 player {player_id} did not confirm the deadline result")
                if response.observation.player_result:
                    from sc2.data import Result, Status

                    # BurnySC2 calls on_end directly, skipping the last on_step.
                    # A results-only response may omit the observation's clock.
                    state = response.observation.observation
                    observed = state.game_loop if state.HasField("game_loop") else None
                    if observed == 0xFFFFFFFF:
                        observed = None
                    iteration, start = self.frames[player_id]
                    # SC2 may append terminal frames after the last acknowledged
                    # step. Preserve the original packet's evidence even on failure.
                    frame = step_loop if step_loop is not None else observed
                    last_action = max((a.game_loop for a in response.observation.actions), default=None)
                    ended = client._status == Status.ended
                    self.terminal_clocks[player_id] = dict(
                        terminal_step_loop=step_loop, terminal_observation_loop=observed,
                        terminal_ended=ended, terminal_last_action_loop=last_action,
                        # Keep both original rows before on_end or leave can
                        # change the client's result table.
                        terminal_results=[dict(player_id=r.player_id, result=str(Result(r.result)))
                                          for r in response.observation.player_result],
                    )
                    if (frame is None or target is None or not start <= frame <= target
                            or (observed is not None and observed < frame)
                            or (last_action is not None and last_action > frame)
                            or (observed is not None and observed > frame + 1 and not ended)):
                        raise RuntimeError(f"Invalid terminal SC2 frame for player {player_id}: "
                                           f"step={step_loop}, observation={observed}, target={target}")
                    bridge = self.bridges[player_id]
                    with bridge.lock:
                        bridge.snapshot.game_time_seconds = frame / FRAMES_PER_SECOND
                    if not self.observe(player_id, iteration + 1, frame, bridge, terminal=True):
                        for side in (bridge, *bridge.companions):
                            side.request_leave(end_reason="desync")
                return response

            client.step = advance_frames
            client.observation = read_observation

        async def leave_once():
            nonlocal left
            # An explicit cutoff leaves inside _after_step. BurnySC2 also
            # calls leave after on_end, including on a natural game result.
            if not left:
                left = True
                self.stop_stepping()
                await self._meet("leave")  # host has finished exporting its replay
                await leave()

        async def quit_together():
            # The first SC2Process.__aexit__ kills BOTH clients. Wait until
            # the other client has received its final response as well.
            try:
                await quit_client()
            finally:
                await self._meet("quit")

        client.leave = leave_once
        client.quit = quit_together


class _SharpyPlayerBackend(Backend):
    def __init__(self, game: "SharpyVersusGame", index: int) -> None:
        self._game = game
        self._index = index

    def _player(self) -> SharpyBackend:
        return self._game.seats[self._index]

    def start_episode(self, config: EpisodeConfig) -> BackendSnapshot:
        raise RuntimeError("VersusMatch starts the shared game")

    def submit(self, tasks: list[Demand]) -> None:
        self._player().submit(tasks)

    def run_until(self, trigger: DecisionTrigger) -> bool:
        raise RuntimeError("versus sides are released individually")

    def release(self, trigger: DecisionTrigger) -> None:
        self._player().release(trigger)

    def collect_updates(self) -> list[DemandUpdate]:
        return self._player().collect_updates()

    def collect_execution_events(self) -> list[dict]:
        return self._player().collect_execution_events()

    def snapshot(self) -> BackendSnapshot:
        return self._player().snapshot()

    def set_evaluation_sink(self, sink) -> None:
        self._player().set_evaluation_sink(sink)

    def record_current_evaluation(self) -> None:
        self._player().record_current_evaluation()

    def close_episode(self) -> None:
        self._game.close()


class SharpyVersusGame:
    def __init__(self, *, startup_timeout_seconds: float = 120.0, order_by_spawn: bool = False) -> None:
        self.startup_timeout_seconds = startup_timeout_seconds
        self.order_by_spawn = order_by_spawn
        # Physical order owns the replay and SC2 runner results. Logical seats
        # own the agents, decision clocks and player_N record directories.
        self.players = (SharpyBackend(), SharpyBackend())
        self.seats = self.players
        self.seat_info = ()
        self._opening_bots = ()
        self._sync = _VersusSync()
        self.backends = (_SharpyPlayerBackend(self, 0), _SharpyPlayerBackend(self, 1))
        self._notify = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None
        self._closed = False
        self._replay_path: Optional[Path] = None

    def set_replay_path(self, path: Optional[Path]) -> None:
        self._replay_path = path

    def _bind_spawn_seats(self, bots) -> None:
        """Both clients are paused at their first decision. No model has run yet."""
        if len(bots) != 2 or {bot.player_id for bot in bots} != {1, 2}:
            raise ValueError("Missing SC2 player identities for paired match")
        positions = []
        for bot in bots:
            pos = bot.start_location
            if pos is None or len(pos) != 2 or not all(map(math.isfinite, pos)):
                raise ValueError("Missing SC2 starting position for paired match")
            if len(bot.enemy_start_locations) != 1:
                raise ValueError("Paired matches require a map with two starting locations")
            positions.append(tuple(pos))
        if positions[0] == positions[1]:
            raise ValueError("Paired starting positions must be distinct")
        order = sorted(range(2), key=positions.__getitem__)
        self.seats = tuple(self.players[i] for i in order)
        self.seat_info = tuple(dict(sc2_player_id=bots[i].player_id, start_location=positions[i])
                               for i in order)

    def start(self, config: EpisodeConfig) -> tuple[BackendSnapshot, BackendSnapshot]:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("The previous SC2 versus thread is still running")
        if self.order_by_spawn and config.race != config.enemy_race:
            raise ValueError("Spawn-ordered seats require a mirror match")
        self.seats, self.seat_info = self.players, ()
        self._sync = _VersusSync()
        left = _side_config(config, race=config.race, enemy_race=config.enemy_race)
        right = _side_config(config, race=config.enemy_race, enemy_race=config.race)
        self.players[0].set_replay_path(self._replay_path)
        self.players[1].set_replay_path(None)
        self.players[0].prepare_for_versus(left)
        self.players[1].prepare_for_versus(right)
        self.players[0]._bridge.companions = [self.players[1]._bridge]
        self.players[1]._bridge.companions = [self.players[0]._bridge]
        outcome_lock = threading.Lock()
        self.players[0]._bridge.outcome_lock = outcome_lock
        self.players[1]._bridge.outcome_lock = outcome_lock
        self.players[0]._bridge.notify = self._notify
        self.players[1]._bridge.notify = self._notify
        self._error = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="sc2bench-versus", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + self.startup_timeout_seconds
        for player in self.players:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not player._bridge.ready.wait(timeout=remaining):
                self.close()
                raise TimeoutError(
                    f"SC2/Sharpy versus did not become ready within {self.startup_timeout_seconds}s"
                )
        if self._error is not None:
            self.close()
            raise RuntimeError(f"SC2/Sharpy versus failed to start: {self._error}") from self._error
        matched = getattr(self.players[0]._bridge, "knowledge_snapshot", None)
        for player in self.players:
            player.knowledge_snapshot = matched
        if matched is not None:
            from sc2bench_env.catalog.knowledge import activate_game_data

            activate_game_data(matched)
        if self.order_by_spawn:
            try:
                self._bind_spawn_seats(self._opening_bots)
            except Exception:
                self.close()
                raise
            finally:
                self._opening_bots = ()
        else:
            self.seat_info = tuple(dict(sc2_player_id=p._bridge.sc2_player_id) for p in self.players)
        return self.seats[0].snapshot(), self.seats[1].snapshot()

    def waiting(self) -> list[int]:
        paused = [index for index, player in enumerate(self.seats) if player.is_waiting()]
        return paused if self._sync.can_request_decision() else []

    def diagnostics(self):
        """Persist raw evidence separately from agent observations and adjudicated results."""
        clients = []
        for pid, (iteration, frame) in sorted(self._sync.frames.items()):
            bridge = self._sync.bridges[pid]
            clients.append({
                "sc2_player_id": pid, "iteration": iteration, "game_loop": frame,
                **self._sync.terminal_clocks.get(pid, {}),
                "raw_result": str(bridge.raw_own_result) if bridge.raw_result_ready else None,
                "reported_results": {str(k): str(v) for k, v in bridge.raw_all_results.items()},
            })
        return {
            "build": self._sync.build,
            "clock_mismatch": self._sync.mismatch,
            "owner_conflict": self._sync.owner_conflict,
            "partial_steps": self._sync.partial_steps,
            "clients": clients,
        }

    def wait_for_change(self, timeout: float) -> None:
        self._notify.wait(timeout=timeout)
        self._notify.clear()

    def finished(self) -> bool:
        if self._error is not None:
            return True
        # on_end marks both snapshots terminated before the host saves the replay.
        # Wait until that thread exits so the replay file is already written.
        if self._thread is not None and self._thread.is_alive():
            return False
        if not self._started_ready():
            return False
        return all(player.snapshot().terminated for player in self.players)

    def _started_ready(self) -> bool:
        return all(player._bridge.ready.is_set() for player in self.players)

    def _publish_runner_results(self, results) -> None:
        """Fill missing on_end callbacks through the same two-client adjudication."""
        bridges = [player._bridge for player in self.players]
        bridges[0].publish_group_outcome()
        if all(bridge.snapshot.terminated for bridge in bridges):
            return
        if not isinstance(results, (list, tuple)) or len(results) != len(bridges):
            raise RuntimeError("SC2 runner returned without a result for each player")
        for bridge, result in zip(bridges, results):
            if not bridge.raw_result_ready:
                if result is None:
                    raise RuntimeError("SC2 runner returned without a game result")
                bridge.note_raw_result(result, {})

    def failure(self) -> Optional[BaseException]:
        return self._error

    def close(self, end_reason: str = "closed_by_caller") -> None:
        if self._closed:
            return
        self._closed = True
        for player in self.players:
            player._bridge.request_leave(end_reason=end_reason)
            player._bridge.decision_reached.set()
            player._bridge.advance_allowed.set()
        self._notify.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=30.0)
            if self._thread.is_alive():
                # Its finally block still owns both bridges. Never let it
                # wake or terminate a subsequent game on this instance.
                logger.error("SC2 versus thread did not stop within 30 seconds")
                return
        self._thread = None

    def _run(self) -> None:
        loop = None
        original_signal = None
        try:
            from sc2bench_env.backends.sharpy.compat import quiet_sc2_client, register_modern_terran_abilities
            from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

            quiet_sc2_client()
            register_modern_terran_abilities()
            _ensure_runtime_paths()
            import signal

            from sc2 import maps
            from sc2.player import Bot

            from sc2bench_env.backends.sharpy.bot import BenchBot

            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            original_signal = signal.signal

            def threadsafe_signal(signum, handler):  # type: ignore[no-untyped-def]
                try:
                    return original_signal(signum, handler)
                except ValueError:
                    return signal.SIG_DFL

            signal.signal = threadsafe_signal  # type: ignore[assignment]
            left, right = self.players
            assert left._config is not None and right._config is not None
            assert left._adapter is not None and right._adapter is not None
            bots = (BenchBot(left._bridge, left._adapter, "SC2Bench", versus_sync=self._sync),
                    BenchBot(right._bridge, right._adapter, "SC2Bench2", versus_sync=self._sync))
            if self.order_by_spawn:
                self._opening_bots = bots
            results = loop.run_until_complete(_play_pair(
                maps.get(left._config.map_name),
                [Bot(_parse_race(left._config.race), bots[0]),
                 Bot(_parse_race(right._config.race), bots[1])],
                left._config.seed, self._sync,
            ))
            self._publish_runner_results(results)
        except BaseException as exc:
            if _disconnect_after_recorded_result(exc, self.players):
                logger.warning("SC2 closed the versus connection after both results were recorded: %s", exc)
            else:
                logger.exception("Sharpy versus game thread failed")
                self._error = exc
                for player in self.players:
                    if not player._bridge.snapshot.terminated:
                        player._bridge.on_game_end(f"error:{exc}")
        finally:
            if original_signal is not None:
                signal.signal = original_signal
            if loop is not None:
                loop.close()
                asyncio.set_event_loop(None)
            for player in self.players:
                player._bridge.stopped.set()
                player._bridge.ready.set()
                player._bridge.decision_reached.set()
                player._bridge.advance_allowed.set()
            self._notify.set()
