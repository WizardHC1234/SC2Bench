"""BurnySC2 leaves twice on explicit exit and kills both processes on first quit."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from s2clientprotocol import sc2api_pb2 as sc_pb
from sc2.client import Client
from sc2.data import Result, Status

from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.backends.sharpy import bot
from sc2bench_env.backends.sharpy.backend import _Bridge
from sc2bench_env.backends.sharpy.versus import (
    VERSUS_BUILD, VERSUS_DATA, SharpyVersusGame, _VersusSync, _verify_pair, _run_clients,
)
from sc2bench_env.interface.config import EpisodeConfig


def test_default_seats_capture_physical_player_ids_without_reordering(monkeypatch):
    game = SharpyVersusGame()

    def opening():
        for player, pid in zip(game.players, (2, 1)):
            player._bridge.sc2_player_id = pid
            player._bridge.ready.set()

    monkeypatch.setattr(game, "_run", opening)
    game.start(EpisodeConfig())
    assert game.seats == game.players
    assert game.seat_info == ({"sc2_player_id": 2}, {"sc2_player_id": 1})
    game.close()


def test_close_timeout_cannot_rebind_players_under_a_running_thread(monkeypatch):
    game = SharpyVersusGame()
    monkeypatch.setattr(game, "_run", lambda: [p._bridge.ready.set() for p in game.players])
    thread = game._thread = MagicMock()
    thread.is_alive.return_value = True
    original = [p._bridge for p in game.players]
    game.close()
    thread.join.assert_called_once()
    with pytest.raises(RuntimeError, match="previous"):
        game.start(EpisodeConfig())
    assert [p._bridge for p in game.players] == original
    assert all(p.should_leave() for p in original)


def test_setup_error_wakes_both_players(monkeypatch):
    from sc2bench_env.backends.sharpy import compat

    game = SharpyVersusGame(startup_timeout_seconds=2)
    monkeypatch.setattr(compat, "quiet_sc2_client", MagicMock(side_effect=OSError("setup failure")))
    with pytest.raises(RuntimeError, match="setup failure"):
        game.start(EpisodeConfig())
    assert all(p._bridge.stopped.is_set() for p in game.players)


def test_failed_start_does_not_call_uninitialized_sharpy_managers(monkeypatch):
    side = object.__new__(bot.BenchBot)
    side.bridge = _Bridge()
    side._client = SimpleNamespace(_game_result=None)
    side._versus_sync = _VersusSync()
    side._save_replay_once = AsyncMock()
    finish = AsyncMock()
    monkeypatch.setattr(bot.KnowledgeBot, "on_end", finish)
    asyncio.run(side.on_end("Result.Defeat"))
    finish.assert_not_awaited()
    assert not side.bridge.raw_result_ready
    side._client._game_result = {1: "Result.Defeat", 2: "Result.Victory"}
    asyncio.run(side.on_end("Result.Defeat"))
    finish.assert_awaited_once()
    assert side.bridge.raw_result_ready


def test_unmatched_live_frame_is_not_a_resignation():
    sync = _VersusSync()
    left, right = _Bridge(), _Bridge()
    left.companions, right.companions = [right], [left]
    assert sync.observe(1, 10, 100, left)
    assert sync.observe(2, 10, 100, right)
    assert sync.observe(2, 11, 110, right)
    right.advance_allowed.clear()
    sync.stop_stepping()
    assert right.advance_allowed.is_set()
    assert right.snapshot.end_reason == "desync"
    right.on_game_end("Result.Defeat")
    assert right.snapshot.end_reason == "desync"


def test_stopped_client_accepts_only_intentional_cutoff_on_late_frame():
    sync = _VersusSync()
    left, right = _Bridge(), _Bridge()
    left.companions, right.companions = [right], [left]
    sync.stop_stepping()
    assert not sync.observe(2, 11, 110, right)
    left.request_leave(end_reason="time_limit")
    assert sync.observe(2, 11, 110, right)


def test_terminal_and_live_observations_on_the_same_frame_cannot_pair():
    sync = _VersusSync()
    assert sync.observe(1, 10, 100, _Bridge(), terminal=True)
    assert not sync.observe(2, 10, 100, _Bridge())
    assert sync.mismatch["terminal"] == {"1": True, "2": False}


@pytest.mark.parametrize("first", [1, 2])
@pytest.mark.parametrize("peer_state", ["live", "ended", "wrong_frame", "wrong_owner"])
def test_decision_waits_for_peer_frame_but_not_for_peer_decision(first, peer_state):
    game = SharpyVersusGame()
    sync = game._sync
    second = 3 - first
    early = game.players[first - 1]._bridge
    late = game.players[second - 1]._bridge
    early.notify = late.notify = game._notify
    late.advance_allowed.set()  # The other agent chose a longer interval.
    early.ready.set()
    late.ready.set()
    assert sync.observe(first, 12, 120, early, {101})
    early.decision_reached.set()
    game._notify.clear()  # The match thread already handled the first notification.
    assert game.waiting() == []
    assert sync.observe(second, 12, 110 if peer_state == "wrong_frame" else 120, late,
                        {101} if peer_state == "wrong_owner" else {202},
                        terminal=peer_state == "ended") == (peer_state == "live")
    if peer_state == "live":
        assert game._notify.is_set()
        assert game.waiting() == [first - 1]
    else:
        assert game.waiting() == []


def test_terminal_then_late_live_frame_retains_both_clocks():
    sync = _VersusSync()
    assert sync.observe(1, 11, 110, _Bridge(), terminal=True)
    sync.stop_stepping()
    assert not sync.observe(2, 11, 110, _Bridge())
    assert sync.mismatch["terminal"] == {"1": True, "2": False}
    assert sync.frames == {1: (11, 110), 2: (11, 110)}


def test_terminal_reply_to_explicit_cutoff_must_match_departing_clients_loop():
    sync = _VersusSync()
    left, right = _Bridge(max_game_time=6), _Bridge(max_game_time=6)
    left.companions, right.companions = [right], [left]
    left.sc2_player_id, right.sc2_player_id = 1, 2
    assert sync.observe(1, 14, 135, left)
    left.on_frame(snapshot=BackendSnapshot(game_time_seconds=135 / 22.4),
                  in_production_units={}, in_progress_buildings={}, in_progress_research={}, macro_errors={})
    sync.stop_stepping()
    left.note_raw_result(Result.Defeat, {1: Result.Defeat})
    assert sync.observe(2, 14, 135, right, terminal=True)
    right.note_raw_result(Result.Victory, {1: Result.Defeat, 2: Result.Victory})
    assert sync.mismatch is None
    assert left.snapshot.end_reason == right.snapshot.end_reason == "time_limit"
    assert left.snapshot.result == right.snapshot.result == "Result.Tie"


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_peer_failure_closes_sockets_before_draining_blocked_step(failure):
    async def scenario():
        blocked, closed, drained = asyncio.Event(), asyncio.Event(), asyncio.Event()
        clients = [SimpleNamespace(_ws=SimpleNamespace(close=AsyncMock(side_effect=closed.set)))
                   for _ in range(2)]

        async def fail():
            await blocked.wait()
            raise failure("client failed")

        async def wait_for_reply():
            blocked.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                assert closed.is_set()
                await closed.wait()
                drained.set()
                raise

        with pytest.raises(failure, match="client failed" if failure is RuntimeError else None):
            await asyncio.wait_for(_run_clients(clients, [fail(), wait_for_reply()]), 2)
        assert drained.is_set()
        for client in clients:
            client._ws.close.assert_awaited_once()

    asyncio.run(scenario())


def test_silent_peer_only_times_out_after_the_other_client_exits():
    async def scenario():
        clients = [SimpleNamespace(_ws=SimpleNamespace(close=AsyncMock())) for _ in range(2)]
        release = asyncio.Event()

        async def first():
            await release.wait()
            return Result.Victory

        async def silent():
            await asyncio.Event().wait()

        pair = asyncio.create_task(_run_clients(clients, [first(), silent()], peer_exit_timeout=0.01))
        await asyncio.sleep(0.05)
        assert not pair.done()
        release.set()
        with pytest.raises(RuntimeError, match="peer did not finish"):
            await pair
        for client in clients:
            client._ws.close.assert_awaited_once()

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


def test_first_success_waits_for_peer_and_preserves_client_order():
    async def scenario():
        ready, release = asyncio.Event(), asyncio.Event()

        async def host():
            await release.wait()
            return Result.Defeat

        async def guest():
            ready.set()
            return Result.Victory

        pair = asyncio.create_task(_run_clients([], [host(), guest()]))
        await ready.wait()
        await asyncio.sleep(0)
        assert not pair.done()
        release.set()
        assert await pair == [Result.Defeat, Result.Victory]

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


def test_multiplayer_rejects_fallback_or_mismatched_installations():
    attrs = dict(base_build=VERSUS_BUILD, data_build=VERSUS_BUILD, data_version=VERSUS_DATA)
    supported = SimpleNamespace(**attrs)
    _verify_pair([supported, supported])
    for change in (dict(base_build=97563), dict(data_build=98745), dict(data_version="other")):
        fallback = SimpleNamespace(**{**attrs, **change})
        with pytest.raises(RuntimeError, match="multiplayer"):
            _verify_pair([supported, fallback])
        with pytest.raises(RuntimeError, match="multiplayer"):
            _verify_pair([fallback, fallback])


def test_step_waits_for_both_action_submissions_and_releases_on_shutdown():
    async def scenario():
        pair = _VersusSync()
        for _ in range(3):
            first = asyncio.create_task(pair.ready_to_step())
            await asyncio.sleep(0)
            assert not first.done()
            assert await pair.ready_to_step()
            assert await first
        waiting = asyncio.create_task(pair.ready_to_step())
        await asyncio.sleep(0)
        pair.stop_stepping()
        assert not await waiting
        assert not await pair.ready_to_step()

    asyncio.run(scenario())


def test_same_clock_does_not_imply_matching_ownership():
    pair = _VersusSync()
    assert pair.observe(2, 0, 0, None, {15, 19})
    assert pair.observe(1, 0, 0, None, {16, 20})
    assert pair.observe(1, 1, 10, None, {16, 60555266})
    assert not pair.observe(2, 1, 10, None, {19, 60555266})
    assert pair.owner_conflict == {"iteration": 1, "game_loop": 10, "tag": 60555266}
    assert pair.mismatch is None


@pytest.mark.parametrize("step_size, limit, target", [
    (10, None, 40),
    (20, 47 / 22.4, 47),  # Multiplying this exact frame time by 22.4 gives 47.00000000000001.
])
def test_finish_partial_sc2_step_before_requesting_the_next_observation(step_size, limit, target):
    def response(frame):
        return SimpleNamespace(step=SimpleNamespace(
            simulation_loop=frame, HasField=lambda field: field == "simulation_loop"))

    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()

        async def short_step(count):
            if count == target - 30:
                return response(31)
            started.set()
            await release.wait()
            return response(target)

        peer = SimpleNamespace(step=AsyncMock(return_value=response(target)), observation=AsyncMock(),
                               in_game=True, game_step=step_size, leave=AsyncMock(), quit=AsyncMock())
        side = SimpleNamespace(step=AsyncMock(side_effect=short_step), observation=AsyncMock(),
                               in_game=True, game_step=step_size, leave=AsyncMock(), quit=AsyncMock())
        send = side.step
        sync = _VersusSync()
        sync.bind(peer, 1)
        sync.bind(side, 2)
        sync.observe(1, 3, 30, _Bridge(max_game_time=limit))
        sync.observe(2, 3, 30, _Bridge(max_game_time=limit))
        fast = asyncio.create_task(peer.step())
        slow = asyncio.create_task(side.step())
        await started.wait()
        assert not fast.done()
        release.set()
        results = await asyncio.gather(fast, slow)
        assert [r.step.simulation_loop for r in results] == [target, target]
        assert [c.args for c in send.await_args_list] == [(target - 30,), (target - 31,)]
        assert sync.partial_steps == 1
        send.side_effect = [response(30)]
        with pytest.raises(RuntimeError, match="advanced"):
            await side.step()
        side.in_game = False
        send.side_effect = [response(32)]
        last = asyncio.create_task(side.step())
        await asyncio.sleep(0)
        sync.stop_stepping()
        assert (await last).step.simulation_loop == 32
        assert sync.partial_steps == 1

    asyncio.run(asyncio.wait_for(scenario(), timeout=3))


@pytest.mark.parametrize("retry_frame", [40, 30])
def test_stale_live_frame_never_reaches_either_bot(retry_frame):
    async def scenario():
        sync = _VersusSync()
        clients = []
        for pid in (1, 2):
            client = Client(object())
            client.game_step = 10
            client._status = Status.in_game
            step, stale, retry = (sc_pb.Response() for _ in range(3))
            step.step.simulation_loop = 40
            stale.observation.observation.game_loop = 30
            retry.observation.observation.game_loop = retry_frame
            client._execute = AsyncMock(side_effect=[step, stale, retry])
            sync.bind(client, pid)
            sync.observe(pid, 3, 30, _Bridge())
            clients.append(client)
        await asyncio.gather(*(c.step() for c in clients))
        for client in clients:
            if retry_frame == 40:
                assert (await client.observation()).observation.observation.game_loop == 40
            else:
                with pytest.raises(RuntimeError, match="live SC2 frame"):
                    await client.observation()
            assert [list(call.kwargs) for call in client._execute.await_args_list] == [
                ["step"], ["observation"], ["observation"]]

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


def _terminal_client(loop, *, step_loop):
    # Exercise BurnySC2's actual result-table parsing without a process or socket.
    client = Client(object())
    client.game_step = 10
    client._status = Status.ended
    step, observation = sc_pb.Response(), sc_pb.Response()
    if step_loop is not None:
        step.step.simulation_loop = step_loop
    if loop is not None:
        observation.observation.observation.game_loop = loop
    for pid, result in enumerate((Result.Victory, Result.Defeat), 1):
        observation.observation.player_result.add(player_id=pid, result=result.value)
    client._execute = AsyncMock(side_effect=[step, observation])
    return client


@pytest.mark.parametrize("early", [1, 2])
@pytest.mark.parametrize("confirmed", [True, False])
def test_deadline_waits_for_both_observations_before_resigning(early, confirmed):
    async def scenario():
        sync = _VersusSync()
        clients = [_terminal_client(135, step_loop=135) for _ in (1, 2)]
        bridges = [_Bridge(max_game_time=6) for _ in clients]
        for pid, (client, bridge) in enumerate(zip(clients, bridges), 1):
            bridge.sc2_player_id = pid
            bridge.companions = [bridges[2-pid]]
            sync.bind(client, pid)
            sync.observe(pid, 13, 130, bridge)
        # Client 1 still reports a live deadline frame. No leave has been sent.
        step, terminal = list(clients[0]._execute.side_effect)
        live = sc_pb.Response()
        live.observation.observation.game_loop = 135
        clients[0]._status = Status.in_game
        clients[0]._execute.side_effect = [step, live, terminal if confirmed else live]
        await asyncio.gather(*(c.step() for c in clients))
        first = asyncio.create_task(clients[early-1].observation())
        await asyncio.sleep(0)
        assert not first.done()
        results = await asyncio.gather(first, clients[2-early].observation(), return_exceptions=True)
        assert [list(c.kwargs) for c in clients[0]._execute.await_args_list] == [
            ["step"], ["observation"], ["observation"]]
        assert not any(b.should_leave() for b in bridges)
        if not confirmed:
            assert isinstance(results[early-1], RuntimeError)
            assert "deadline" in str(results[early-1])
            return
        for pid, (client, bridge) in enumerate(zip(clients, bridges), 1):
            bridge.note_raw_result(client._game_result[pid], client._game_result)
        assert [b.snapshot.result for b in bridges] == ["Result.Victory", "Result.Defeat"]
        assert all(b.snapshot.end_reason == "game_ended" for b in bridges)

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


@pytest.mark.parametrize("first, second, end", [
    (135, 135, 135), (133, 134, 134), (134, None, 134), (134, 0xFFFFFFFF, 134),
    (136, 136, 136), (135, 136, 136), (135, 137, 137), (137, 135, 135),
])
def test_terminal_observation_updates_both_clocks_before_result_publication(first, second, end):
    async def scenario():
        sync = _VersusSync()
        left, right = _Bridge(max_game_time=6), _Bridge(max_game_time=6)
        left.companions, right.companions = [right], [left]
        clocks = min(135, first), min(135, end)
        clients = [_terminal_client(first, step_loop=clocks[0]), _terminal_client(second, step_loop=clocks[1])]
        for pid, (client, bridge) in enumerate(zip(clients, (left, right)), 1):
            bridge.sc2_player_id = pid
            sync.bind(client, pid)
            bot.lock_client_step(client, 10)
            sync.observe(pid, 13, 130, bridge)
        await asyncio.gather(*(c.step() for c in clients))
        await asyncio.gather(*(c.observation() for c in clients))
        for pid, (client, bridge) in enumerate(zip(clients, (left, right)), 1):
            # 6 seconds is 134.4 loops. Only request the remaining five.
            assert client._execute.await_args_list[0].kwargs["step"].count == 5
            if pid == 2 and clocks[0] != clocks[1]:
                assert left.snapshot.end_reason == right.snapshot.end_reason == "desync"
            bridge.note_raw_result(client._game_result[pid], client._game_result)
            sync.stop_stepping()
            if pid == 1 and clocks[0] == clocks[1]:
                assert not left.should_leave() and not left.snapshot.terminated
        assert sync.frames == {1: (14, clocks[0]), 2: (14, clocks[1])}
        assert sync.terminal_clocks[1]["terminal_observation_loop"] == first
        assert sync.terminal_clocks[1]["terminal_ended"] is True
        assert sync.terminal_clocks[1]["terminal_last_action_loop"] is None
        assert sync.terminal_clocks[1]["terminal_results"] == [
            {"player_id": 1, "result": "Result.Victory"}, {"player_id": 2, "result": "Result.Defeat"}]
        assert [b.snapshot.game_time_seconds for b in (left, right)] == [f / 22.4 for f in clocks]
        if clocks[0] != clocks[1]:
            assert sync.mismatch == {"iteration": 14, "game_loops": {"1": first, "2": end}}
            assert left.snapshot.end_reason == right.snapshot.end_reason == "desync"
        else:
            assert sync.mismatch is None
            assert left.snapshot.end_reason == right.snapshot.end_reason == "game_ended"
            assert [b.snapshot.result for b in (left, right)] == ["Result.Victory", "Result.Defeat"]

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


@pytest.mark.parametrize("loop", [None, 129, 136])
def test_missing_or_impossible_terminal_loop_cannot_reuse_last_live_frame(loop):
    async def scenario():
        sync = _VersusSync()
        clients = [_terminal_client(loop, step_loop=None) for _ in range(2)]
        for pid, client in enumerate(clients, 1):
            sync.bind(client, pid)
            sync.observe(pid, 13, 130, _Bridge(max_game_time=6))
        await asyncio.gather(*(c.step() for c in clients))
        with pytest.raises(RuntimeError, match="terminal SC2 frame"):
            await asyncio.gather(*(c.observation() for c in clients))

    asyncio.run(asyncio.wait_for(scenario(), timeout=2))


def test_clock_pairs_steps_even_when_clients_get_different_callback_schedules():
    sync = _VersusSync()
    for i in range(3):
        assert sync.observe(1, i, i * 10, None)
    for i in range(3):
        assert sync.observe(2, i, i * 10, None)
    assert sync.mismatch is None
    assert sync.observe(2, 3, 30, None)
    assert sync.observe(2, 4, 31, None)
    assert sync.observe(2, 5, 41, None)
    assert sync.observe(1, 3, 30, None)
    assert not sync.observe(1, 4, 40, None)
    assert not sync.observe(1, 5, 50, None)
    assert sync.mismatch == {"iteration": 4, "game_loops": {"1": 40, "2": 31}}


def test_peer_waits_for_host_export_and_both_quit_responses():
    async def scenario():
        pair = _VersusSync()
        host = SimpleNamespace(leave=AsyncMock(), quit=AsyncMock())
        peer = SimpleNamespace(leave=AsyncMock(), quit=AsyncMock())
        first, second = host.leave, peer.leave
        pair.bind(host)
        pair.bind(peer)
        early = asyncio.create_task(peer.leave())
        await asyncio.sleep(0)
        second.assert_not_awaited()  # host is still exporting the only replay
        await host.leave()
        await early
        await asyncio.gather(host.leave(), peer.leave())  # automatic post-on_end call
        first.assert_awaited_once()
        second.assert_awaited_once()
        early = asyncio.create_task(host.quit())
        await asyncio.sleep(0)
        assert not early.done()  # returning here would kill the other socket
        await peer.quit()
        await early

    asyncio.run(scenario())


def test_exit_wait_is_bounded_if_peer_disappears(monkeypatch):
    async def expired(awaitable, timeout):
        awaitable.close()
        assert 0 < timeout < 15
        raise asyncio.TimeoutError

    async def scenario():
        monkeypatch.setattr(asyncio, "wait_for", expired)
        leave, quit_client = AsyncMock(), AsyncMock()
        side = SimpleNamespace(leave=leave, quit=quit_client)
        _VersusSync().bind(side)
        await side.leave()
        await side.quit()
        leave.assert_awaited_once()
        quit_client.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("cutoff", [False, True])
def test_terminal_frame_skips_plan_and_pending_commands(monkeypatch, cutoff):
    snapshot = BackendSnapshot()
    monkeypatch.setattr(bot, "read_snapshot", lambda *a, **kw: (snapshot, {}, {}, {}))
    monkeypatch.setattr(bot, "production_feedback", lambda *a: ({}, {}))
    step = AsyncMock(return_value=42)
    monkeypatch.setattr(bot.KnowledgeBot, "_after_step", step)
    side = object.__new__(bot.BenchBot)
    side.bridge = MagicMock()
    side.bridge.on_frame.return_value = False
    side.bridge.should_leave.return_value = cutoff
    side._versus_sync = _VersusSync()
    side._versus_sync.ready_to_step = AsyncMock(return_value=True)
    side._versus_plan = SimpleNamespace(orders=["production", "combat"])
    side._macro_tasks = []
    side.adapter = MagicMock()
    side.bench_passage = MagicMock()
    side._client = SimpleNamespace(leave=AsyncMock())
    side._save_replay_once = AsyncMock()
    side.state = SimpleNamespace(game_loop=42)
    side.actions, side.unit_tags_received_action = ["pending"], {1}
    for name in ("_sync_macro_tasks", "_record_engine_observation", "_collect_macro_errors",
                 "_collect_act_completed", "_collect_scout_progress", "_collect_combat_progress"):
        setattr(side, name, MagicMock())

    asyncio.run(side.pre_step_execute())
    assert asyncio.run(side._after_step()) == 42
    if cutoff:
        side._versus_sync.ready_to_step.assert_not_awaited()
        assert not side._versus_plan.orders
        assert not side.actions and not side.unit_tags_received_action
        side.bench_passage.update.assert_not_called()
        step.assert_not_awaited()
        side._save_replay_once.assert_awaited_once()
        side.client.leave.assert_awaited_once()
    else:
        side._versus_sync.ready_to_step.assert_awaited_once()
        assert side._versus_plan.orders and side.actions
        step.assert_awaited_once()
        side.client.leave.assert_not_awaited()
