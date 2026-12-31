"""Versus scheduling without SC2: each side waits on its own advance."""

import json
from pathlib import Path

from tests.helpers.drive import play
from types import SimpleNamespace

import pytest

from sc2bench_env import AgentTurn, EpisodeConfig
from sc2bench_env.interface.tools import ToolCall
from sc2bench_env.runtime.tool_turn import ToolTurnError
from sc2bench_env.versus import VersusMatch, run_versus
from sc2bench_env.versus.match import valid_versus_outcome
from sc2.data import Result

from sc2bench_env.backends.sharpy.bot import pin_lockstep_step, reconcile_versus_result
from sc2bench_env.backends.sharpy.versus import _disconnect_after_recorded_result


def _advance(seconds: float) -> list[dict]:
    return [{"name": "advance", "arguments": {"seconds": seconds}}]


def test_reset_clears_old_results_even_when_start_fails(tmp_path, monkeypatch):
    def act(request):
        request.call_tool(ToolCall("advance", {"seconds": 5}))
        return AgentTurn()

    match = VersusMatch(backend="fake", record_dir=tmp_path)
    config = EpisodeConfig(game_time_limit_seconds=4)
    match.close()
    first = run_versus(match, act, act, config, verbose=False)
    assert valid_versus_outcome(first) and all(side._closed for side in match._sides)
    start = match._game.start

    def fail_start(config):
        start(config)
        raise RuntimeError("startup failed")

    with monkeypatch.context() as patch:
        patch.setattr(match._game, "start", fail_start)
        with pytest.raises(RuntimeError, match="startup failed"):
            match.reset(config)
    failed = match.outcome()
    assert match._game.finished() and failed["players"] == []
    assert failed["record_dir"] != first["record_dir"]
    second = run_versus(match, act, act, config, verbose=False)
    assert valid_versus_outcome(second)
    assert {p["episode_id"] for p in first["players"]}.isdisjoint(p["episode_id"] for p in second["players"])


def test_failure_opening_second_seat_closes_both_records(tmp_path, monkeypatch):
    from sc2bench_env.env import Environment

    open_player = Environment.open_player

    def fail_after_open(self, config, snapshot, *, folder_name):
        result = open_player(self, config, snapshot, folder_name=folder_name)
        if folder_name == "player_1":
            raise OSError("opening second seat failed")
        return result

    monkeypatch.setattr(Environment, "open_player", fail_after_open)
    match = VersusMatch(backend="fake", record_dir=tmp_path)
    with pytest.raises(OSError, match="second seat"):
        match.reset(EpisodeConfig())
    assert match._game.finished() and len(match._sides) == 2
    assert all(side._closed and side.recorder.summary["status"] == "failed" for side in match._sides)


def test_one_side_does_not_advance_the_clock_alone(tmp_path):
    match = VersusMatch(backend="fake", record_dir=tmp_path)
    match.reset(EpisodeConfig(game_time_limit_seconds=30))
    assert match.waiting() == [0, 1]
    assert match.wait_next() == 0
    play(match, 0, _advance(10))
    assert match._sides[0].backend.snapshot().game_time_seconds == 0
    assert match.waiting() == [1]
    match.close()


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_batch_belongs_to_one_seat_and_one_decision(tmp_path, race, worker):
    match = VersusMatch(backend="fake", record_dir=tmp_path, record_trajectory=False)
    match.reset(EpisodeConfig(race=race, enemy_race=race, game_time_limit_seconds=30))
    try:
        decisions = []
        for pid in (0, 1):
            request = match.request(pid)
            request.call_tool(ToolCall("train", {"target": worker, "count": 1}))
            request.call_tool(ToolCall("advance", {"seconds": 8}))
            decisions.append(match.finish_turn(pid))
        with pytest.raises(RuntimeError, match="current decision"):
            match.submit(1, decisions[0])
        with pytest.raises(RuntimeError, match="awaiting submission"):
            match.request(0)
        match.submit(0, decisions[0])
        with pytest.raises(RuntimeError, match="not waiting"):
            match.request(0)
        match.submit(1, decisions[1])
        assert match.request(0).observation.game.game_time_seconds == 8
        with pytest.raises(RuntimeError, match="current decision"):
            match.submit(0, decisions[0])
        play(match, 0, _advance(4))
        assert match.waiting() == [1]
    finally:
        match.close()


def test_each_side_wakes_on_its_own_advance(tmp_path):
    seen = [[], []]

    def agent(index, seconds):
        def decide(request):
            seen[index].append(request.observation.game.game_time_seconds)
            request.call_tool(ToolCall("advance", {"seconds": seconds}))
            return AgentTurn()
        return decide

    match = VersusMatch(backend="fake", record_dir=tmp_path)
    outcome = run_versus(
        match, agent(0, 5), agent(1, 8),
        EpisodeConfig(game_time_limit_seconds=100),
        max_decisions=3, verbose=False,
    )
    assert seen[0] == [0, 5, 10]
    assert seen[1] == [0, 8]
    assert {row["end_reason"] for row in outcome["players"]} == {"decision_limit"}
    assert all(side.recorder.summary["status"] == "interrupted" for side in match._sides)
    record_dirs = [row["record_dir"] for row in outcome["players"]]
    assert record_dirs[0].endswith("player_0")
    assert record_dirs[1].endswith("player_1")


def test_same_wake_time_serves_both_before_time_moves_again(tmp_path):
    match = VersusMatch(backend="fake", record_dir=tmp_path, record_trajectory=False)
    match.reset(EpisodeConfig(game_time_limit_seconds=30))
    assert match.wait_next() == 0
    play(match, 0, _advance(4))
    assert match.wait_next() == 1
    play(match, 1, _advance(4))
    assert match.waiting() == [0, 1]
    first = match.wait_next()
    assert match.request(first).observation.game.game_time_seconds == 4
    second = match.wait_next()
    assert second != first
    assert match.request(second).observation.game.game_time_seconds == 4
    match.close()


def test_abandoned_turn_keeps_calls_on_the_correct_seat_without_submitting(tmp_path):
    success = dict(call_id="lookup", status="ok", input_tokens=41, output_tokens=7)
    failed = dict(call_id="failed", status="failure", http_status=403)

    def deny(request):
        request.call_tool(ToolCall("train", {"target": "scv", "count": 1}))
        return AgentTurn({"agent_calls": [success, failed]},
                         call_failures=({"api_http_status": 403, "api_retryable": False,
                                         "agent_calls": [failed]},), stop_after_call_failures=True)

    match = VersusMatch(backend="fake", record_dir=tmp_path)
    info = run_versus(match, deny, deny, EpisodeConfig(), verbose=False)
    assert info["blocked_player"] == 0 and not valid_versus_outcome(info)
    left, right = [json.loads((Path(p["record_dir"]) / "metrics.json").read_bytes())
                   for p in info["players"]]
    assert not right["model_calls"]
    assert left["summary"]["status"] == right["summary"]["status"] == "interrupted"
    assert left["summary"]["decision_count"] == 0
    assert sorted((c["call_id"], c["input_tokens"]) for c in left["model_calls"]) == [
        ("failed", None), ("lookup", 41)]


def test_rejected_decision_keeps_that_side_paused(tmp_path):
    match = VersusMatch(backend="fake", record_dir=tmp_path, record_trajectory=False)
    match.reset(EpisodeConfig(game_time_limit_seconds=30))
    assert match.wait_next() == 0
    with pytest.raises(ToolTurnError) as error:
        play(match, 0, [{"name": "build", "arguments": {"target": "supply_depot"}}])
    assert error.value.code == "missing_advance"
    assert 0 in match.waiting()
    match.close()


def test_unsupported_own_race_and_blocking_decisions(tmp_path):
    match = VersusMatch(backend="fake", record_dir=tmp_path, record_trajectory=False)
    try:
        try:
            match.reset(EpisodeConfig(enemy_race="random"))
            raised = False
        except ValueError:
            raised = True
        assert raised
        try:
            match.reset(EpisodeConfig(blocking_decisions=False))
            raised = False
        except ValueError:
            raised = True
        assert raised
    finally:
        match.close()


def _player(end_reason, terminated=True):
    return SimpleNamespace(_bridge=SimpleNamespace(
        snapshot=SimpleNamespace(terminated=terminated, end_reason=end_reason),
    ))


def test_locked_step_ignores_a_later_one_frame_request():
    import asyncio

    from sc2bench_env.backends.sharpy.bot import lock_client_step

    seen = []

    class Client:
        def __init__(self):
            self.game_step = 8

        async def step(self, step_size=None):
            seen.append(step_size)

    client = Client()
    lock_client_step(client, 10)
    client.game_step = 1
    asyncio.run(client.step(1))
    assert seen == [10]


def test_repeated_game_loop_cannot_shrink_one_clients_step():
    client = SimpleNamespace(game_step=10)
    bot = SimpleNamespace(
        config={"general": {"game_step_size": "10"}},
        realtime=False,
        last_game_loop=0,
        state=SimpleNamespace(game_loop=0),
        client=client,
    )
    if not bot.realtime and bot.last_game_loop == bot.state.game_loop:
        bot.realtime = True
        bot.client.game_step = 1
    pin_lockstep_step(bot)
    assert bot.realtime is False
    assert bot.client.game_step == 10


def test_both_victories_with_living_bases_are_one_desync():
    import threading

    from sc2bench_env.backends.sharpy.backend import _Bridge

    left, right = _Bridge(), _Bridge()
    left.companions = [right]
    right.companions = [left]
    left.outcome_lock = right.outcome_lock = threading.Lock()
    left.snapshot.buildings = {"hatchery": 2}
    right.snapshot.buildings = {"command_center": 1}
    right.snapshot.info = {"under_construction": {"command_center": 1}}
    left.note_raw_result(Result.Victory, {1: Result.Victory})
    assert left.snapshot.terminated is False
    assert right.snapshot.terminated is False
    right.note_raw_result(Result.Victory, {2: Result.Victory})
    assert left.snapshot.result == "Result.Tie"
    assert right.snapshot.result == "Result.Tie"
    assert left.snapshot.end_reason == "desync"
    assert right.snapshot.end_reason == "desync"


@pytest.mark.parametrize("townhall,other", [
    ("command_center", "barracks"), ("nexus", "pylon"), ("hatchery", "spawning_pool"),
])
def test_double_victory_cannot_be_decided_by_remaining_townhalls(townhall, other):
    _, left, right = _connected_game()
    left.snapshot.buildings = {townhall: 1}
    right.snapshot.buildings = {other: 1}
    left.note_raw_result(Result.Victory, {1: Result.Victory})
    right.note_raw_result(Result.Victory, {2: Result.Victory})
    assert left.snapshot.end_reason == right.snapshot.end_reason == "desync"
    assert not valid_versus_outcome({"players": [vars(b.snapshot) for b in (left, right)]})


def test_protocol_defeat_is_kept_when_the_snapshot_still_shows_a_base():
    import threading

    from sc2bench_env.backends.sharpy.backend import _Bridge

    left, right = _Bridge(), _Bridge()
    left.companions = [right]
    right.companions = [left]
    left.outcome_lock = right.outcome_lock = threading.Lock()
    left.snapshot.buildings = {"hatchery": 1}
    right.snapshot.buildings = {"command_center": 1}
    left.note_raw_result(Result.Victory, {1: Result.Victory, 2: Result.Defeat})
    right.note_raw_result(Result.Defeat, {1: Result.Victory, 2: Result.Defeat})
    assert left.snapshot.result == "Result.Victory"
    assert right.snapshot.result == "Result.Defeat"


def test_both_victories_are_recorded_as_a_desync():
    assert reconcile_versus_result(
        Result.Victory, {1: Result.Victory, 2: Result.Victory},
    ) == ("Result.Tie", "desync")
    assert reconcile_versus_result(
        Result.Victory, {1: Result.Victory, 2: Result.Defeat},
    ) == ("Result.Victory", None)


def test_recorded_versus_result_ignores_the_second_client_disconnect():
    finished = (_player("game_ended"), _player("game_ended"))
    assert _disconnect_after_recorded_result(
        ConnectionResetError("Cannot write to closing transport"), finished,
    )
    assert not _disconnect_after_recorded_result(
        ConnectionResetError("Cannot write to closing transport"),
        (_player("game_ended"), _player(None, terminated=False)),
    )
    assert not _disconnect_after_recorded_result(RuntimeError("create failed"), finished)


def test_versus_configuration_preserves_formation_and_clock():
    from sc2bench_env.backends.sharpy.versus import _side_config
    from sc2bench_env.versus.match import _player_config

    original = EpisodeConfig(race="protoss", enemy_race="zerg", seed=41,
                             terran_formation="roles", game_time_limit_seconds=900)
    for factory in (_player_config, _side_config):
        other = factory(original, race="zerg", enemy_race="protoss")
        assert other.to_dict() == {**original.to_dict(), "race": "zerg", "enemy_race": "protoss"}


def test_versus_wait_raises_even_if_failed_backend_is_finished(tmp_path):
    match = VersusMatch(record_dir=tmp_path)
    failure = ConnectionError("lost game")
    match._game._error = failure
    with pytest.raises(RuntimeError, match="lost game") as caught:
        match.wait_next()
    assert caught.value.__cause__ is failure


def test_cancellation_while_neither_seat_is_ready(tmp_path, monkeypatch):
    import threading

    event = threading.Event()
    match = VersusMatch(backend="fake", record_dir=tmp_path)

    def wait(timeout):
        assert not event.is_set(), "cancelled game polled again"
        event.set()

    monkeypatch.setattr(match._game, "waiting", lambda: [])
    monkeypatch.setattr(match._game, "wait_for_change", wait)
    info = run_versus(match, None, None, EpisodeConfig(), verbose=False, cancel_event=event)
    assert [p["end_reason"] for p in info["players"]] == ["caller_interrupted"] * 2
    assert not valid_versus_outcome(info)


@pytest.mark.parametrize("cancel_early", [False, True])
def test_cancellation_discards_turn_without_releasing_it(tmp_path, cancel_early):
    import threading

    event = threading.Event()
    if cancel_early:
        event.set()
    calls = []

    def agent(request):
        calls.append(request)
        request.call_tool(ToolCall("advance", {"seconds": 5}))
        event.set()
        failed = dict(call_id="retry", status="failure", http_status=503)
        success = dict(call_id="returned", status="ok", input_tokens=101, output_tokens=42)
        return AgentTurn({"agent_calls": [failed, success]}, call_failures=({"agent_calls": [failed]},))

    match = VersusMatch(backend="fake", record_dir=tmp_path)
    info = run_versus(match, agent, agent, EpisodeConfig(), verbose=False, cancel_event=event)
    assert len(calls) == (0 if cancel_early else 1)
    assert {p["end_reason"] for p in info["players"]} == {"caller_interrupted"}
    assert not valid_versus_outcome(info)
    left, right = [json.loads((Path(p["record_dir"]) / "metrics.json").read_bytes())
                   for p in info["players"]]
    assert not right["model_calls"]
    expected = [] if cancel_early else [("retry", None), ("returned", 101)]
    assert [(c["call_id"], c["input_tokens"]) for c in left["model_calls"]] == expected
    for metrics in (left, right):
        assert metrics["summary"]["status"] == "interrupted"
        assert metrics["summary"]["decision_count"] == 0


def test_desync_is_not_a_draw_in_individual_records(tmp_path):
    from sc2bench_env.benchmark import Evaluator

    match = VersusMatch(backend="fake", record_dir=tmp_path)
    match.reset(EpisodeConfig())
    match._game._end("Result.Tie", "desync", 5)
    match.close()
    for player in match.outcome()["players"]:
        row = Evaluator.evaluate_episode(player["record_dir"])
        assert row["status"] == "failed" and row["end_reason"] == "desync"
        assert row["outcome"] == "unfinished" and row["result"] is None


def _connected_game():
    import threading
    from sc2bench_env.backends.sharpy.versus import SharpyVersusGame

    game = SharpyVersusGame()
    left, right = (player._bridge for player in game.players)
    left.companions, right.companions = [right], [left]
    left.outcome_lock = right.outcome_lock = threading.Lock()
    return game, left, right


@pytest.mark.parametrize("race", ["terran", "protoss", "zerg"])
def test_paired_seats_route_waiting_orders_records_and_result_together(monkeypatch, race):
    from sc2bench_env.backends.sharpy.versus import SharpyVersusGame

    game = SharpyVersusGame(order_by_spawn=True)
    home, away = (25.5, 80.5), (25.5, 10.5)

    def opening():
        game._opening_bots = (
            SimpleNamespace(player_id=1, start_location=home, enemy_start_locations=[away]),
            SimpleNamespace(player_id=2, start_location=away, enemy_start_locations=[home]),
        )
        for player, minerals in zip(game.players, (50, 75)):
            player._bridge.snapshot.minerals = minerals
            player._bridge.ready.set()

    monkeypatch.setattr(game, "_run", opening)
    snapshots = game.start(EpisodeConfig(race=race, enemy_race=race))
    first, second = game.players
    assert game.seats == (second, first)
    assert game.seat_info[0] == dict(sc2_player_id=2, start_location=away)
    assert [s.minerals for s in snapshots] == [75, 50]
    seen = []
    game.backends[0].set_evaluation_sink(seen.append)
    second._bridge.last_evaluation_sample = {"player_id": 2}
    game.backends[0].record_current_evaluation()
    assert seen == [{"player_id": 2}] and first._bridge.evaluation_sink is None
    from sc2.data import ActionResult
    from sc2.ids.ability_id import AbilityId
    worker, ability = {
        "terran": ("scv", AbilityId.TERRANBUILD_COMMANDCENTER),
        "protoss": ("probe", AbilityId.PROTOSSBUILD_NEXUS),
        "zerg": ("drone", AbilityId.ZERGBUILD_HATCHERY),
    }[race]
    second._bridge.native_command_errors[(worker, ability.value, ActionResult.CouldntReachTarget.value)] = 2
    assert game.backends[1].collect_execution_events() == []
    warning, = game.backends[0].collect_execution_events()
    assert warning["count"] == 2 and warning["unit_type"] == worker
    assert game.backends[0].collect_execution_events() == []
    monkeypatch.setattr(second, "release", lambda _: second._bridge.advance_allowed.set())
    assert game.waiting() == [0, 1]
    game.backends[0].release(None)
    assert game.waiting() == [1]
    game._publish_runner_results([Result.Victory, Result.Defeat])
    assert [side.snapshot().result for side in game.backends] == ["Result.Defeat", "Result.Victory"]
    game.close()


def test_paired_mode_rejects_ambiguous_spawns_before_play(tmp_path):
    from sc2bench_env.backends.sharpy.versus import SharpyVersusGame

    game = SharpyVersusGame(order_by_spawn=True)
    with pytest.raises(ValueError, match="mirror"):
        game.start(EpisodeConfig(race="zerg", enemy_race="terran"))
    first = SimpleNamespace(player_id=1, start_location=(1, 2), enemy_start_locations=[(3, 4)])
    other = SimpleNamespace(player_id=2, start_location=(1, 2), enemy_start_locations=[(3, 4)])
    with pytest.raises(ValueError, match="distinct"):
        game._bind_spawn_seats([first, other])
    other.enemy_start_locations.append((5, 6))
    with pytest.raises(ValueError, match="two starting"):
        game._bind_spawn_seats([first, other])
    match = VersusMatch(backend="fake", record_dir=tmp_path)
    with pytest.raises(ValueError, match="realtime"):
        match.reset(EpisodeConfig(realtime=True))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("side", [0, 1])
def test_shared_clock_cutoff_precedes_a_leave_induced_victory(side):
    from sc2bench_env.backends.base import BackendSnapshot

    _, left, right = _connected_game()
    expired, peer = (left, right) if side == 0 else (right, left)
    expired.max_game_time = peer.max_game_time = 1800
    expired.on_frame(snapshot=BackendSnapshot(game_time_seconds=1800),
                     in_production_units={}, in_progress_buildings={},
                     in_progress_research={}, macro_errors={})
    peer.note_raw_result(Result.Victory, {})
    expired.note_raw_result(Result.Defeat, {})
    for bridge in (expired, peer):
        assert bridge.snapshot.result == "Result.Tie"
        assert bridge.snapshot.end_reason == "time_limit"
    assert peer.raw_own_result == Result.Victory


@pytest.mark.parametrize("results", [
    (Result.Victory, Result.Victory), (Result.Defeat, Result.Defeat),
    (Result.Tie, Result.Victory), (Result.Defeat, Result.Tie),
])
def test_contradictory_results_are_invalid_even_with_a_missing_callback(results):
    game, left, right = _connected_game()
    left.note_raw_result(results[0], {})
    game._publish_runner_results(results)
    assert left.snapshot.end_reason == right.snapshot.end_reason == "desync"
    assert (left.raw_own_result, right.raw_own_result) == results


@pytest.mark.parametrize("results", [None, Result.Victory, [Result.Victory], [Result.Tie, None]])
def test_runner_needs_both_player_results(results):
    game, _, _ = _connected_game()
    with pytest.raises(RuntimeError, match="SC2 runner"):
        game._publish_runner_results(results)


def test_matching_frames_and_own_callbacks_cannot_hide_conflicting_client_tables():
    players = [
        dict(player=0, sc2_player_id=2, result="Result.Defeat", end_reason="game_ended"),
        dict(player=1, sc2_player_id=1, result="Result.Victory", end_reason="game_ended"),
    ]
    clients = [
        dict(sc2_player_id=1, raw_result="Result.Victory", game_loop=30,
             reported_results={"1": "Result.Victory", "2": "Result.Defeat"}),
        dict(sc2_player_id=2, raw_result="Result.Defeat", game_loop=30,
             reported_results={"2": "Result.Defeat"}),
    ]
    info = {"players": players, "engine": {"clients": clients, "clock_mismatch": None}}
    assert not valid_versus_outcome(info)  # leave() only populated the loser's own result
    clients[1]["reported_results"]["1"] = "Result.Defeat"
    assert not valid_versus_outcome(info)
    clients[1]["reported_results"]["1"] = "Result.Victory"
    assert valid_versus_outcome(info)
    assert not valid_versus_outcome({"players": players, "engine": {}})
    clients[0]["iteration"], clients[1]["iteration"] = 3, 4
    assert not valid_versus_outcome(info)
    clients[1]["iteration"] = 3
    clients[0].update(terminal_step_loop=None, terminal_observation_loop=None)
    assert not valid_versus_outcome(info)
    clients[0].update(terminal_step_loop=30, terminal_observation_loop=31)
    clients[1].update(terminal_step_loop=30, terminal_observation_loop=30)
    assert valid_versus_outcome(info)
    clients[0]["terminal_observation_loop"] = 32
    assert not valid_versus_outcome(info)
    clients[0]["terminal_observation_loop"] = 31
    clients[1]["terminal_step_loop"] = 29
    assert not valid_versus_outcome(info)
    clients[1]["terminal_step_loop"] = 30
    clients[1]["game_loop"] = 40
    assert not valid_versus_outcome(info)
    clients[1]["game_loop"] = 30
    players[0]["sc2_player_id"], players[1]["sc2_player_id"] = 1, 2
    assert not valid_versus_outcome(info)


def test_shared_cutoff_allows_leave_defeats_but_cannot_mask_a_double_win_or_clock_drift():
    players = [dict(player=i, result="Result.Tie", end_reason="time_limit") for i in (0, 1)]
    clients = [dict(sc2_player_id=i, raw_result="Result.Defeat", game_loop=40,
                    reported_results={str(i): "Result.Defeat"}) for i in (1, 2)]
    info = {"players": players, "engine": {"clients": clients}}
    assert valid_versus_outcome(info)
    info["engine"]["clock_mismatch"] = {"iteration": 4, "game_loops": {"1": 40, "2": 31}}
    assert not valid_versus_outcome(info)
    info["engine"]["clock_mismatch"] = None
    clients[0]["game_loop"] = 31
    assert not valid_versus_outcome(info)
    clients[0]["game_loop"] = 40
    clients[0]["raw_result"] = None
    assert not valid_versus_outcome(info)
    for client in clients:
        client["raw_result"] = "Result.Victory"
    assert not valid_versus_outcome(info)


@pytest.mark.parametrize("cutoff", [False, True])
def test_conflicting_player_tables_rejected_before_saving_either_seat(cutoff):
    _, first, second = _connected_game()
    first.sc2_player_id, second.sc2_player_id = 2, 1
    if cutoff:
        first.request_leave(end_reason="time_limit")
    first.note_raw_result(Result.Victory, {1: Result.Defeat, 2: Result.Victory})
    second.note_raw_result(Result.Defeat, {1: Result.Defeat, 2: Result.Defeat})
    assert first.snapshot.end_reason == second.snapshot.end_reason == "desync"


def test_extra_terminal_loops_require_confirmed_engine_results():
    table = {"1": "Result.Defeat", "2": "Result.Victory"}
    players = [dict(player=i-1, sc2_player_id=i, result=table[str(i)], end_reason="game_ended")
               for i in (1, 2)]
    clients = [dict(sc2_player_id=i, iteration=1611, game_loop=16110, raw_result=table[str(i)],
                    reported_results=dict(table), terminal_step_loop=16110, terminal_ended=True,
                    terminal_observation_loop=t, terminal_last_action_loop=None,
                    terminal_results=[dict(player_id=int(pid), result=v) for pid, v in table.items()])
               for i, t in ((1, 16110), (2, 16112))]
    info = {"players": players, "engine": {"clients": clients}}
    assert valid_versus_outcome(info)
    for client in clients:
        for key, value in (("terminal_last_action_loop", 16111), ("terminal_ended", False),
                           ("terminal_step_loop", None), ("terminal_step_loop", 16111),
                           ("terminal_results", []), ("terminal_observation_loop", 16109)):
            old = client[key]
            client[key] = value
            assert not valid_versus_outcome(info), (key, value)
            client[key] = old


def test_callbacks_cannot_override_the_terminal_sc2_response():
    table = {"1": "Result.Victory", "2": "Result.Defeat"}
    players = [dict(player=i-1, sc2_player_id=i, result=table[str(i)], end_reason="game_ended")
               for i in (1, 2)]
    clients = [dict(sc2_player_id=i, game_loop=60, raw_result=table[str(i)],
                    reported_results=dict(table),
                    terminal_results=[dict(player_id=int(pid), result=v) for pid, v in table.items()])
               for i in (1, 2)]
    info = {"players": players, "engine": {"clients": clients}}
    entries = clients[1]["terminal_results"]
    entries.reverse()
    assert valid_versus_outcome(info)
    entries[0]["result"] = "Result.Victory"
    assert not valid_versus_outcome(info)
    entries[0]["result"] = "Result.Defeat"
    entries.append(dict(entries[0]))
    assert not valid_versus_outcome(info)
    del clients[1]["terminal_results"]
    assert not valid_versus_outcome(info)


def test_cutoff_rejects_impossible_tables_and_mixed_draws():
    players = [dict(player=i, result="Result.Tie", end_reason="time_limit") for i in (0, 1)]
    first = dict(sc2_player_id=1, game_loop=40, raw_result="Result.Victory",
                 reported_results={"1": "Result.Victory", "2": "Result.Defeat"})
    second = dict(sc2_player_id=2, game_loop=40, raw_result="Result.Defeat",
                  reported_results={"2": "Result.Defeat"})
    info = {"players": players, "engine": {"clients": [first, second]}}
    assert valid_versus_outcome(info)  # The other client left at the limit.
    second["reported_results"]["1"] = "Result.Victory"
    assert not valid_versus_outcome(info)  # Neither client left, both saw a decisive result.
    del second["reported_results"]["1"]
    first["reported_results"]["2"] = "Result.Victory"
    assert not valid_versus_outcome(info)
    first["reported_results"]["2"] = second["raw_result"] = "Result.Tie"
    second["reported_results"] = first["reported_results"]
    assert not valid_versus_outcome(info)


def test_provisional_cutoff_cannot_hide_late_desync_or_override_manual_stop():
    _, first, second = _connected_game()
    first.request_leave(end_reason="time_limit")
    second.request_leave(end_reason="caller_interrupted")
    for side in (first, second):
        side.request_leave(end_reason="desync")
    assert first.snapshot.end_reason == "desync"
    assert second.snapshot.end_reason == "caller_interrupted"


def test_versus_outcome_accepts_only_consistent_finished_pairs(tmp_path):
    def agent(request):
        request.call_tool(ToolCall("advance", {"seconds": 5}))
        return AgentTurn()

    match = VersusMatch(backend="fake", record_dir=tmp_path)
    info = run_versus(match, agent, agent, EpisodeConfig(game_time_limit_seconds=4), verbose=False)
    assert valid_versus_outcome(info)
    left, right = info["players"]
    assert not valid_versus_outcome({"players": [left]})
    assert not valid_versus_outcome({"players": [left, left]})
    left["end_reason"] = "game_ended"
    assert not valid_versus_outcome(info)
    right["end_reason"] = "game_ended"
    assert valid_versus_outcome(info)
    left["result"] = "Result.Victory"
    assert not valid_versus_outcome(info)
    right["result"] = "Result.Defeat"
    assert valid_versus_outcome(info)
    assert valid_versus_outcome({"players": [right, left]})
    for reason in ("agent_call_failed", "decision_limit", "backend_error", "desync", None):
        right["end_reason"] = reason
        assert not valid_versus_outcome(info)
