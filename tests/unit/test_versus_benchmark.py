"""Paired evaluation, including the actual spawn workers and local HTTP clients."""
from collections import Counter
from contextlib import contextmanager
import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import combinations
import json
from threading import Thread

import pytest

from agents.react_agent.versus_benchmark import _check_replay, _check_spawns, _config, _result, main, schedule


def test_paired_plan(capsys, tmp_path):
    keys = list("abcdefgh")
    assert main(["--dry-run", "--models", *keys, "--record-dir", str(tmp_path)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["expected_valid_games"] == len(plan["schedule"]) == 336
    assert plan["seating"] == "spawn_xy"
    assert plan["options"]["trigger_tokens"] == 49152
    assert plan["options"]["max_tool_rounds"] == 200
    assert not list(tmp_path.iterdir())
    counts = Counter((g["player_0"], g["player_1"]) for g in plan["schedule"])
    assert len(counts) == 56 and set(counts.values()) == {6}
    for a, b in zip(plan["schedule"][::2], plan["schedule"][1::2]):
        assert (a["player_0"], a["player_1"]) == (b["player_1"], b["player_0"])
        assert all(a[k] == b[k] for k in ("seed", "map_name", "race"))
    for bad in (["a", "a"], ["a"], ["a", "tie"]):
        with pytest.raises(ValueError):
            schedule(bad)


def test_eight_model_tvt_schedule():
    keys = list("abcdefgh")
    maps = ("KairosJunctionLE", "AcropolisLE")
    seeds = range(1, 6)
    games = schedule(keys, races=("terran",), maps=maps, seeds=seeds)
    assert len(games) == 560
    assert {g["race"] for g in games} == {"terran"}
    appearances = Counter(g[seat] for g in games for seat in ("player_0", "player_1"))
    assert appearances == {key: 140 for key in keys}
    pairs = Counter(tuple(sorted((g["player_0"], g["player_1"]))) for g in games)
    assert pairs == {pair: 20 for pair in combinations(keys, 2)}
    seats = Counter((g["player_0"], g["player_1"], g["map_name"], g["seed"]) for g in games)
    for a, b in combinations(keys, 2):
        for map_name in maps:
            for seed in seeds:
                assert seats[a, b, map_name, seed] == seats[b, a, map_name, seed] == 1


def test_spawn_order_must_agree_with_each_engine_record(tmp_path):
    seats = [dict(sc2_player_id=2, start_location=[20, 90], episode_id="left"),
             dict(sc2_player_id=1, start_location=[70, 10], episode_id="right")]
    for i, seat in enumerate(seats):
        folder = tmp_path / f"player_{i}"
        folder.mkdir()
        with gzip.open(folder / "evaluation.jsonl.gz", "wt", encoding="utf-8") as log:
            log.write(json.dumps(dict(player_id=seat["sc2_player_id"], episode_id=seat["episode_id"])) + "\n")
    _check_spawns(tmp_path, seats)
    with pytest.raises(ValueError, match="another episode"):
        _check_spawns(tmp_path, [dict(seats[0], episode_id="other"), seats[1]])
    with pytest.raises(ValueError, match="spawn order"):
        _check_spawns(tmp_path, seats[::-1])
    seats[0]["sc2_player_id"], seats[1]["sc2_player_id"] = 1, 2
    with pytest.raises(ValueError, match="another SC2 player"):
        _check_spawns(tmp_path, seats)


def test_first_decision_is_already_in_game(tmp_path):
    from agents.react_agent.versus_benchmark import _live_time

    assert _live_time(tmp_path) is None
    for i in range(2):
        path = tmp_path / "episode" / f"player_{i}" / "metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(episode_id=str(i), model_calls=[])), encoding="utf-8")
    assert _live_time(tmp_path) == 0
    path.write_text(json.dumps(dict(model_calls=[dict(game_time_seconds=18.3)])), encoding="utf-8")
    assert _live_time(tmp_path) == 18.3
    peer = path.parent.parent / "player_0" / "metrics.json"
    for bad in ([], {"model_calls": [None]}, {"model_calls": [{"game_time_seconds": "inf"}]}):
        peer.write_text(json.dumps(bad), encoding="utf-8")
        assert _live_time(tmp_path) == 18.3


def test_replay_must_agree_with_physical_players(tmp_path, monkeypatch):
    import mpyq
    from types import SimpleNamespace
    (tmp_path / "replay.SC2Replay").write_bytes(b"bad")
    seats = [{"sc2_player_id": 2}, {"sc2_player_id": 1}]
    players = [dict(result="Result.Defeat", end_reason="game_ended"),
               dict(result="Result.Victory", end_reason="game_ended")]
    with pytest.raises(ValueError, match="unreadable"):
        _check_replay(tmp_path, seats, players)
    metadata = {"Players": [{"PlayerID": 1, "Result": "Win"}, {"PlayerID": 2, "Result": "Loss"}]}
    monkeypatch.setattr(mpyq, "MPQArchive", lambda *a, **kw: SimpleNamespace(
        read_file=lambda _: json.dumps(metadata).encode()))
    _check_replay(tmp_path, seats, players)
    with pytest.raises(ValueError, match="contradicts"):
        _check_replay(tmp_path, seats[::-1], players)
    for side in metadata["Players"]:
        side["Result"] = "Undecided"
    with pytest.raises(ValueError, match="contradicts"):
        _check_replay(tmp_path, seats, players)
    _check_replay(tmp_path, seats, [dict(result="Result.Tie", end_reason="time_limit")] * 2)


def test_resume_requires_engine_and_distinct_seat_records(tmp_path, monkeypatch):
    from agents.react_agent import versus_benchmark as league
    from sc2bench_env import AgentTurn
    from sc2bench_env.interface.tools import ToolCall
    from sc2bench_env.versus import VersusMatch, run_versus

    def act(request):
        request.call_tool(ToolCall("advance", {"seconds": 5}))
        return AgentTurn()

    game = schedule(["a", "b"])[0]
    config = _config(game, dict(game_time_limit_seconds=4, terran_formation="legacy"))
    info = run_versus(VersusMatch(backend="fake", record_dir=tmp_path), act, act, config, verbose=False)
    folder = next(tmp_path.iterdir())
    seats = [dict(player=i, sc2_player_id=2-i, model_key=key, episode_id=p["episode_id"], instance=key)
             for i, (key, p) in enumerate(zip(("a", "b"), info["players"]))]
    engine = dict(clients=[dict(sc2_player_id=i, game_loop=90, raw_result="Result.Defeat",
                                reported_results={str(i): "Result.Defeat"}) for i in (1, 2)])
    monkeypatch.setattr(league, "_check_spawns", lambda *a: None)
    monkeypatch.setattr(league, "_check_replay", lambda *a: None)

    def credit(**changes):
        meta = dict(players=seats, valid_result=True, engine=engine)
        meta.update(changes)
        (folder / "match.json").write_text(json.dumps(meta), encoding="utf-8")
        return _result(folder, game, config, replay=True)

    assert credit()["winner"] == "tie"
    with pytest.raises(ValueError, match="player records"):
        credit(players=[None, seats[1]])
    for frame in (89, 40320):
        with pytest.raises(ValueError, match="final frame"):
            credit(engine={"clients": [dict(c, game_loop=frame) for c in engine["clients"]]})
    with pytest.raises(ValueError, match="client reports"):
        credit(engine={})
    for field in ("instance", "episode_id"):
        swapped = [seats[0], {**seats[1], field: seats[0][field]}]
        with pytest.raises(ValueError, match="instances|another seat"):
            credit(players=swapped)


@contextmanager
def scripted_models(config, fail_first=False, denied=None):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = request["model"]
            calls.append((model, self.headers["Authorization"]))
            if denied and model in denied:
                self.send_error(denied[model])
                return
            if fail_first and len(calls) == 1:
                self.send_error(503)
                return
            step = 5 if model == "script-5" else 8
            tool = dict(name="advance", arguments=json.dumps(dict(seconds=step)))
            message = dict(role="assistant", content="Wait.", tool_calls=[
                dict(id=f"call_{len(calls)}", type="function", function=tool)])
            body = json.dumps(dict(model=model, choices=[
                dict(message=message, finish_reason="tool_calls")])).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        pool = {m: dict(api_key="local-secret-" + m, api_url=url, model_name=m)
                for m in ("script-5", "script-8", *(denied or {}))}
        config.write_text(json.dumps(dict(llm_agents_pool=pool)), encoding="utf-8")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield calls
        finally:
            server.shutdown()
            thread.join()


def test_unavailable_key_pauses_affected_pairs_only(tmp_path, monkeypatch):
    from pathlib import Path

    config, root = tmp_path / "models.json", tmp_path / "results"
    original = Path.replace
    busy = [True]

    def replace(path, target):
        if target == root / "report.html" and busy:
            busy.pop()
            error = PermissionError("live report temporarily open")
            error.winerror = 5
            raise error
        return original(path, target)

    monkeypatch.setattr(Path, "replace", replace)
    args = ["--config", str(config), "--models", "denied", "script-5", "script-8",
            "--races", "zerg", "--maps", "AcropolisLE", "--backend", "fake",
            "--record-dir", str(root), "--game-time-limit", "4", "--max-parallel", "1",
            "--direct-http"]
    denied = {"denied": 403}
    with scripted_models(config, denied=denied) as calls:
        assert main(args) == 1
        assert not busy and (root / "report.html").exists()
        progress = json.loads((root / "progress.json").read_bytes())
        assert progress["valid_games"] == 2
        assert [g["status"] for g in progress["games"]] == ["blocked"] * 4 + ["completed"] * 2
        assert [m for m, _ in calls].count("denied") == 1
        denied.clear()
        assert main(args) == 0
        after = json.loads((root / "progress.json").read_bytes())
        assert after["valid_games"] == 6
        assert [g["attempts"] for g in after["games"]] == [2, 1, 1, 1, 1, 1]


def test_swapped_workers_retry_and_recover(tmp_path):
    config = tmp_path / "models.json"
    root = tmp_path / "results"
    args = ["--config", str(config), "--models", "script-5", "script-8",
            "--races", "terran", "--maps", "AcropolisLE", "--backend", "fake",
            "--record-dir", str(root), "--game-time-limit", "14", "--max-parallel", "2",
            "--api-attempts", "1", "--max-attempts-per-task", "2", "--direct-http"]
    with scripted_models(config, fail_first=True) as calls:
        code = main(args)
        progress = json.loads((root / "progress.json").read_text(encoding="utf-8"))
        assert code == 0, progress["games"]
        assert progress["valid_games"] == 2
        assert sorted(g["attempts"] for g in progress["games"]) == [1, 2]
        assert all(g["winner"] == "tie" for g in progress["games"])
        assert len(list(root.glob("matches/*/*/result.json"))) == 3
        for g in progress["games"]:
            path = root / g["record_dir"]
            assert (path / "log.txt").is_file()
            assert not list(path.glob("player_*/log.txt"))
            assert len(list(path.glob("player_*/session.json"))) == 2
            seats = json.loads((path / "match.json").read_text(encoding="utf-8"))["players"]
            assert seats[0]["instance"] != seats[1]["instance"]
            for i, seat in enumerate(seats):
                assert seat["model_key"] == g[f"player_{i}"]
                audit = path.parent / "audits" / (seat["instance"] + ".jsonl")
                rows = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
                assert {r["model_reported"] for r in rows if r["record_type"] == "api_call"} == {seat["model_name"]}
        assert set(calls) == {(m, "Bearer local-secret-" + m) for m in ("script-5", "script-8")}
        protocol = json.loads((root / "protocol.json").read_bytes())
        # A stable config key alone cannot identify a seat on resume.
        from agents.react_agent.versus_benchmark import _resume

        marker = path / "match.json"
        original_marker = marker.read_bytes()
        for field, changed in (("model_name", "old-model"), ("temperature", 0.6),
                               ("reasoning_effort", "high"), ("instance", None)):
            altered = json.loads(original_marker)
            a, b = altered["players"]
            if field == "instance":
                a[field], b[field] = b[field], a[field]
            else:
                a[field] = changed
            marker.write_text(json.dumps(altered), encoding="utf-8")
            resumed = _resume(root, protocol["schedule"], protocol)
            assert [row["id"] for row in resumed if row["status"] != "completed"] == [g["id"]], field
        marker.write_bytes(original_marker)
        for filename, key in (("session.json", "messages"), ("metrics.json", "model_calls"),
                              ("metrics.json", "tool_calls")):
            file = path / "player_0" / filename
            original = file.read_bytes()
            file.write_text(json.dumps({**json.loads(original), key: []}), encoding="utf-8")
            with pytest.raises(ValueError, match="interaction records"):
                _result(path, g, _config(g, protocol), replay=False)
            file.write_bytes(original)
        for filename in ("protocol.json", "progress.json", "report.html"):
            data = (root / filename).read_text(encoding="utf-8")
            assert "local-secret-" not in data and "127.0.0.1" not in data
        before = len(calls)
        (root / "progress.json").unlink()
        (path.parent / "result.json").unlink()
        assert main(args) == 0
        assert len(calls) == before
        assert (path.parent / "result.json").exists()
        with pytest.raises(SystemExit):
            main(args + ["--temperature", "0.5"])
        assert len(calls) == before
        # A cached result cannot credit a game with one missing player's record.
        retried = next(g for g in progress["games"] if g["attempts"] == 2)
        (root / retried["record_dir"] / "player_1" / "episode.txt").unlink()
        assert main(args) == 1
        status = json.loads((root / "progress.json").read_text(encoding="utf-8"))
        assert status["valid_games"] == 1 and status["status"] == "incomplete"
        assert [g["error"] for g in status["games"] if g["status"] == "failed"] == ["invalid_records"]
        assert len(calls) == before
