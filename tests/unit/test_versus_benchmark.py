"""Paired evaluation, including the actual spawn workers and local HTTP clients."""
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread

import pytest

from agents.react_agent.versus_benchmark import main, schedule


def test_paired_plan(capsys, tmp_path):
    keys = list("abcdefgh")
    assert main(["--dry-run", "--models", *keys, "--record-dir", str(tmp_path)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["expected_valid_games"] == len(plan["schedule"]) == 336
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


@contextmanager
def scripted_models(config, fail_first=False):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = request["model"]
            calls.append((model, self.headers["Authorization"]))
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
                for m in ("script-5", "script-8")}
        config.write_text(json.dumps(dict(llm_agents_pool=pool)), encoding="utf-8")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield calls
        finally:
            server.shutdown()
            thread.join()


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
