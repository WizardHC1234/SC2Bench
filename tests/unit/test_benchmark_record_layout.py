"""Exercise the portable harness and compact artifacts without SC2 or a real API."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading
from uuid import uuid4

import pytest

from sc2bench_env.benchmark import BenchmarkRunner
from sc2bench_env.interface.config import EpisodeConfig
from tests.helpers.drive import scripted_advance


@pytest.mark.parametrize("parallel", [1, 2])
def test_console_capture_can_be_disabled_without_losing_records(tmp_path, parallel):
    batch = BenchmarkRunner(backend_factory=lambda: "fake", record_dir=tmp_path,
                            record_console=False).run(
        [EpisodeConfig(game_time_limit_seconds=1, seed=i) for i in [1, 2]],
        lambda: lambda request: scripted_advance(request), max_parallel=parallel,
    )
    assert batch["status"] == "completed"
    for row in batch["episodes"]:
        directory = Path(row["record_directory"])
        assert not (directory / "log.txt").exists()
        assert {"episode.txt", "session.json", "metrics.json"} <= {p.name for p in directory.iterdir()}


@pytest.mark.parametrize("reasoning_effort,pregame", [(None, False), ("medium", False), ("medium", True)])
def test_shared_tokenizer_compaction_usage_and_resume_end_to_end(tmp_path, reasoning_effort, pregame):
    pytest.importorskip("cloudpickle")
    from tests.unit.test_pregame_initialization import POLICY, plan
    received = []
    planning = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            planner = data["model"] == "deepseek-v4.1-flash"
            (planning if planner else received).append(data)
            summary = str(data["messages"][-1].get("content", "")).startswith("Summarize the supplied")
            message = {"role": "assistant", "content": "Earlier actions were submitted." if summary else "<think>" + "historical note " * 80 + "</think>Continue the current plan."}
            if planner:
                calls = [
                    ("write_file", {"path": "planning.md", "content": plan()}),
                    ("write_file", {"path": "policy.md", "content": POLICY}),
                ] if len(planning) == 1 else [("submit_strategy", {"path": "policy.md"})]
                message["tool_calls"] = [{"id": uuid4().hex, "type": "function", "function": {
                    "name": name, "arguments": json.dumps(args),
                }} for name, args in calls]
            elif not summary:
                message["tool_calls"] = [{"id": uuid4().hex, "type": "function", "function": {
                    "name": "advance", "arguments": json.dumps({"seconds": 1}),
                }}]
            response = {"id": uuid4().hex, "model": "mock-model", "choices": [{
                "index": 0, "message": message, "finish_reason": "stop" if summary else "tool_calls",
            }], "usage": {"prompt_tokens": 128, "completion_tokens": 8,
                           "prompt_tokens_details": {"cached_tokens": 64}}}
            encoded = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    record = tmp_path / "run"
    config = tmp_path / "model.json"
    model = {
        "api_key": "test-private-key", "api_url": f"http://127.0.0.1:{server.server_port}/v1",
        "model_name": "mock-model", "temperature": .7,
    }
    if reasoning_effort is not None:
        model.update(is_reasoning=True, reasoning_effort=reasoning_effort)
    pool = {"mock": model}
    if pregame:
        pool["deepseek-v4.1-flash"] = dict(api_url=model["api_url"], api_key="test-private-key",
                                           model_name="deepseek-v4.1-flash")
    config.write_text(json.dumps({"default_model_key": "mock", "llm_agents_pool": pool}))
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"schema_version": "1", "suite_id": "layout", "suite_version": "1",
        "purpose": "evaluation", "repetitions": 2, "game_seeds": [1, 2], "max_decisions": 20,
        "episode_defaults": {"race": "terran", "enemy_race": "terran", "map_name": "KairosJunctionLE",
                             "opponent": "mediumhard", "blocking_decisions": True, "game_time_limit_seconds": 8},
        "cases": [{"case_id": "macro", "episode": {"enemy_style": "macro"}}]}))
    root = Path(__file__).resolve().parents[2]
    command = [sys.executable, str(root / "scripts/run_react_benchmark.py"),
               "--config", str(config), "--suite", str(suite), "--record-dir", str(record),
               "--backend", "fake", "--max-parallel", "2",
               "--trigger-tokens", "1", "--direct-http"]
    if pregame:
        command.append("--pregame-strategy")
    try:
        dry = subprocess.run(command + ["--dry-run"], cwd=root, capture_output=True, text=True, timeout=30)
        assert dry.returncode == 0, dry.stderr
        assert json.loads(dry.stdout)["temperature"] == 0.0
        assert not record.exists()
        result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads((record / "report.json").read_text())
        assert report["status"] == "complete", report
        assert report["valid_games"] == 2
        if pregame:
            assert len(planning) == 2
            assert all(r["thinking"] == {"type": "disabled"} and "reasoning_effort" not in r for r in planning)
            review = json.loads(planning[1]["messages"][-1]["content"])["data"]["review"]
            assert review == {"planning.md": plan(), "policy.md": POLICY}
            assert report["shared_initialization"]["usage"]["calls"] == 2
            assert report["whole_experiment_usage_including_preflight"]["calls"] == len(received) + 2
            assert all(POLICY in r["messages"][0]["content"] for r in received if r.get("tools"))
            assert all("private budget marker" not in json.dumps(r) for r in received)
            assert len(list(record.rglob("submission.json"))) == 1
        assert report["all_attempt_usage"]["total"]["calls"] == len(received)
        assert report["all_attempt_usage"]["total"]["tokens"]["input"]["total_if_all_reported"] == 128 * len(received)
        assert report["all_attempt_usage"]["total"]["matched_cache_sample"]["hit_rate"] == .5
        assert report["valid_game_compactions"]["accepted"] > 0
        limit_key = "max_completion_tokens" if reasoning_effort else "max_tokens"
        summary_calls = [r for r in received if limit_key in r]
        assert summary_calls and all(r[limit_key] == 1600 for r in summary_calls)
        assert all("tools" not in r and "tool_choice" not in r for r in summary_calls)
        assert all(r.get("tools") for r in received if limit_key not in r)
        assert report["run_settings"]["thinking"] is bool(reasoning_effort)
        assert report["run_settings"]["temperature"] == 0.0
        assert all(r["temperature"] == 0.0 for r in received)
        assert report["run_settings"]["reasoning_effort"] == reasoning_effort
        if reasoning_effort:
            assert all(r["reasoning_effort"] == reasoning_effort for r in received)
            assert all("thinking" not in r and "chat_template_kwargs" not in r for r in received)
        else:
            assert all(r["thinking"] == {"type": "disabled"} for r in received)
            assert any("<think>historical note" in str(m.get("content", ""))
                       for r in received for m in r["messages"] if m["role"] == "assistant")
            assert all("reasoning_content" not in m for r in received for m in r["messages"])
        files = [p for p in record.rglob("*") if p.is_file()]
        assert not any(p.suffix == ".py" or p.name in {"tokenizer.json", "analysis.json", "runstate.json"} for p in files)
        logs = list(record.glob("matches/batch_*/episodes/*/log.txt"))
        assert len(logs) == 2
        for log in logs:
            text = log.read_text(encoding="utf-8")
            assert "[Agent input]" in text
            assert "[Model note]" in text
            assert "advance" in text and "[Tool result]" in text
        protocol = json.loads((record / "protocol.json").read_text(encoding="utf-8"))
        assert protocol["debug_logs"] is True
        assert protocol["reference_counter"]["encoding"] == "o200k_base"
        assert "tokenizer_assets" not in protocol
        assert not (record / "worker_audit").exists()
        assert not (record / "concurrency.jsonl").exists()
        assert len(list((record / "audits").glob("*.jsonl"))) == 2
        assert all('"record_type": "request"' not in p.read_text(encoding="utf-8") for p in (record / "audits").glob("*.jsonl"))
        assert "test-private-key" not in "".join(p.read_text(errors="replace") for p in files if p.suffix in {".json", ".jsonl", ".txt"})
        before = len(received)
        resumed = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=90)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert len(received) == before, "Resume replayed already completed games"
        assert len(planning) == (2 if pregame else 0), "Resume generated another policy"
    finally:
        server.shutdown()
        server.server_close()
