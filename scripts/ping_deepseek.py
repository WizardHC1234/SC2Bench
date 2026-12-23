"""Call a configured DeepSeek endpoint every 20 minutes.

Reads agents/config.json and never prints the API key. Stop with Ctrl+C.

    python scripts/ping_deepseek.py
    python scripts/ping_deepseek.py --name deepseek-v4-pro --interval 20
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "agents" / "config.json"
DEFAULT_NAME = "deepseek-v4.1-flash"


def load_agent(name: str) -> dict:
    pool = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["llm_agents_pool"]
    if name not in pool:
        known = ", ".join(sorted(pool))
        raise SystemExit(f"Unknown agent {name!r}. Configured names: {known}")
    agent = pool[name]
    base = str(agent.get("api_url") or "").rstrip("/")
    key = str(agent.get("api_key") or "")
    model = str(agent.get("model_name") or "")
    if not base or not key or not model:
        raise SystemExit(f"{name} is missing api_url, api_key, or model_name")
    return {"name": name, "base": base, "key": key, "model": model}


def call_once(agent: dict, timeout: float) -> str:
    payload = {
        "model": agent["model"],
        "messages": [{"role": "user", "content": "Reply with ok."}],
        "temperature": 0,
        "max_tokens": 8,
        "stream": False,
    }
    request = urllib.request.Request(
        agent["base"] + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {agent['key']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    message = ((body.get("choices") or [{}])[0].get("message") or {})
    text = str(message.get("content") or "").replace("\n", " ").strip()
    return text[:80] or "(empty)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ping a DeepSeek-compatible endpoint on a timer.")
    parser.add_argument("--name", default=DEFAULT_NAME, help="Key in agents/config.json llm_agents_pool")
    parser.add_argument("--interval", type=float, default=20, help="Minutes between calls")
    parser.add_argument("--timeout", type=float, default=60, help="HTTP timeout in seconds")
    args = parser.parse_args()
    if args.interval <= 0:
        raise SystemExit("--interval must be positive")
    agent = load_agent(args.name)
    print(
        f"Pinging {agent['name']} {agent['base']} model={agent['model']} "
        f"every {args.interval:g} min. Ctrl+C to stop."
    )
    while True:
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        started = time.perf_counter()
        try:
            reply = call_once(agent, args.timeout)
            elapsed = time.perf_counter() - started
            print(f"{stamp} ok {elapsed:.1f}s {reply}")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:160].replace("\n", " ")
            print(f"{stamp} http {error.code} {detail}")
        except Exception as error:
            print(f"{stamp} error {type(error).__name__}: {error}")
        time.sleep(args.interval * 60)


if __name__ == "__main__":
    main()
