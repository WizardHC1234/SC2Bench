"""Configuration helpers for the example LLM agent."""
from __future__ import annotations


import argparse
import json
import math
import os
from pathlib import Path


DEFAULT_API_KEY = "EMPTY"
DEFAULT_API_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4.1-flash"
_MODEL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"

DEFAULT_TEMPERATURE = 0.0

SAFE_API_ERROR_TYPES = frozenset({
    "HTTPError", "URLError", "TimeoutError", "ConnectionError", "OSError",
    "SSLError", "RemoteDisconnected", "ConnectionResetError",
    "ConnectionAbortedError", "BrokenPipeError", "IncompleteRead",
    "BadStatusLine", "HTTPException", "JSONDecodeError", "UnicodeDecodeError",
    "ValueError", "KeyError", "IndexError", "TypeError", "RuntimeError",
})


def _positive_number(value: str, *, integer: bool) -> int | float:
    try:
        number = int(value) if integer else float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive number") from error
    if integer:
        if type(number) is not int or number < 1:
            raise argparse.ArgumentTypeError("must be a positive integer")
        return number
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return number


def positive_int(value: str) -> int:
    return int(_positive_number(value, integer=True))


def positive_float(value: str) -> float:
    return float(_positive_number(value, integer=False))


def parse_temperature(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("temperature must be >= 0")
    return number


def env_setting(name: str, default: str = "") -> str:
    return (os.environ.get(name) or "").strip() or default


def resolve_model_api(data: dict, row: dict) -> dict:
    """Resolve a model's endpoint and key together, leaving inline configs unchanged."""
    if "provider" not in row:
        return row
    name = row["provider"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Model provider must be a nonempty string")
    if "api_url" in row or "api_key" in row:
        raise ValueError("Use either provider or inline api_url and api_key")
    providers = data.get("providers")
    provider = providers.get(name) if isinstance(providers, dict) else None
    if not isinstance(provider, dict):
        raise ValueError(f"Unknown model provider {name!r}")
    result = dict(row)
    for field in ("api_url", "api_key"):
        value = provider.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Provider {name!r} needs a nonempty {field}")
        result[field] = value.strip()
    return result


def _local_default_model() -> dict:
    """Read the optional default entry from the existing local model pool."""
    try:
        data = json.loads(_MODEL_CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeError) as error:
        raise ValueError("agents/config.json must contain valid JSON") from error
    if not isinstance(data, dict):
        raise ValueError("agents/config.json must contain a JSON object")
    if "default_model_key" not in data:
        return {}
    key = data["default_model_key"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("default_model_key must be a nonempty string")
    pool = data.get("llm_agents_pool")
    if not isinstance(pool, dict):
        raise ValueError("default_model_key requires llm_agents_pool")
    row = pool.get(key.strip())
    if not isinstance(row, dict):
        raise ValueError("default_model_key must select an existing model entry")
    row = resolve_model_api(data, row)
    for field in ("api_key", "api_url", "model_name"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"default model entry needs a nonempty {field}")
    return row


def _llm_setting(name: str, field: str, default: str) -> str:
    override = env_setting(name)
    if override:
        return override
    return _local_default_model().get(field, default)


def llm_api_key() -> str:
    return _llm_setting("LLM_API_KEY", "api_key", DEFAULT_API_KEY)


def llm_base_url() -> str:
    return _llm_setting("LLM_BASE_URL", "api_url", DEFAULT_API_BASE_URL)


def llm_model() -> str:
    return _llm_setting("LLM_MODEL", "model_name", DEFAULT_MODEL)
