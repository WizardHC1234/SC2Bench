"""OpenAI-compatible chat-completions client used by the example agent."""
from __future__ import annotations


import hashlib
import json
import re
import ssl
import time
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from socket import timeout as SocketTimeout
from typing import Any, Callable, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .config import DEFAULT_API_BASE_URL, DEFAULT_MODEL, DEFAULT_TEMPERATURE
from .tool_arguments import repair_arguments


def _https_context() -> ssl.SSLContext:
    """Use certifi so a broken Windows certificate store cannot abort HTTPS calls."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())

def split_reasoning(text: str) -> tuple[str, str]:
    pattern = r"<think\b[^>]*>(.*?)</think>"
    thoughts = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    content = re.sub(pattern, "", text, flags=re.IGNORECASE | re.DOTALL)
    content = re.sub(r"<think\b[^>]*>.*", "", content,
                     flags=re.IGNORECASE | re.DOTALL)
    content = re.sub(r"</think\s*>", "\n\n", content, flags=re.IGNORECASE)
    return content.strip(), "\n\n".join(thought.strip() for thought in thoughts)


def _parse_tool_calls(message: Mapping[str, Any], tools=None) -> list[dict[str, Any]]:
    schemas = {t['function']['name']: t['function']['parameters'] for t in tools or []}
    parsed = []
    for item in message.get("tool_calls") or []:
        if not isinstance(item, Mapping):
            continue
        function = item.get("function") if isinstance(
            item.get("function"), Mapping) else item
        arguments = function.get("arguments") if isinstance(
            function, Mapping) else {}
        original_arguments = arguments
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                pass
        name = str(function.get("name") or item.get("name") or "")
        arguments, repairs = repair_arguments(arguments, schemas.get(name, {"type": "object"}))
        parsed.append({
            "id": str(item.get("id") or ""),
            "name": name,
            "arguments": arguments if isinstance(arguments, dict) else {"_raw": original_arguments},
            "raw": item,
            **({"argument_repairs": {"paths": repairs, "original_arguments": original_arguments,
                                      "repaired_arguments": arguments}} if repairs else {}),
        })
    return parsed


def _retry_after_seconds(error: HTTPError) -> Optional[float]:
    value = error.headers.get("Retry-After") if error.headers is not None else None
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            from datetime import datetime, timezone

            seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, min(60.0, seconds))


def _kimi_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    """Encode the exclusive target/mode choice for gateways rejecting oneOf."""
    fn = tool.get("function", {})
    if fn.get("name") not in ("dispatch_group", "attack_group"):
        return tool
    p = fn.get("parameters", {})
    required = set(p.get("required", ()))
    alternatives = {"target", "mode"}
    if (p.get("oneOf") != [{"required": ["target"]}, {"required": ["mode"]}]
            or p.get("additionalProperties") is not False
            or required & alternatives or set(p.get("properties", {})) != required | alternatives
            or "minProperties" in p or "maxProperties" in p):
        return tool
    # Required keys plus exactly one of the two remaining, no other keys allowed.
    size = len(required) + 1
    schema = dict(p, minProperties=size, maxProperties=size)
    del schema["oneOf"]
    return dict(tool, function=dict(fn, parameters=schema))


def build_chat_payload(
    *, model: str, messages: list[dict[str, Any]], temperature: float | None, thinking: bool,
    tools: Optional[list] = None,
) -> dict[str, Any]:
    """OpenAI-compatible body. Kimi K2.5 rejects the DeepSeek thinking fields."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if model.lower().split("/")[-1] == "kimi-k3.2-flash":
        # K3.2 Flash fixes sampling and uses reasoning_effort instead of a thinking switch.
        payload.pop("temperature", None)
        if tools:
            tools = [_kimi_tool_schema(tool) for tool in tools]
    elif "kimi" in model.lower():
        # Kimi K2.5 only accepts 0.6 with thinking off, and 1 with thinking on.
        payload["temperature"] = 1.0 if thinking else 0.6
        payload["thinking"] = {"type": "enabled" if thinking else "disabled"}
        payload["chat_template_kwargs"] = {"thinking": thinking}
    else:
        payload["chat_template_kwargs"] = {"thinking": thinking, "enable_thinking": thinking}
        payload["response_format"] = {"type": "text"}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    return payload


def make_llm_call(
    *, api_key: str, base_url: str = DEFAULT_API_BASE_URL, model: str = DEFAULT_MODEL,
    timeout: float = 120, temperature: float | None = DEFAULT_TEMPERATURE, thinking: bool = False,
    preserve_think_tags: bool = False,
    payload_builder: Optional[Callable[..., dict[str, Any]]] = None,
    open_request: Optional[Callable[..., Any]] = None,
) -> Callable[..., dict[str, Any]]:
    if not api_key.strip():
        raise ValueError("LLM_API_KEY is required")
    if not base_url.strip() or not model.strip():
        raise ValueError("LLM_BASE_URL and LLM_MODEL are required")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    parsed_url = urlsplit(endpoint)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError("API gateway must be an http:// or https:// address")
    if parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment:
        raise ValueError(
            "API gateway must not contain URL credentials, query or fragment")

    def call(messages: list[dict[str, Any]], tools: Optional[list] = None, *,
             max_tokens: Optional[int] = None, **_ignored: Any) -> dict[str, Any]:
        payload = (payload_builder or build_chat_payload)(
            model=model, messages=messages, temperature=temperature,
            thinking=thinking, tools=tools,
        )
        if max_tokens is not None:
            limit_key = "max_completion_tokens" if "reasoning_effort" in payload else "max_tokens"
            payload[limit_key] = max_tokens
        request = Request(
            endpoint, data=json.dumps(
                payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        context = _https_context() if parsed_url.scheme == "https" else None
        try:
            with (open_request or urlopen)(request, timeout=timeout, context=context) as http_response:
                completion = json.loads(http_response.read().decode("utf-8"))
            choice = completion["choices"][0]
            message = choice["message"]
            raw = message.get("content") or ""
            if raw and not isinstance(raw, str):
                raise ValueError("message.content is not text")
            if preserve_think_tags and not thinking:
                # Prompted analysis is ordinary content, not provider reasoning.
                content, thoughts = raw, ""
            else:
                content, thoughts = split_reasoning(raw)
            tool_calls = _parse_tool_calls(
                message if isinstance(message, Mapping) else {}, tools)
            fingerprint = completion.get("system_fingerprint")
            return {
                "content": content, "raw_content": raw if isinstance(raw, str) else "",
                "reasoning": message.get("reasoning_content") or message.get("reasoning") or thoughts,
                "model": completion.get("model") or model,
                "model_reported": completion.get("model") or None,
                "request_sha256": hashlib.sha256(request.data).hexdigest(),
                **({"system_fingerprint_sha256": hashlib.sha256(fingerprint.encode()).hexdigest()}
                   if isinstance(fingerprint, str) and fingerprint else {}),
                "usage": completion.get("usage") or {},
                "finish_reason": choice.get("finish_reason") or "",
                "thinking_requested": thinking,
                "latency_seconds": round(time.perf_counter() - started, 6),
                "actual_messages": messages, "error": "",
                "tool_calls": tool_calls,
            }
        except (URLError, OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
            status = exc.code if isinstance(exc, HTTPError) else None
            retryable = (
                status in {408, 429} or (status is not None and status >= 500)
            ) if status is not None else isinstance(
                exc, (URLError, OSError, HTTPException, json.JSONDecodeError, UnicodeDecodeError)
            )
            return {
                "content": "", "raw_content": "", "model": model,
                "thinking_requested": thinking, "actual_messages": messages,
                "error": "TimeoutError" if isinstance(exc, (TimeoutError, SocketTimeout)) else type(exc).__name__,
                "http_status": status,
                "retryable": retryable,
                "retry_after_seconds": (
                    _retry_after_seconds(exc) if isinstance(exc, HTTPError) else None
                ),
                "latency_seconds": round(time.perf_counter() - started, 6),
                "tool_calls": [],
            }

    return call


