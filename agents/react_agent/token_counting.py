"""One model-independent context measure for SC2Bench ReAct experiments."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


DEFAULT_TRIGGER_TOKENS = 48 * 1024
ENCODING_NAME = "o200k_base"


def _tiktoken():
    try:
        import tiktoken
    except ImportError:
        raise ValueError('Install the optional dependency: pip install -e ".[compaction]"') from None
    return tiktoken


def reference_counter_info():
    return {"library": "tiktoken", "version": _tiktoken().__version__, "encoding": ENCODING_NAME,
            "format": "compact_json_messages_tools_v1"}


def add_trigger_argument(parser):
    parser.add_argument("--trigger-tokens", type=int, default=None,
                        help=f"Full-session compaction threshold (default {DEFAULT_TRIGGER_TOKENS}, 0 disables)")
    # Older launch scripts pass this path. Never load a model-specific tokenizer.
    parser.add_argument("--tokenizer-dir", help=argparse.SUPPRESS)


def resolve_trigger(parser, args):
    full_session = getattr(args, "conversation_mode", "full_session") == "full_session"
    if args.trigger_tokens is None:
        return DEFAULT_TRIGGER_TOKENS if full_session else 0
    if args.trigger_tokens < 0:
        parser.error("--trigger-tokens must be nonnegative")
    if args.trigger_tokens and not full_session:
        parser.error("--trigger-tokens requires --conversation-mode full_session")
    return args.trigger_tokens


class ReferenceTokenCounter:
    """Count the same UTF-8 JSON payload for every provider, including tool schemas."""

    def __init__(self):
        # Worker processes use different temporary directories. Share the verified BPE cache.
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(Path(__file__).resolve().parents[2] / "cache" / "tiktoken"))
        self.encoding = _tiktoken().get_encoding(ENCODING_NAME)

    def __call__(self, messages, tools):
        payload = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False,
                             separators=(",", ":"), sort_keys=True)
        return len(self.encoding.encode_ordinary(payload))
