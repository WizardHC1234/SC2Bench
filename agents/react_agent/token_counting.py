"""Offline reference token counting with shared, explicitly supplied assets."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path


DEFAULT_TOKENIZER_DIR = Path(__file__).resolve().parents[2] / "cache" / "tokenizers" / "deepseek-v4"


class ReferenceTokenCounter:
    def __init__(self, directory=DEFAULT_TOKENIZER_DIR):
        self.directory = Path(directory).resolve()
        files = [self.directory / name for name in ("tokenizer.json", "encoding_dsv4.py")]
        if not all(path.is_file() for path in files):
            raise ValueError(f"Missing reference tokenizer assets in {self.directory}; "
                             "provide tokenizer.json and encoding_dsv4.py via --tokenizer-dir")
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise ValueError('Install the optional dependency: pip install -e ".[compaction]"') from None

        self.tokenizer = Tokenizer.from_file(str(files[0]))
        spec = importlib.util.spec_from_file_location("sc2bench_reference_encoding", files[1])
        self.encoder = importlib.util.module_from_spec(spec)
        # Avoid putting compiled copies of external assets inside experiment records.
        exec(compile(files[1].read_text(encoding="utf-8"), str(files[1]), "exec"), self.encoder.__dict__)
        self.asset_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}

    def __call__(self, messages, tools):
        data = [dict(messages[0], tools=tools), *messages[1:]]
        encoded = self.encoder.encode_messages(data, thinking_mode="chat")
        return len(self.tokenizer.encode(encoded, add_special_tokens=False).ids) + 2
