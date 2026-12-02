"""Small, capability-limited file tools; no shell or arbitrary code execution."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import tempfile
import os


def _schema(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False}}}


TEXT = {"type": "string"}
INTEGER = {"type": "integer", "minimum": 0}


def limit_schema(maximum):
    return {"type": "integer", "minimum": 1, "maximum": maximum}


class FileTools:
    """Virtual mounts shared by schema discovery and the actual dispatcher.

    Paths are relative virtual names, e.g. match/states.jsonl. Resolved paths
    must remain inside their mount. Only explicitly named files/directories
    are writable. Each phase receives a fresh instance with its own mounts.
    """

    def __init__(self, mounts: dict[str, Path], *, writable_files=(), writable_dirs=()):
        self.mounts = {name: Path(path).resolve(strict=True) for name, path in mounts.items()}
        self.writable_files = set(writable_files)
        self.writable_dirs = set(writable_dirs)
        self._handlers = {name: getattr(self, name) for name in
                          ("list_files", "read_file", "search_files", "write_file", "edit_file")}

    @property
    def schemas(self):
        return [
            _schema("list_files", "List accessible files and byte sizes; path is a virtual directory or empty for mounts.",
                    {"path": TEXT, "offset": INTEGER, "limit": limit_schema(200)}, []),
            _schema("read_file", "Read UTF-8 text by character offset. Continue at next_offset until eof. Binary replays are not text.",
                    {"path": TEXT, "offset": INTEGER, "limit": limit_schema(24000)}, ["path"]),
            _schema("search_files", "Literal substring search in text files. Returns line numbers and character offsets for read_file. No diagnosis or summarization.",
                    {"path": TEXT, "pattern": TEXT, "offset": INTEGER, "limit": limit_schema(40)}, ["path", "pattern"]),
            _schema("write_file", "Create or replace an allowed UTF-8 file. Match evidence and published policies are read-only.",
                    {"path": TEXT, "content": TEXT}, ["path", "content"]),
            _schema("edit_file", "Replace exactly one matching substring in an allowed text file; fails if missing or ambiguous.",
                    {"path": TEXT, "old_text": TEXT, "new_text": TEXT}, ["path", "old_text", "new_text"]),
        ]

    def _resolve(self, name: str, *, write=False) -> Path:
        if not isinstance(name, str) or "\\" in name or ":" in name or "\x00" in name:
            raise ValueError("Use relative virtual paths with forward slashes")
        parts = PurePosixPath(name).parts
        if not parts or parts[0] not in self.mounts or ".." in parts or name.startswith("/"):
            raise PermissionError("Path is outside the available workspace")
        root = self.mounts[parts[0]]
        path = root.joinpath(*parts[1:]).resolve()
        if path != root and root not in path.parents:
            raise PermissionError("Resolved path escapes its mount")
        normalized = "/".join(parts)
        if write and not (normalized in self.writable_files or any(
            normalized.startswith(directory.rstrip("/") + "/") for directory in self.writable_dirs
        )):
            raise PermissionError("This path is read-only in the current phase")
        return path

    @staticmethod
    def _bounds(offset, limit, maximum):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= maximum:
            raise ValueError(f"offset must be >= 0; limit must be between 1 and {maximum}")

    def _files(self, name):
        path = self._resolve(name)
        root_name = PurePosixPath(name).parts[0]
        root = self.mounts[root_name]
        for item in sorted(path.rglob("*") if path.is_dir() else [path]):
            if not item.is_file():
                continue
            virtual = root_name + "/" + item.relative_to(root).as_posix()
            try:
                self._resolve(virtual)
            except PermissionError:
                continue
            yield virtual, item

    def list_files(self, path="", offset=0, limit=100):
        self._bounds(offset, limit, 200)
        if not path:
            return {"mounts": sorted(self.mounts), "writable_files": sorted(self.writable_files),
                    "writable_dirs": sorted(self.writable_dirs)}
        rows = [{"path": name, "bytes": item.stat().st_size} for name, item in self._files(path)]
        return {"files": rows[offset:offset + limit], "total": len(rows),
                "next_offset": offset + limit if offset + limit < len(rows) else None}

    def read_file(self, path, offset=0, limit=12000):
        self._bounds(offset, limit, 24000)
        with self._resolve(path).open(encoding="utf-8") as stream:
            remaining = offset
            while remaining:
                skipped = stream.read(min(remaining, 65536))
                if not skipped:
                    break
                remaining -= len(skipped)
            content = stream.read(limit)
            eof = not stream.read(1)
        return {"path": path, "offset": offset, "content": content, "eof": eof,
                "next_offset": None if eof else offset + len(content)}

    def search_files(self, path, pattern, offset=0, limit=20):
        self._bounds(offset, limit, 40)
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("pattern must be a nonempty literal substring")
        matches, seen = [], 0
        for virtual, item in self._files(path):
            if item.suffix.lower() not in {".json", ".jsonl", ".md", ".txt"}:
                continue
            position = 0
            with item.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    index = line.find(pattern)
                    if index >= 0:
                        if seen >= offset:
                            if len(matches) == limit:
                                return {"matches": matches, "next_offset": seen}
                            start = max(0, index - 160)
                            matches.append({"path": virtual, "line": line_number,
                                            "offset": position + start, "match_offset": position + index,
                                            "excerpt": line[start:start + 1000].rstrip("\n")})
                        seen += 1
                    position += len(line)
        return {"matches": matches, "next_offset": None}

    def write_file(self, path, content):
        target = self._resolve(path, write=True)
        if not isinstance(content, str) or len(content) > 64000:
            raise ValueError("content must be text of at most 64000 characters")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=target.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        try:
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return {"path": path, "characters": len(content)}

    def edit_file(self, path, old_text, new_text):
        target = self._resolve(path, write=True)
        content = target.read_text(encoding="utf-8")
        if not old_text or content.count(old_text) != 1:
            raise ValueError("old_text must match exactly once")
        return self.write_file(path, content.replace(old_text, new_text, 1))

    def call(self, name, arguments):
        try:
            if name not in self._handlers:
                raise PermissionError("Tool is unavailable in this phase")
            if not isinstance(arguments, dict):
                raise ValueError("Arguments must be a JSON object")
            return {"ok": True, **self._handlers[name](**arguments)}
        except (OSError, ValueError, TypeError, UnicodeError) as error:
            return {"ok": False, "error": type(error).__name__, "message": str(error)}
