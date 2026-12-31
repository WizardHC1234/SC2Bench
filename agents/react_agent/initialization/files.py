"""Workspace file tools; access checks happen at execution time."""
from __future__ import annotations

import hashlib
from pathlib import Path
from sc2bench_env.interface.tools import ToolSpec


def digest(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def file_tool_specs():
    text = {"type": "string"}
    definitions = [
        ("read_file", "Read a UTF-8 file in this stage workspace; returns its content or an error.",
         {"path": text}),
        ("write_file", "Create or replace a UTF-8 file in this workspace. reference/ is read-only. Returns the actual write receipt.",
         {"path": text, "content": text}),
        ("edit_file", "Replace one exact occurrence of old_text with new_text. Rejects missing or ambiguous matches. reference/ is read-only.",
         {"path": text, "old_text": text, "new_text": text}),
    ]
    return [ToolSpec(name=name, kind="read" if name == "read_file" else "action",
                     description=description, parameters={
                         "type": "object", "properties": fields,
                         "required": list(fields), "additionalProperties": False})
            for name, description, fields in definitions]


class WorkspaceFiles:
    def __init__(self, root, *, readonly=("reference",)):
        self.root = Path(root).resolve()
        self.readonly = tuple(Path(p) for p in readonly)
        if any(p.is_absolute() or ".." in p.parts for p in self.readonly):
            raise ValueError("Read-only paths must be relative to the workspace")

    def path(self, relative, *, writing=False):
        # Resolve links as well as '..' before checking either boundary.
        value = (self.root / relative).resolve()
        try:
            rel = value.relative_to(self.root)
        except ValueError:
            raise ValueError("Path must stay inside the stage workspace")
        if not rel.parts:
            raise ValueError("A file path is required")
        if writing and any(rel == p or p in rel.parents for p in self.readonly):
            raise ValueError("This path is read-only")
        return value

    def execute(self, name, arguments):
        if name not in {"read_file", "write_file", "edit_file"}:
            raise ValueError("Unknown file tool")
        path = self.path(arguments["path"], writing=name != "read_file")
        relative = path.relative_to(self.root).as_posix()
        if name == "read_file":
            content = path.read_text(encoding="utf-8")
            return {"path": relative, "content": content, "characters": len(content)}
        draft = relative in ("planning.md", "policy.md")
        previous = None
        line = None
        if name == "edit_file":
            previous = path.read_text(encoding="utf-8")
            old = arguments["old_text"]
            count = previous.count(old) if old else 0
            if count != 1:
                raise ValueError(f"Expected one exact nonempty match; found {count}")
            line = previous[:previous.index(old)].count("\n") + 1
            content = previous.replace(old, arguments["new_text"], 1)
        else:
            content = arguments["content"]
            if draft and path.is_file():
                previous = path.read_text(encoding="utf-8")
        data = {"path": relative, "characters": len(content), "sha256": digest(content)}
        if draft and content == previous:
            data.update(written=False, unchanged=True)
            if line is not None:
                data["replacements"] = 0
            return data
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        data["written"] = True
        if line is not None:
            data.update(replacements=1, changed_start_line=line,
                        old_text=old, new_text=arguments["new_text"])
        return data
