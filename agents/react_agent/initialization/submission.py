"""Submit a stage artifact, without assessing its strategic quality."""
import re

from sc2bench_env.interface.tools import ToolSpec
from .files import digest


def check_policy_language(content, tool_names):
    """Reject tool commands while leaving strategic language and numbers unrestricted."""
    words = set(re.findall(r"\b[a-z][a-z0-9_]*\b", content.lower()))
    identifiers = sorted(name for name in tool_names if "_" in name and name.lower() in words)
    assignments = re.findall(r"\b(?:mode|target|source|group|count|seconds)\s*=\s*[\w.-]+", content, re.IGNORECASE)
    assignments += re.findall(r'"(?:action|mode|target|source|group)"\s*:\s*"[^"\r\n]+"', content)
    commands = sorted(set(identifiers + assignments))
    if re.search(r"(?m)^ {0,3}(?:```|~~~)", content):
        commands.append("fenced code block")
    if commands:
        raise ValueError("Express these tool identifiers or parameters as natural-language strategy: "
                         + ", ".join(commands[:8]))


def submission_spec():
    return ToolSpec(
        name="submit_strategy", kind="action",
        description="Submit an existing nonempty natural-language policy.md and finish the stage. Checks file content and tool-command syntax, not tactics.",
        parameters={"type": "object", "properties": {"path": {"type": "string"}},
                    "required": ["path"], "additionalProperties": False},
    )


class Submission:
    def __init__(self, files, output="policy.md", *, tool_names=()):
        self.files, self.output = files, output
        self.tool_names = tool_names
        self.accepted = None

    def execute(self, relative):
        if self.accepted is not None:
            raise ValueError("Stage already completed")
        path = self.files.path(relative)
        if path.relative_to(self.files.root).as_posix() != self.output:
            raise ValueError(f"Submit the requested output file {self.output}")
        content = path.read_text(encoding="utf-8")
        if not content.strip():
            raise ValueError("The strategy file is empty")
        check_policy_language(content, self.tool_names)
        self.accepted = {
            "accepted": True, "path": self.output, "characters": len(content),
            "sha256": digest(content), "checks": ["file_exists", "nonempty", "natural_language"],
        }
        return self.accepted
