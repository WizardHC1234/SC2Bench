"""A repeated draft is a no-op, even if its validation is still pending."""
import os

import pytest

from agents.react_agent.initialization.files import WorkspaceFiles


@pytest.mark.parametrize("path", ["planning.md", "policy.md"])
def test_identical_draft_write_and_edit_do_not_touch_disk(tmp_path, path):
    files = WorkspaceFiles(tmp_path)
    args = {"path": path, "content": "Opening\n16 SCVs\n"}
    first = files.execute("write_file", args)
    assert first["written"] and not first.get("unchanged")
    target = tmp_path / path
    os.utime(target, (1000000000, 1000000000))
    before = target.stat().st_mtime_ns
    same = files.execute("write_file", args)
    assert same == {**first, "written": False, "unchanged": True}
    edit = {"path": path, "old_text": "16 SCVs", "new_text": "16 SCVs"}
    assert files.execute("edit_file", edit) == {**same, "replacements": 0}
    assert target.stat().st_mtime_ns == before

    changed = files.execute("edit_file", {**edit, "new_text": "18 SCVs"})
    assert changed["written"] and changed["sha256"] != first["sha256"]
    assert changed["replacements"] == 1 and changed["changed_start_line"] == 2
    assert files.execute("write_file", args) == first


def test_noop_detection_respects_readonly_and_unique_match_checks(tmp_path):
    files = WorkspaceFiles(tmp_path, readonly=("planning.md",))
    (tmp_path / "planning.md").write_text("text", encoding="utf-8")
    with pytest.raises(ValueError, match="read-only"):
        files.execute("write_file", {"path": "planning.md", "content": "text"})
    files.execute("write_file", {"path": "policy.md", "content": "a a"})
    for old in ("a", "b", ""):
        with pytest.raises(ValueError, match="Expected one exact"):
            files.execute("edit_file", {"path": "policy.md", "old_text": old, "new_text": old})
