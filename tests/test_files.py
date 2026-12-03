import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from myagent.core.executor import ToolError
from myagent.tools.files import MAX_FILE_BYTES, Workspace
from myagent.tools.search import search_code


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary) / "workspace"
        self.root.mkdir()
        self.target = self.root / "settings.py"
        self.target.write_bytes(b"DEBUG = True\r\n")
        self.approve = Mock(return_value=True)
        self.workspace = Workspace(self.root, self.approve)

    def test_list_read_and_edit(self):
        (self.root / ".git").mkdir()
        self.target.chmod(0o750)
        self.assertEqual(json.loads(self.workspace.list_directory("."))["entries"], ["settings.py"])
        self.assertEqual(self.workspace.read_file("settings.py"), "DEBUG = True\r\n")
        self.workspace.edit_file("settings.py", "True", "False")
        self.assertEqual(self.target.read_bytes(), b"DEBUG = False\r\n")
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o750)
        self.assertIn("+DEBUG = False", self.approve.call_args.args[1])

    def test_denied_edit_preserves_file(self):
        self.approve.return_value = False
        with self.assertRaisesRegex(ToolError, "declined"):
            self.workspace.edit_file("settings.py", "True", "False")
        self.assertEqual(self.target.read_bytes(), b"DEBUG = True\r\n")

    def test_changed_file_during_approval_is_preserved(self):
        def approve(path, diff):
            self.target.write_text("# User edited the file\n")
            return True

        self.workspace.approve = approve
        with self.assertRaisesRegex(ToolError, "changed during approval"):
            self.workspace.edit_file("settings.py", "True", "False")
        self.assertEqual(self.target.read_text(), "# User edited the file\n")

    def test_ambiguous_match_does_not_prompt(self):
        self.target.write_text("aaa")
        with self.assertRaisesRegex(ToolError, "exactly once"):
            self.workspace.edit_file("settings.py", "aa", "b")
        self.approve.assert_not_called()

    def test_blocks_traversal_links_and_git_metadata(self):
        outside = self.root.parent / "outside.txt"
        outside.write_text("outside")
        (self.root / "external").symlink_to(self.root.parent, target_is_directory=True)
        (self.root / "symlink.txt").symlink_to(outside)
        os.link(outside, self.root / "hardlink.txt")
        for path in ("../outside.txt", str(outside), "external/outside.txt", "symlink.txt",
                     "hardlink.txt", ".git/config"):
            with self.subTest(path=path), self.assertRaises(ToolError):
                self.workspace.read_file(path)
            with self.subTest(path=path), self.assertRaises(ToolError):
                self.workspace.edit_file(path, "outside", "inside")
        self.assertEqual(outside.read_text(), "outside")
        self.approve.assert_not_called()

    def test_rejects_binary_oversized_and_non_regular_files(self):
        for data in (b"\x00", b"\xff", b"x" * (MAX_FILE_BYTES + 1)):
            self.target.write_bytes(data)
            with self.assertRaises(ToolError):
                self.workspace.read_file("settings.py")
        os.mkfifo(self.root / "pipe")
        with self.assertRaises(ToolError):
            self.workspace.read_file("pipe")

    def test_search_reports_matching_lines_and_skips_links(self):
        (self.root / ".venv").mkdir()
        (self.root / ".venv" / "skip.py").write_text("DEBUG\n")
        (self.root / "src").mkdir()
        (self.root / "src" / "main.py").write_text("# comment\nprint(DEBUG)\n")
        (self.root / "src" / "linked.py").symlink_to(self.target)
        result = json.loads(search_code(self.workspace, "src", "DEBUG"))
        self.assertEqual(result, {"matches": [{"path": "src/main.py", "line": 2,
                                               "text": "print(DEBUG)"}], "truncated": False})
        all_matches = json.loads(search_code(self.workspace, ".", "DEBUG"))["matches"]
        self.assertEqual([match["path"] for match in all_matches], ["settings.py", "src/main.py"])

    def test_undo_refuses_external_change_and_keeps_other_files(self):
        other = self.root / "other.py"
        other.write_text("user work\n")
        self.workspace.edit_file("settings.py", "True", "False")
        self.target.write_text("DEBUG = False\n# extra edit\n")
        with self.assertRaisesRegex(ToolError, "changed since"):
            self.workspace.undo_edit("settings.py")
        self.assertIn("# extra edit", self.target.read_text())
        self.target.write_bytes(b"DEBUG = False\r\n")
        self.approve.return_value = False
        with self.assertRaisesRegex(ToolError, "declined"):
            self.workspace.undo_edit("settings.py")
        self.approve.return_value = True
        self.workspace.undo_edit("./settings.py")
        self.assertEqual(self.target.read_bytes(), b"DEBUG = True\r\n")
        self.assertEqual(other.read_text(), "user work\n")
