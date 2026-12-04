import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from myagent.core.context import ContextLimit, fit_context
from myagent.core.session import open_session
from myagent.core.types import Prompt, Reply, ToolCall, ToolResult


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.system = (Prompt("system", "Project instructions"),)
        self.user = Prompt("user", "Current task")

    def test_oversized_tool_output_keeps_call_ids_and_status(self):
        calls = (ToolCall("one", "read_file", {"path": "src/main.py"}),
                 ToolCall("two", "read_file", {"path": "missing"}))
        batch = (Reply("Inspecting", calls, thinking="x" * 5_000),
                 ToolResult("one", "read_file", "🚀" * 5_000),
                 ToolResult("two", "read_file", "Missing file", failed=True))
        messages = fit_context(self.system, self.user, (), [batch], (), 750)
        self.assertEqual(messages[:2], (*self.system, self.user))
        self.assertEqual(messages[-3].calls, calls)
        self.assertIn("truncated", messages[-2].content)
        self.assertEqual(messages[-2].call_id, "one")
        self.assertEqual(messages[-1], batch[-1])

    def test_prior_turn_can_keep_final_answer_without_large_tool_trace(self):
        request = Prompt("user", "Earlier task")
        final = Reply("The build passed.")
        old = (request, Reply("", (ToolCall("old", "search", {}),)),
               ToolResult("old", "search", "log" * 5_000), final)
        messages = fit_context(self.system, self.user, (old,), [], (), 350)
        self.assertEqual(messages, (*self.system, request, final, self.user))

    def test_current_tool_batches_are_removed_as_whole_groups(self):
        old_call = ToolCall("old", "read", {})
        new_call = ToolCall("new", "read", {})
        old = (Reply("", (old_call,)), ToolResult("old", "read", "x" * 2_000))
        new = (Reply("", (new_call,)), ToolResult("new", "read", "small"))
        self.assertEqual(fit_context(self.system, self.user, (), [old, new], (), 500),
                         (*self.system, self.user, *new))

    def test_rejects_oversized_required_messages(self):
        with self.assertRaisesRegex(ContextLimit, "current prompt"):
            fit_context(self.system, self.user, (), [], (), 10)


class SessionTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.workspace = folder / "project"
        self.workspace.mkdir()
        self.state = folder / "state"
        self.enterContext(patch.dict(os.environ, {"XDG_STATE_HOME": str(self.state)}))

    def test_round_trip_is_workspace_scoped_and_omits_thinking(self):
        user = Prompt("user", "Read the file")
        call = ToolCall("first", "read_file", {"path": "main.py"})
        result = ToolResult("first", "read_file", "hello")
        with open_session(self.workspace, "demo") as session:
            session.append((user, Reply("", (call,), "private reasoning"), result, Reply("Read it")))
        with open_session(self.workspace, "demo") as session:
            self.assertEqual(session.recent_turns(5000), ((user, Reply("", (call,)), result, Reply("Read it")),))
        with open_session(self.workspace.parent, "demo") as session:
            self.assertEqual(session.recent_turns(5000), ())
        for database in self.state.rglob("*.sqlite3"):
            self.assertEqual(database.stat().st_mode & 0o777, 0o600)

    def test_same_session_cannot_run_concurrently_and_failed_turn_rolls_back(self):
        with open_session(self.workspace, "demo") as session:
            session.append((Prompt("user", "First"), Reply("Confirmed")))
            with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                with open_session(self.workspace, "demo"):
                    self.fail("A second writer acquired the same session")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with open_session(self.workspace, "demo") as session:
                session.append((Prompt("user", "Second"), Reply("Temporary")))
                raise RuntimeError("interrupted")
        with open_session(self.workspace, "demo") as session:
            self.assertEqual(session.recent_turns(5000), ((Prompt("user", "First"), Reply("Confirmed")),))
