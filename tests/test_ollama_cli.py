import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from myagent.cli import main
from myagent.providers.base import ProviderError
from myagent.providers.ollama import OllamaProvider
from myagent.tools.terminal import CommandSandbox


def response(content="", *, calls=None, thinking="", done_reason="stop"):
    message = {"role": "assistant", "content": content, "thinking": thinking}
    if calls is not None:
        message["tool_calls"] = [{"function": {"name": name, "arguments": args}}
                                 for name, args in calls]
    return io.BytesIO(json.dumps({"done": True, "done_reason": done_reason, "message": message}).encode())


class OllamaCLITests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.root / "settings.py"
        self.target.write_text("DEBUG = True\n")

    def test_cli_reads_edits_and_returns_tool_results_to_ollama(self):
        model_responses = [
            response(calls=[("read_file", {"path": "settings.py"})], thinking="Inspect first"),
            response(calls=[("edit_file", {"path": "settings.py", "old_text": "True", "new_text": "False"})]),
            response("Updated settings.py."),
        ]
        with (patch("myagent.providers.ollama.request.urlopen", side_effect=model_responses) as http,
              patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="yes"),
              redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as errors):
            self.assertEqual(main([str(self.root), "-p", "Disable debug", "--model", "local-model"]), 0)

        self.assertEqual(self.target.read_text(), "DEBUG = False\n")
        self.assertIn("+DEBUG = False", errors.getvalue())
        self.assertIn("Updated settings.py.", output.getvalue())
        first, second, third = [json.loads(call.args[0].data) for call in http.call_args_list]
        self.assertEqual(first["model"], "local-model")
        self.assertFalse(first["stream"])
        expected = ["list_directory", "read_file", "edit_file", "undo_edit", "search_code"]
        if CommandSandbox.available():
            expected.append("run_command")
        self.assertEqual([tool["function"]["name"] for tool in first["tools"]], expected)
        self.assertEqual(http.call_args_list[0].args[0].full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(second["messages"][-2]["thinking"], "Inspect first")
        self.assertEqual(second["messages"][-1], {"role": "tool", "tool_name": "read_file",
                                                  "content": "DEBUG = True\n"})
        self.assertTrue(third["messages"][-1]["content"].startswith("Edited"))

    def test_noninteractive_write_is_denied(self):
        calls = [("edit_file", {"path": "settings.py", "old_text": "True", "new_text": "False"})]
        with (patch("myagent.providers.ollama.request.urlopen",
                    side_effect=[response(calls=calls), response("Edit declined.")]) as http,
              patch("sys.stdin.isatty", return_value=False), redirect_stdout(io.StringIO()),
              redirect_stderr(io.StringIO())):
            self.assertEqual(main([str(self.root), "-p", "Disable debug"]), 0)
        self.assertEqual(self.target.read_text(), "DEBUG = True\n")
        feedback = json.loads(http.call_args.args[0].data)["messages"][-1]
        self.assertEqual(feedback["content"], "Tool error: The user declined the edit.")

    def test_bad_and_incomplete_responses_are_provider_errors(self):
        provider = OllamaProvider("test")
        for result in (io.BytesIO(b"not JSON"), response("partial", done_reason="length")):
            with (patch("myagent.providers.ollama.request.urlopen", return_value=result),
                  self.assertRaises(ProviderError)):
                provider.chat((), (), timeout=2)

    def test_cli_reports_unavailable_ollama(self):
        with (patch("myagent.providers.ollama.request.urlopen", side_effect=URLError("connection refused")),
              redirect_stderr(io.StringIO()) as errors):
            self.assertEqual(main([str(self.root), "-p", "Read settings"]), 1)
        self.assertIn("Could not complete the Ollama request", errors.getvalue())

    def test_named_session_resumes_with_updated_project_instructions(self):
        instructions = self.root / "AGENTS.md"
        instructions.write_text("Use the original conventions.")
        replies = [response("First answer"), response("Second answer"), response("Standalone")]
        state = self.enterContext(tempfile.TemporaryDirectory())
        with (patch.dict(os.environ, {"XDG_STATE_HOME": state}),
              patch("myagent.providers.ollama.request.urlopen", side_effect=replies) as http,
              redirect_stdout(io.StringIO())):
            self.assertEqual(main([str(self.root), "--session", "demo", "-p", "First task"]), 0)
            instructions.write_text("Use the updated conventions.")
            self.assertEqual(main([str(self.root), "--session", "demo", "-p", "Continue"]), 0)
            self.assertEqual(main([str(self.root), "-p", "Start fresh"]), 0)

        first, resumed, standalone = [json.loads(call.args[0].data)["messages"] for call in http.call_args_list]
        self.assertIn("original conventions", first[0]["content"])
        self.assertIn("updated conventions", resumed[0]["content"])
        self.assertEqual([message["role"] for message in resumed], ["system", "user", "assistant", "user"])
        self.assertEqual([message["content"] for message in resumed[1:]], ["First task", "First answer", "Continue"])
        self.assertEqual([message["role"] for message in standalone], ["system", "user"])
