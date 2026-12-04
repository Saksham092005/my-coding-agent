import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from myagent.cli import main
from myagent.providers.base import ProviderError
from myagent.providers.ollama import OllamaProvider


def event(*, done=False, **fields):
    return {"done": done, "message": {"role": "assistant", **fields}}


def stream(*events):
    return io.BytesIO(b"".join(json.dumps(chunk).encode() + b"\n" for chunk in events))


def model_list(*names):
    return io.BytesIO(json.dumps({"models": [{"name": name} for name in names]}).encode())


class InteractiveTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_interactive_chat_switches_model_and_keeps_history(self):
        prompts = ["/models", "Remember Pinecone", "/model missing", "/model other:4b", "Recall alias", "/exit"]
        available = ("qwen3:4b", "other:4b")
        replies = [model_list(*available), stream(event(content="Remembered."), {"done": True}),
                   model_list(*available), model_list(*available), stream(event(done=True, content="Pinecone"))]
        with (patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=prompts),
              patch("myagent.providers.ollama.request.urlopen", side_effect=replies) as http,
              redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as errors):
            self.assertEqual(main([str(self.root)]), 0)
        requests = [call.args[0] for call in http.call_args_list]
        first, second = [json.loads(req.data) for req in requests if req.data is not None]
        self.assertEqual(requests[0].full_url, "http://127.0.0.1:11434/api/tags")
        self.assertEqual(first["model"], "qwen3:4b")
        self.assertEqual(second["model"], "other:4b")
        self.assertTrue(first["stream"])
        self.assertIs(first["think"], False)
        self.assertNotIn("think", second)
        self.assertEqual([message["content"] for message in second["messages"][1:]],
                         ["Remember Pinecone", "Remembered.", "Recall alias"])
        self.assertIn("Model: other:4b", output.getvalue())
        self.assertIn("Pinecone\n", output.getvalue())
        self.assertIn("'missing' is not installed", errors.getvalue())

    def test_cancelled_stream_closes_response_and_keeps_named_session_usable(self):
        partial = stream(event(content="Partial"))
        readline = partial.readline
        with (patch.object(partial, "readline", side_effect=[readline(), KeyboardInterrupt()]),
              patch.dict(os.environ, {"XDG_STATE_HOME": str(self.root / "state")}),
              patch("sys.stdin.isatty", return_value=True),
              patch("builtins.input", side_effect=["First", "Cancel this", "Third", "/exit"]),
              patch("myagent.providers.ollama.request.urlopen", side_effect=[
                  stream(event(done=True, content="Completed")), partial, stream(event(done=True, content="Replied")),
              ]) as http, redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as errors):
            self.assertEqual(main([str(self.root), "--session", "demo"]), 0)
        self.assertTrue(partial.closed)
        self.assertIn("Partial\n", output.getvalue())
        self.assertIn("Request cancelled", errors.getvalue())
        last = json.loads(http.call_args.args[0].data)
        self.assertEqual([entry["content"] for entry in last["messages"][1:]], ["First", "Completed", "Third"])

    def test_streamed_tool_waits_for_completion_before_requesting_approval(self):
        target = self.root / "settings.py"
        target.write_text("DEBUG = True\n")
        call = {"function": {"name": "edit_file", "arguments": {
            "path": "settings.py", "old_text": "True", "new_text": "False",
        }}}
        preamble = event(content="Proposing an edit.", thinking="Keep this with the tool call.")
        action = event(tool_calls=[call])
        with (patch("sys.stdin.isatty", return_value=True), patch("builtins.input") as approval,
              patch("myagent.providers.ollama.request.urlopen", return_value=stream(preamble, action)),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            status = main([str(self.root), "--stream", "-p", "Disable debug"])
        self.assertEqual(status, 1)
        approval.assert_not_called()
        self.assertEqual(target.read_text(), "DEBUG = True\n")

        with (patch("sys.stdin.isatty", return_value=True), patch("builtins.input", return_value="y"),
              patch("myagent.providers.ollama.request.urlopen", side_effect=[
                  stream(preamble, action, {"done": True}),
                  stream(event(content="Edit "), event(done=True, content="complete.")),
              ]) as http, redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO())):
            self.assertEqual(main([str(self.root), "--stream", "-p", "Disable debug"]), 0)
        self.assertEqual(target.read_text(), "DEBUG = False\n")
        self.assertEqual(output.getvalue(), "Proposing an edit.\nEdit complete.\n")
        followup = json.loads(http.call_args.args[0].data)["messages"]
        self.assertEqual(followup[-2]["thinking"], "Keep this with the tool call.")
        self.assertEqual(followup[-1]["tool_name"], "edit_file")

    def test_fragments_are_visible_before_the_final_event_and_errors_stop_stream(self):
        partial = stream(event(content="First"), {"error": "Model unloaded"})
        readline = partial.readline
        visible = []

        def read(limit):
            if partial.tell():
                self.assertEqual(visible, ["First"])
            return readline(limit)

        with (patch.object(partial, "readline", side_effect=read),
              patch("myagent.providers.ollama.request.urlopen", return_value=partial),
              self.assertRaisesRegex(ProviderError, "Model unloaded")):
            OllamaProvider("test").chat((), (), timeout=2, on_text=visible.append)
        self.assertTrue(partial.closed)

    def test_think_flag_overrides_qwen_default(self):
        with (patch("myagent.providers.ollama.request.urlopen",
                    return_value=stream(event(done=True, content="Done"))) as http,
              redirect_stdout(io.StringIO())):
            self.assertEqual(main([str(self.root), "--stream", "--think", "-p", "Test"]), 0)
        self.assertIs(json.loads(http.call_args.args[0].data)["think"], True)
