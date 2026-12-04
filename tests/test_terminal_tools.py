import signal
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from myagent.cli import main
from myagent.core.executor import ToolError
from myagent.tools.terminal import MAX_OUTPUT_BYTES, CommandSandbox


class CommandSandboxTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.approve = Mock(return_value=True)
        self.sandbox = CommandSandbox(self.root, self.approve)

    def test_command_requires_approval(self):
        self.approve.return_value = False
        with (patch.object(self.sandbox, "available", return_value=True),
              patch.object(self.sandbox, "_run") as run,
              self.assertRaisesRegex(ToolError, "declined")):
            self.sandbox.run('/bin/echo "two words"')
        run.assert_not_called()
        self.approve.assert_called_once_with("/bin/echo 'two words'")

    def test_failed_probe_never_launches_command(self):
        with (patch.object(self.sandbox, "available", return_value=True),
              patch.object(self.sandbox, "_verify", side_effect=ToolError("verification failed")),
              patch.object(self.sandbox, "_invoke") as invoke,
              self.assertRaisesRegex(ToolError, "verification failed")):
            self.sandbox.run("/bin/echo hello")
        invoke.assert_not_called()

    def test_command_runs_after_probe_and_reports_exit_status(self):
        with (patch.object(self.sandbox, "available", return_value=True),
              patch.object(self.sandbox, "_verify"),
              patch.object(self.sandbox, "_invoke", return_value=(7, "failure")) as invoke,
              self.assertRaisesRegex(ToolError, "status 7")):
            self.sandbox.run('/bin/echo "two words"')
        self.assertEqual(invoke.call_args.args[0], ["/bin/echo", "two words"])

    def test_profile_admits_python_image_without_allowing_workspace_writes(self):
        scratch = self.root / "scratch"
        lines = self.sandbox._profile(scratch).splitlines()
        image_rule = next(line for line in lines if line.startswith("(allow file-read* file-map-executable "))
        self.assertIn(str(Path(sys.base_prefix).resolve()), image_rule)
        self.assertIn(str(self.root), image_rule)
        self.assertIn("file-test-existence", image_rule)
        self.assertIn('(literal "/")', self.sandbox._profile(scratch))
        self.assertNotIn('(subpath "/")', self.sandbox._profile(scratch))
        metadata_rule = next(line for line in lines if line.startswith("(allow file-read-metadata "))
        for path in (Path(sys.base_prefix), Path(sys.executable).resolve().parent):
            self.assertIn(f'(path-ancestors "{path}")', metadata_rule)
        self.assertEqual([line for line in lines if "file-write*" in line],
                         [f'(allow file-read* file-write* (subpath "{scratch}"))'])

    def test_probe_failure_reports_status_even_without_output(self):
        with (patch("myagent.tools.terminal.socket.socket"),
              patch.object(self.sandbox, "_invoke", return_value=(-signal.SIGKILL, "")),
              self.assertRaisesRegex(ToolError, r"terminated by SIGKILL.*\nPython produced no")):
            self.sandbox._verify(self.root, self.root / "scratch")

    def test_probe_accepts_progress_only_with_success_marker(self):
        scratch = self.root / "scratch"
        scratch.mkdir()
        (scratch / "inside").touch()
        with (patch("myagent.tools.terminal.socket.socket"),
              patch.object(self.sandbox, "_invoke", return_value=(0, "Checking workspace reads\nSandbox verified\n"))):
            self.sandbox._verify(self.root, scratch)
        self.assertFalse((scratch / "inside").exists())

    def test_runner_stops_on_timeout_and_output_limit(self):
        # Exercise process handling independently of the OS sandbox. Only these test commands run.
        def launch(arguments, **kwargs):
            return real_popen(arguments[3:], **kwargs)

        from subprocess import Popen as real_popen

        with patch("myagent.tools.terminal.subprocess.Popen", side_effect=launch):
            with self.assertRaisesRegex(ToolError, "timed out"):
                self.sandbox._invoke([sys.executable, "-c", "import time; time.sleep(3)"], self.root, 0.1)
            with self.assertRaisesRegex(ToolError, "output limit"):
                self.sandbox._invoke([sys.executable, "-c", f"print('x' * {MAX_OUTPUT_BYTES})"], self.root, 3)

    def test_cli_checks_sandbox_without_ollama(self):
        with (patch("myagent.cli.CommandSandbox.check", return_value="Sandbox verified.") as check,
              patch("myagent.cli.OllamaProvider") as provider,
              patch("sys.stdout", new_callable=StringIO) as output):
            self.assertEqual(main([str(self.root), "--check-sandbox"]), 0)
        check.assert_called_once_with()
        provider.assert_not_called()
        self.assertIn("Sandbox verified", output.getvalue())
