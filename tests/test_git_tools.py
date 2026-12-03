import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from myagent.core.executor import ToolError, ToolRegistry
from myagent.tools.git import GIT_ENV, git_diff, git_status, register_git


@unittest.skipUnless(shutil.which("git"), "Git is required")
class GitToolsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def git(self, *arguments):
        return subprocess.run(["git", *arguments], cwd=self.root, env=GIT_ENV, check=True,
                              capture_output=True)

    def test_status_and_both_diff_scopes_in_empty_repo(self):
        self.git("init", "-q")
        fixture = self.root / "settings.py"
        fixture.write_text("DEBUG = True\n")
        self.assertIn("?? settings.py", git_status(self.root))
        self.git("add", "settings.py")
        fixture.write_text("DEBUG = False\n")
        self.assertIn("AM settings.py", git_status(self.root))
        self.assertIn("+DEBUG = True", git_diff(self.root, "staged"))
        self.assertIn("+DEBUG = False", git_diff(self.root, "unstaged"))
        with self.assertRaisesRegex(ToolError, "Choose"):
            git_diff(self.root, "--output=unexpected.txt")
        self.assertFalse((self.root / "unexpected.txt").exists())

    def test_git_tools_only_register_at_repository_root(self):
        tools = ToolRegistry()
        register_git(tools, self.root)
        self.assertFalse(tools.specs())
        self.git("init", "-q")
        register_git(tools, self.root)
        self.assertEqual([tool.name for tool in tools.specs()], ["git_status", "git_diff"])

    def test_repository_configured_filter_is_refused(self):
        self.git("init", "-q")
        self.git("config", "filter.custom.clean", "touch should-not-run")
        with self.assertRaisesRegex(ToolError, "external filters"):
            git_status(self.root)
        self.assertFalse((self.root / "should-not-run").exists())
