import os
import subprocess
from functools import partial
from pathlib import Path
from tempfile import TemporaryFile

from myagent.core.executor import Tool, ToolError, ToolRegistry

MAX_OUTPUT = 12_000
GIT_ENV = {
    "PATH": os.defpath,
    "LC_ALL": "C",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_ALLOW_PROTOCOL": "",
    "GIT_TERMINAL_PROMPT": "0",
}


def register_git(tools: ToolRegistry, root: Path) -> None:
    metadata = root / ".git"
    if not metadata.is_dir() or metadata.is_symlink():
        return
    tools.register(Tool("git_status", "Show staged, unstaged, and untracked paths in Git.",
                        {}, partial(git_status, root)))
    tools.register(Tool("git_diff", "Show the staged or unstaged Git diff for tracked files.",
                        {"scope": "Use 'staged' or 'unstaged'."}, partial(git_diff, root)))


def _git(root: Path, *arguments: str) -> tuple[int, str]:
    command = ["git", "--no-pager", "--git-dir=.git", "--work-tree=.",
               "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
               "-c", "core.untrackedCache=false", "-c", "core.attributesFile=/dev/null",
               "-c", "color.ui=false", *arguments]
    try:
        with TemporaryFile() as output, TemporaryFile() as errors:
            result = subprocess.run(command, cwd=root, stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=errors, env=GIT_ENV, timeout=5, check=False)
            stream = errors if result.returncode else output
            stream.seek(0)
            data = stream.read(MAX_OUTPUT + 1)
    except subprocess.TimeoutExpired as error:
        raise ToolError("Git inspection timed out.") from error
    except OSError as error:
        raise ToolError(f"Cannot run Git: {error}") from error
    text = data[:MAX_OUTPUT].decode("utf-8", errors="replace")
    if len(data) > MAX_OUTPUT:
        text += "\n[Git output truncated]"
    return result.returncode, text


def _inspect(root: Path, *arguments: str) -> str:
    metadata = root / ".git"
    if not metadata.is_dir() or metadata.is_symlink():
        raise ToolError("Select the root of a Git repository with a local .git directory.")
    # Git can run configured clean and process filters even during read-only inspection.
    code, _ = _git(root, "config", "--includes", "--name-only", "--get-regexp", r"^filter\..*\.(clean|process|smudge)$")
    if code != 1:
        raise ToolError("Git inspection requires readable configuration without external filters.")
    code, text = _git(root, *arguments)
    if code:
        raise ToolError(text.strip() or f"Git exited with status {code}.")
    return text


def git_status(root: Path) -> str:
    return _inspect(root, "status", "--porcelain=v1", "--untracked-files=normal",
                    "--ignore-submodules=all", "--") or "The working tree is clean."


def git_diff(root: Path, scope: str) -> str:
    if scope not in {"staged", "unstaged"}:
        raise ToolError("Choose 'staged' or 'unstaged'.")
    options = ("--cached",) if scope == "staged" else ()
    return _inspect(root, "diff", "--no-ext-diff", "--no-textconv", "--ignore-submodules=all",
                    *options, "--") or f"No {scope} changes to tracked files."
