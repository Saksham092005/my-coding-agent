import argparse
import sqlite3
import sys
from contextlib import nullcontext
from pathlib import Path

from myagent.core.agent import Agent, AgentLimit
from myagent.core.context import DEFAULT_CONTEXT_BYTES, ContextLimit
from myagent.core.executor import ToolError
from myagent.core.session import open_session
from myagent.providers.base import ProviderError
from myagent.providers.ollama import OllamaProvider
from myagent.tools.files import Workspace, workspace_tools
from myagent.tools.git import register_git
from myagent.tools.search import register_search
from myagent.tools.terminal import CommandSandbox, register_terminal


def terminal_text(value: str) -> str:
    return "".join(char if char.isprintable() or char in "\n\t" else ascii(char)[1:-1]
                   for char in value)


def approve(prompt: str, detail: str) -> bool:
    if not sys.stdin.isatty():
        print("Approval requires an interactive terminal.", file=sys.stderr)
        return False
    print(f"\n{terminal_text(detail)}", file=sys.stderr)
    print(f"{prompt} [y/N] ", end="", flush=True, file=sys.stderr)
    try:
        return input().strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def approve_edit(path: str, diff: str) -> bool:
    return approve("Apply this edit?", f"Proposed edit to {path!r}\n{diff}")


def approve_command(command: str) -> bool:
    return approve("Run this sandboxed command?", f"Command in read-only workspace\n{command}")


def project_instructions(workspace: Workspace) -> str:
    try:
        return workspace.read_file("AGENTS.md").strip()
    except ToolError as error:
        if isinstance(error.__cause__, FileNotFoundError):
            return ""
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and edit a workspace with Ollama.")
    parser.add_argument("workspace", nargs="?", type=Path, default=Path("."))
    parser.add_argument("-p", "--prompt", help="Task to run. Omit to enter it interactively.")
    parser.add_argument("--model", default="qwen3:4b", help="An installed Ollama model with tool support.")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=180, help="Request time budget in seconds.")
    parser.add_argument("--session", help="Start or resume a named local session for this workspace.")
    parser.add_argument("--context-bytes", type=int, default=DEFAULT_CONTEXT_BYTES,
                        help="Estimated context budget in serialized bytes.")
    parser.add_argument("--check-sandbox", action="store_true", help="Verify command isolation without Ollama.")
    args = parser.parse_args(argv)
    try:
        workspace = Workspace(args.workspace, approve_edit)
        sandbox = CommandSandbox(workspace.root, approve_command)
        if args.check_sandbox:
            print(sandbox.check())
            return 0
        tools = workspace_tools(workspace)
        register_search(tools, workspace)
        register_git(tools, workspace.root)
        register_terminal(tools, sandbox)
        agent = Agent(OllamaProvider(args.model), tools,
                      max_turns=args.max_turns, max_tool_calls=args.max_tool_calls, timeout=args.timeout,
                      context_bytes=args.context_bytes)
        prompt = input("Task: ") if args.prompt is None else args.prompt
        if not prompt.strip():
            raise ValueError("Enter a task to run.")
        instructions = project_instructions(workspace)
        storage = open_session(workspace.root, args.session) if args.session is not None else nullcontext()
        with storage as session:
            history = session.recent_turns(args.context_bytes) if session is not None else ()
            result = agent.run(prompt, history=history, instructions=instructions,
                               save_turn=session.append if session is not None else None)
        print(terminal_text(result))
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (AgentLimit, ContextLimit, EOFError, OSError, ProviderError, ToolError, ValueError, sqlite3.Error) as exc:
        print(f"Error: {terminal_text(str(exc) or 'No task was provided.')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
