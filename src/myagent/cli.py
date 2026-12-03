import argparse
import sys
from pathlib import Path

from myagent.core.agent import Agent, AgentLimit
from myagent.providers.base import ProviderError
from myagent.providers.ollama import OllamaProvider
from myagent.tools.files import Workspace, workspace_tools
from myagent.tools.git import register_git
from myagent.tools.search import register_search


def terminal_text(value: str) -> str:
    return "".join(char if char.isprintable() or char in "\n\t" else ascii(char)[1:-1]
                   for char in value)


def approve_edit(path: str, diff: str) -> bool:
    if not sys.stdin.isatty():
        print("Edit declined because approval requires an interactive terminal.", file=sys.stderr)
        return False
    print(f"\nProposed edit to {terminal_text(repr(path))}\n{terminal_text(diff)}", file=sys.stderr)
    print("Apply this edit? [y/N] ", end="", flush=True, file=sys.stderr)
    try:
        return input().strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and edit a workspace with Ollama.")
    parser.add_argument("workspace", nargs="?", type=Path, default=Path("."))
    parser.add_argument("-p", "--prompt", help="Task to run. Omit to enter it interactively.")
    parser.add_argument("--model", default="qwen3:4b", help="An installed Ollama model with tool support.")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-tool-calls", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=180, help="Request time budget in seconds.")
    args = parser.parse_args(argv)
    try:
        workspace = Workspace(args.workspace, approve_edit)
        tools = workspace_tools(workspace)
        register_search(tools, workspace)
        register_git(tools, workspace.root)
        agent = Agent(OllamaProvider(args.model), tools,
                      max_turns=args.max_turns, max_tool_calls=args.max_tool_calls, timeout=args.timeout)
        prompt = input("Task: ") if args.prompt is None else args.prompt
        if not prompt.strip():
            raise ValueError("Enter a task to run.")
        print(terminal_text(agent.run(prompt)))
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (AgentLimit, EOFError, OSError, ProviderError, ValueError) as exc:
        print(f"Error: {terminal_text(str(exc) or 'No task was provided.')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
