import argparse
import sqlite3
import sys
from collections import deque
from contextlib import nullcontext
from pathlib import Path

from myagent.core.agent import Agent, AgentLimit
from myagent.core.context import DEFAULT_CONTEXT_BYTES, ContextLimit
from myagent.core.executor import ToolError
from myagent.core.session import Turn, open_session
from myagent.providers.base import ProviderError
from myagent.providers.ollama import OllamaProvider
from myagent.tools.files import Workspace, workspace_tools
from myagent.tools.git import register_git
from myagent.tools.search import register_search
from myagent.tools.terminal import CommandSandbox, register_terminal

TASK_ERRORS = (AgentLimit, ContextLimit, EOFError, OSError, ProviderError, ToolError, ValueError, sqlite3.Error)
CHAT_HELP = "/help  /models  /model [name]  /exit"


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


def run_task(
    agent: Agent, workspace: Workspace, prompt: str, name: str | None, memory: deque[Turn], *, stream: bool,
) -> None:
    if not prompt.strip():
        raise ValueError("Enter a task to run.")
    at_line_start = True

    def display(text: str) -> None:
        nonlocal at_line_start
        at_line_start = text.endswith("\n")
        print(terminal_text(text), end="", flush=True)

    instructions = project_instructions(workspace)
    storage = open_session(workspace.root, name) if name is not None else nullcontext()
    try:
        with storage as session:
            history = session.recent_turns(agent.context_bytes) if session is not None else tuple(memory)
            result = agent.run(prompt, history=history, instructions=instructions,
                               save_turn=session.append if session is not None else memory.append,
                               on_text=display if stream else None)
    finally:
        if stream and not at_line_start:
            print(flush=True)
    if not stream:
        print(terminal_text(result))


def interactive_chat(agent: Agent, provider: OllamaProvider, workspace: Workspace, name: str | None) -> int:
    # Keep in-memory sessions bounded. Named sessions retain all completed turns on disk.
    memory: deque[Turn] = deque(maxlen=32)
    print(f"Interactive chat with {terminal_text(provider.model)}. Type /help for commands.")
    while True:
        try:
            prompt = input(f"{terminal_text(provider.model)}> ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            continue
        if not prompt:
            continue
        if prompt == "/exit":
            return 0
        try:
            if prompt.startswith("/"):
                command, *arguments = prompt.split(maxsplit=1)
                if command == "/help" and not arguments:
                    print(CHAT_HELP)
                elif command == "/models" and not arguments:
                    models = provider.installed_models()
                    print(terminal_text("\n".join(models)) if models else "No installed Ollama models.")
                elif command == "/model":
                    if arguments:
                        model = arguments[0]
                        if model not in provider.installed_models():
                            raise ValueError(f"Model {model!r} is not installed. Use /models to see available models.")
                        provider.model = model
                    print(f"Model: {terminal_text(provider.model)}")
                else:
                    raise ValueError("Unknown command. Type /help for commands.")
            else:
                run_task(agent, workspace, prompt, name, memory, stream=True)
        except KeyboardInterrupt:
            print("\nRequest cancelled.", file=sys.stderr)
        except TASK_ERRORS as exc:
            print(f"Error: {terminal_text(str(exc) or 'No task was provided.')}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and edit a workspace with Ollama.")
    parser.add_argument("workspace", nargs="?", type=Path, default=Path("."))
    parser.add_argument("-p", "--prompt", help="Run one task. Omit in a terminal to start an interactive chat.")
    parser.add_argument("--stream", action="store_true", help="Stream one-shot responses as they arrive.")
    parser.add_argument("--model", default="qwen3:4b", help="An installed Ollama model with tool support.")
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=None,
                        help="Override thinking mode. Off by default for qwen3:4b.")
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
        provider = OllamaProvider(args.model, think=args.think)
        agent = Agent(provider, tools,
                      max_turns=args.max_turns, max_tool_calls=args.max_tool_calls, timeout=args.timeout,
                      context_bytes=args.context_bytes)
        if args.prompt is None and sys.stdin.isatty():
            return interactive_chat(agent, provider, workspace, args.session)
        prompt = input("Task: ") if args.prompt is None else args.prompt
        run_task(agent, workspace, prompt, args.session, deque(), stream=args.stream)
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except TASK_ERRORS as exc:
        print(f"Error: {terminal_text(str(exc) or 'No task was provided.')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
