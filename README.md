# My Coding Agent

A Python terminal agent that uses local Ollama to inspect a workspace and propose file edits. Each invocation runs one task and can list directories, search and read text files, inspect Git changes, and edit existing files with approval.

## Run locally

Use Python 3.11 or newer on macOS or Linux. Start Ollama locally and make sure a model with tool-calling support is installed. The default is `qwen3:4b`. Run `ollama pull qwen3:4b` if you want that model and it is missing.

```bash
python3 -m venv .venv
source .venv/bin/activate
PYTHONPATH=src python -m myagent.cli . --prompt 'List this project and explain its structure.'
```

For a `myagent` command, install the project into the virtual environment with `python -m pip install -e .`. This can download the packaging backend. The agent itself uses only the Python standard library.

```bash
myagent . --model qwen3:4b --prompt 'Read settings.py and change DEBUG = True to DEBUG = False.'
```

Omit `--prompt` to enter one task interactively. In an interactive terminal, the agent shows a diff and waits for `y` or `yes` before editing. Other responses and noninteractive input decline the edit. Use `--help` for the limits and model options. The default budget is 12 model responses, 24 tool calls, and 180 seconds per task. The time budget is checked between actions and sets the Ollama request timeout. A pending approval can wait for input. Press Ctrl-C to cancel.

The workspace file tools accept relative paths and exclude `.git`, symbolic links, and multiply linked files. They operate on UTF-8 text files up to 64 KiB. Code search reports path, line number, and excerpt for case-sensitive literal matches. It skips `.git`, `.venv`, `node_modules`, and `__pycache__` during recursive traversal and reports when results are truncated.

Ask for Git status or a staged or unstaged diff when the selected workspace is a repository root with a `.git` directory. These tools use read-only Git commands and require a repository configuration without external filters. Undo applies only to edits made during the current task, asks for approval again, and checks that the file still matches the result of the agent's edit.

## How it works

- `core/types.py` defines shared prompts, assistant replies, calls, and results. The controller matches each tool result to its call ID.
- `core/agent.py` owns the request loop and execution limits. `core/executor.py` registers functions, publishes their argument schemas, and validates each request before it runs.
- `tools/files.py` owns workspace path checks and approval-gated writes. It checks for changes during approval before replacing a file.
- `providers/ollama.py` translates the shared messages into Ollama's native `/api/chat` format. Ollama tool results use tool names and the order of calls. The adapter supplies internal IDs for the controller.

## Verify

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests exercise the agent and workspace directly and drive the CLI with simulated Ollama HTTP responses. For a live edit smoke test, run the following in an interactive terminal and approve the diff.

```bash
fixture=$(mktemp -d)
printf 'DEBUG = True\n' > "$fixture/settings.py"
PYTHONPATH=src python -m myagent.cli "$fixture" --model qwen3:4b \
  --prompt 'Read settings.py, then use edit_file to change DEBUG = True to DEBUG = False.'
cat "$fixture/settings.py"
```

The fixture should end with `DEBUG = False`.
