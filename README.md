# My Coding Agent

A Python terminal agent that uses local Ollama to inspect a workspace and propose file edits. It can list directories, search and read text files, inspect Git changes, and edit existing files with approval. Use the interactive chat for follow-up requests or pass `--prompt` for one task.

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

In an interactive terminal, the agent shows a diff and waits for `y` or `yes` before editing. Other responses and noninteractive input decline the edit. Use `--help` for limits and model options. The default budget is 12 model responses, 24 tool calls, and 180 seconds per task. The time budget is checked between actions and sets the Ollama request timeout. A pending approval can wait for input.

## Interactive chat

Start Ollama and launch the CLI without `--prompt` from a terminal.

```bash
PYTHONPATH=src .venv/bin/python -m myagent.cli
```

Replies stream as they arrive. Tool requests are handled after Ollama finishes sending the response. Press Ctrl-C while a request is running to cancel it and return to the prompt. Edits already approved and applied remain on disk. Add `--stream` to enable streaming with `--prompt`.

The default `qwen3:4b` model runs with thinking disabled to reduce latency for everyday edits. Use `--think` to enable it for harder tasks. For a long task, `--timeout` sets the time limit across all model and tool calls.

| Command | Action |
| --- | --- |
| `/help` | List chat commands |
| `/models` | List models available in the local Ollama installation |
| `/model` | Show the current model |
| `/model NAME` | Select an installed model and keep the conversation |
| `/exit` | Leave the terminal chat |

For a live check, start a chat, ask the model to remember a short alias, then ask for it at the next prompt. Try `/models` and switch to an installed tool-capable model with `/model NAME`. Start a longer response and press Ctrl-C to verify that the next prompt still accepts a request.

The workspace file tools accept relative paths and exclude `.git`, symbolic links, and multiply linked files. They operate on UTF-8 text files up to 64 KiB. Code search reports path, line number, and excerpt for case-sensitive literal matches. It skips `.git`, `.venv`, `node_modules`, and `__pycache__` during recursive traversal and reports when results are truncated.

Ask for Git status or a staged or unstaged diff when the selected workspace is a repository root with a `.git` directory. These tools use read-only Git commands and require a repository configuration without external filters. Undo applies only to edits made during the current task, asks for approval again, and checks that the file still matches the result of the agent's edit.

## Sessions and project instructions

Use the same session name and workspace to continue a conversation across separate runs.

```bash
PYTHONPATH=src .venv/bin/python -m myagent.cli . --session demo -p 'Remember the project alias Pinecone.'
PYTHONPATH=src .venv/bin/python -m myagent.cli . --session demo -p 'What alias did I give this project?'
```

Each completed task in a named session is saved locally in a SQLite database under `~/.local/state/myagent/`, or `$XDG_STATE_HOME/myagent/` when set. A saved conversation can contain prompts, file excerpts, command output, tool calls and results, and final answers. Without `--session`, the interactive CLI keeps up to 32 completed turns in memory until you exit. Undo applies to edits made since the current CLI run started.

Place an `AGENTS.md` file at the workspace root to give the agent project conventions, such as test commands or style rules. The CLI reads it on each run. File and command approvals still apply.

The CLI uses a 12,000-byte estimate for the input context by default. It keeps the current prompt and project instructions, retains recent messages in order, and shortens oversized tool output while keeping call and result pairs together. Older saved turns can be reduced to their prompt and final answer for the current model request. The SQLite history retains the original completed turns. Adjust the estimate with `--context-bytes` for a different model context size.

## Sandboxed commands on macOS

Check isolation before using the command tool. This check runs without Ollama.

```bash
PYTHONPATH=src .venv/bin/python -m myagent.cli . --check-sandbox
```

The tool previews the executable and arguments and asks for approval. It repeats the isolation check before execution and stops if verification fails. Commands can read the workspace and write to a private temporary directory. Workspace writes, network access, and child processes are blocked. Output is capped at 16,000 bytes and execution at 20 seconds. Commands that require write access in the project or launch subprocesses will fail. For a first test, ask the agent to use `run_command` to run `/bin/echo sandbox-command-ok`.

## How it works

- `core/types.py` defines shared prompts, assistant replies, calls, and results. The controller matches each tool result to its call ID.
- `core/agent.py` owns the request loop and execution limits. `core/executor.py` registers functions, publishes their argument schemas, and validates each request before it runs.
- `tools/files.py` owns workspace path checks and approval-gated writes. It checks for changes during approval before replacing a file.
- `providers/ollama.py` translates the shared messages into Ollama's native `/api/chat` format. Ollama tool results use tool names and the order of calls. The adapter supplies internal IDs for the controller.

## Verify

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests exercise the agent and workspace directly and drive both CLI modes with simulated Ollama HTTP responses. For a live edit smoke test, run the following in an interactive terminal and approve the diff.

```bash
fixture=$(mktemp -d)
printf 'DEBUG = True\n' > "$fixture/settings.py"
PYTHONPATH=src python -m myagent.cli "$fixture" --model qwen3:4b \
  --prompt 'Read settings.py, then use edit_file to change DEBUG = True to DEBUG = False.'
cat "$fixture/settings.py"
```

The fixture should end with `DEBUG = False`.
