import json
import os
from functools import partial
from pathlib import PurePath

from myagent.core.executor import Tool, ToolError, ToolRegistry
from myagent.tools.files import DIRECTORY_FLAGS, Workspace

MAX_FILES = 1_000
MAX_DIRECTORIES = 100
MAX_MATCHES = 30
EXCLUDED_DIRECTORIES = {".git", ".venv", "node_modules", "__pycache__"}


def register_search(tools: ToolRegistry, workspace: Workspace) -> None:
    tools.register(Tool("search_code", "Search workspace text files for exact text.",
                        {"path": "Relative directory path. Use '.' for the workspace root.",
                         "query": "Case-sensitive literal search text."}, partial(search_code, workspace)))


def search_code(workspace: Workspace, path: str, query: str) -> str:
    if not query or any(character in query for character in "\r\n"):
        raise ToolError("Provide a nonempty, single-line literal search string.")
    try:
        with workspace._parent(path) as (parent, name):
            directory = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
            try:
                matches, truncated = _search_directory(workspace, directory, path, query)
            finally:
                os.close(directory)
    except (OSError, RecursionError) as error:
        raise ToolError(f"Cannot search {path!r}: {error}") from error
    return json.dumps({"matches": matches, "truncated": truncated})


def _search_directory(workspace: Workspace, directory: int, path: str, query: str):
    matches = []
    scanned = 0
    for index, (folder, dirs, files, fd) in enumerate(os.fwalk(".", dir_fd=directory)):
        if index >= MAX_DIRECTORIES:
            return matches, True
        dirs[:] = sorted(set(dirs) - EXCLUDED_DIRECTORIES)
        for name in sorted(files):
            if scanned >= MAX_FILES:
                return matches, True
            scanned += 1
            try:
                data, _ = workspace._read(fd, name)
                source = data.decode("utf-8")
            except (OSError, ToolError, UnicodeError):
                continue
            for number, line in enumerate(source.splitlines(), 1):
                offset = line.find(query)
                if offset < 0:
                    continue
                if len(matches) == MAX_MATCHES:
                    return matches, True
                start = max(0, offset - 40)
                matches.append({"path": str(PurePath(path) / folder / name), "line": number,
                                "text": line[start:start + 160]})
    return matches, False
