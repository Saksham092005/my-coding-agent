import json
import os
import stat
from collections.abc import Callable
from contextlib import contextmanager
from difflib import unified_diff
from itertools import islice
from pathlib import Path, PurePath
from uuid import uuid4

from myagent.core.executor import Tool, ToolError, ToolRegistry

MAX_FILE_BYTES = 64 * 1024
MAX_DIRECTORY_ENTRIES = 200
Approval = Callable[[str, str], bool]
DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class Workspace:
    def __init__(self, root: Path, approve: Approval):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("The workspace must be a directory.")
        self.approve = approve
        self._edits: dict[str, list[tuple[bytes, bytes]]] = {}

    @contextmanager
    def _parent(self, path: str):
        parts = PurePath(path).parts
        if (not path or PurePath(path).is_absolute() or ".." in parts
                or ".git" in parts or "\x00" in path):
            raise ToolError("Use a relative workspace path without parent traversal or .git.")
        fd = os.open(self.root, DIRECTORY_FLAGS)
        try:
            for part in parts[:-1]:
                child = os.open(part, DIRECTORY_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd, parts[-1] if parts else "."
        finally:
            os.close(fd)

    def list_directory(self, path: str) -> str:
        try:
            with self._parent(path) as (parent, name):
                folder = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
                try:
                    with os.scandir(folder) as entries:
                        visible = (entry for entry in entries if entry.name != ".git")
                        items = sorted(
                            (entry.name + "/" if entry.is_dir(follow_symlinks=False) else entry.name)
                            for entry in islice(visible, MAX_DIRECTORY_ENTRIES + 1)
                        )
                finally:
                    os.close(folder)
        except OSError as error:
            raise ToolError(f"Cannot list {path!r}: {error.strerror}") from error
        return json.dumps({"entries": items[:MAX_DIRECTORY_ENTRIES],
                           "truncated": len(items) > MAX_DIRECTORY_ENTRIES})

    @staticmethod
    def _read(parent: int, name: str) -> tuple[bytes, os.stat_result]:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ToolError("Only regular files with one hard link are supported.")
            data = file.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES or b"\0" in data:
                raise ToolError("Only UTF-8 text files up to 64 KiB are supported.")
            return data, info

    def read_file(self, path: str) -> str:
        try:
            with self._parent(path) as (parent, name):
                data, _ = self._read(parent, name)
            return data.decode("utf-8")
        except (OSError, UnicodeError) as error:
            raise ToolError(f"Cannot read {path!r}: {getattr(error, 'strerror', str(error))}") from error

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        if not old_text or old_text == new_text:
            raise ToolError("Provide nonempty old text and a different replacement.")
        try:
            with self._parent(path) as (parent, name):
                original, info = self._read(parent, name)
            text = original.decode("utf-8")
            first = text.find(old_text)
            if first < 0 or text.find(old_text, first + 1) >= 0:
                raise ToolError("The old text must appear exactly once in the file.")
            edited = text[:first] + new_text + text[first + len(old_text):]
            encoded = edited.encode("utf-8")
            if len(encoded) > MAX_FILE_BYTES or b"\0" in encoded:
                raise ToolError("The updated file must be UTF-8 text up to 64 KiB.")
            self._approve_replace(path, original, encoded, info)
        except (OSError, UnicodeError) as error:
            raise ToolError(f"Cannot edit {path!r}: {getattr(error, 'strerror', str(error))}") from error
        self._edits.setdefault(str(PurePath(path)), []).append((original, encoded))
        return f"Edited {path!r}."

    def undo_edit(self, path: str) -> str:
        key = str(PurePath(path))
        edits = self._edits.get(key)
        if not edits:
            raise ToolError("There are no edits from this session to undo for that file.")
        original, edited = edits[-1]
        try:
            with self._parent(path) as (parent, name):
                current, info = self._read(parent, name)
            if current != edited:
                raise ToolError("The file has changed since the agent edit. Undo was refused.")
            self._approve_replace(path, edited, original, info)
        except OSError as error:
            raise ToolError(f"Cannot undo the edit to {path!r}: {error.strerror}") from error
        edits.pop()
        if not edits:
            del self._edits[key]
        return f"Undid the last agent edit to {path!r}."

    def _approve_replace(self, path: str, original: bytes, edited: bytes, info: os.stat_result) -> None:
        diff = "\n".join(unified_diff(
            original.decode("utf-8").split("\n"), edited.decode("utf-8").split("\n"),
            f"a/{path}", f"b/{path}", lineterm="",
        ))
        if not self.approve(path, diff):
            raise ToolError("The user declined the edit.")
        with self._parent(path) as (parent, name):
            current, current_info = self._read(parent, name)
            if (current != original or not os.path.samestat(current_info, info)
                    or current_info.st_ctime_ns != info.st_ctime_ns):
                raise ToolError("The file changed during approval. Read it again before editing.")
            self._replace(parent, name, edited, stat.S_IMODE(info.st_mode) & 0o777)

    @staticmethod
    def _replace(parent: int, name: str, data: bytes, mode: int) -> None:
        temporary = f".myagent-{uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(temporary, flags, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
                file.flush()
                os.fchmod(file.fileno(), mode)
            os.replace(temporary, name, src_dir_fd=parent, dst_dir_fd=parent)
        except BaseException:
            try:
                os.unlink(temporary, dir_fd=parent)
            except FileNotFoundError:
                pass
            raise


def workspace_tools(workspace: Workspace) -> ToolRegistry:
    tools = ToolRegistry()
    tools.register(Tool("list_directory", "List a workspace directory.",
                        {"path": "Relative directory path. Use '.' for the workspace root."},
                        workspace.list_directory))
    tools.register(Tool("read_file", "Read a UTF-8 workspace file.",
                        {"path": "Relative file path."}, workspace.read_file))
    tools.register(Tool("edit_file", "Replace one exact span in a workspace file with user approval.",
                        {"path": "Relative file path.", "old_text": "Unique exact text to replace.",
                         "new_text": "Replacement text."}, workspace.edit_file))
    tools.register(Tool("undo_edit", "Undo the last edit to a file made during this CLI run, with approval.",
                        {"path": "Relative file path."}, workspace.undo_edit))
    return tools
