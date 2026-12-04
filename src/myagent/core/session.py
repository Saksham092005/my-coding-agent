import hashlib
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from myagent.core.types import Message, Prompt, Reply, ToolCall, ToolResult

Turn = tuple[Message, ...]
KINDS = {Prompt: "prompt", Reply: "reply", ToolResult: "result"}


def _encode(turn: Turn) -> str:
    entries = []
    for message in turn:
        data = asdict(message)
        if isinstance(message, Reply):
            data.pop("thinking")
        entries.append({"kind": KINDS[type(message)], "data": data})
    return json.dumps(entries, separators=(",", ":"))


def _decode(payload: str) -> Turn:
    messages = []
    for entry in json.loads(payload):
        data = entry["data"]
        kind = entry["kind"]
        if kind == "prompt":
            messages.append(Prompt(**data))
        elif kind == "reply":
            messages.append(Reply(data["content"], tuple(ToolCall(**call) for call in data["calls"])))
        elif kind == "result":
            messages.append(ToolResult(**data))
        else:
            raise ValueError(f"Unknown saved message type: {kind!r}")
    return tuple(messages)


class Session:
    def __init__(self, database: sqlite3.Connection):
        self.database = database

    def recent_turns(self, budget: int) -> tuple[Turn, ...]:
        turns = []
        for (payload,) in self.database.execute("SELECT payload FROM turns ORDER BY id DESC"):
            turns.append(_decode(payload))
            budget -= len(payload)
            if budget <= 0:
                break
        return tuple(reversed(turns))

    def append(self, turn: Turn) -> None:
        self.database.execute("INSERT INTO turns (payload) VALUES (?)", (_encode(turn),))


@contextmanager
def open_session(workspace: Path, name: str):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
        raise ValueError("Session names must start with a letter or digit and use up to 64 letters, digits, '-' or '_'.")
    state_home = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    workspace_id = hashlib.sha256(os.fsencode(workspace.resolve())).hexdigest()
    folder = state_home / "myagent" / workspace_id
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / f"{name}.sqlite3"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(descriptor)
    database = sqlite3.connect(path, timeout=0)
    try:
        with database:
            database.execute("BEGIN IMMEDIATE")
            database.execute("CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
            yield Session(database)
    finally:
        database.close()
