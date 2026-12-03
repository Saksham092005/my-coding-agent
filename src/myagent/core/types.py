from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Prompt:
    role: Literal["system", "user"]
    content: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: object


@dataclass(frozen=True)
class Reply:
    content: str
    calls: tuple[ToolCall, ...] = ()
    thinking: str = ""


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    content: str
    failed: bool = False


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict


Message = Prompt | Reply | ToolResult
