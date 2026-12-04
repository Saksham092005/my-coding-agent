from collections.abc import Callable
from typing import Protocol

from myagent.core.types import Message, Reply, ToolSpec

TextSink = Callable[[str], None]


class ProviderError(RuntimeError):
    """The model request or response failed."""


class Provider(Protocol):
    def chat(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...],
        *, timeout: float, on_text: TextSink | None = None,
    ) -> Reply: ...
