from collections.abc import Callable
from dataclasses import dataclass

from myagent.core.types import ToolCall, ToolResult, ToolSpec


class ToolError(RuntimeError):
    """An expected tool failure that the model can act on."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: dict[str, str]
    run: Callable[..., str]

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, {
            "type": "object",
            "properties": {
                name: {"type": "string", "description": description}
                for name, description in self.arguments.items()
            },
            "required": list(self.arguments),
            "additionalProperties": False,
        })


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(tool.spec() for tool in self._tools.values())

    def execute(self, call: ToolCall) -> ToolResult:
        try:
            tool = self._tools.get(call.name)
            if tool is None:
                raise ToolError(f"Unknown tool: {call.name}")
            args = call.arguments
            if (not isinstance(args, dict) or args.keys() != tool.arguments.keys()
                    or any(not isinstance(value, str) for value in args.values())):
                expected = ", ".join(tool.arguments) or "none"
                raise ToolError(f"Expected these string arguments: {expected}")
            return ToolResult(call.id, call.name, tool.run(**args))
        except ToolError as error:
            return ToolResult(call.id, call.name, str(error), failed=True)
