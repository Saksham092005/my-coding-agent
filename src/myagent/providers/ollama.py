import json
from http.client import HTTPException
from urllib import error, request
from uuid import uuid4

from myagent.core.types import Message, Prompt, Reply, ToolCall, ToolResult, ToolSpec
from myagent.providers.base import ProviderError

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def _message(message: Message) -> dict:
    if isinstance(message, Prompt):
        return {"role": message.role, "content": message.content}
    if isinstance(message, ToolResult):
        content = f"Tool error: {message.content}" if message.failed else message.content
        return {"role": "tool", "tool_name": message.name, "content": content}

    payload = {"role": "assistant", "content": message.content}
    if message.thinking:
        payload["thinking"] = message.thinking
    if message.calls:
        payload["tool_calls"] = [
            {"type": "function", "function": {"index": index, "name": call.name,
                                               "arguments": call.arguments}}
            for index, call in enumerate(message.calls)
        ]
    return payload


class OllamaProvider:
    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434"):
        self.model = model
        self.url = base_url.rstrip("/") + "/api/chat"

    def chat(self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...], *, timeout: float) -> Reply:
        payload = {
            "model": self.model,
            "messages": [_message(message) for message in messages],
            "tools": [{"type": "function", "function": {
                "name": tool.name, "description": tool.description, "parameters": tool.parameters,
            }} for tool in tools],
            "stream": False,
        }
        chat_request = request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                       headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(chat_request, timeout=timeout) as response:
                data = response.read(MAX_RESPONSE_BYTES + 1)
        except error.HTTPError as exc:
            with exc:
                try:
                    detail = json.loads(exc.read(4096)).get("error", "")
                except (ValueError, AttributeError, OSError, HTTPException):
                    detail = ""
            raise ProviderError(f"Ollama returned HTTP {exc.code}. {detail}".rstrip()) from exc
        except (OSError, HTTPException) as exc:
            raise ProviderError(f"Could not complete the Ollama request at {self.url}: {exc}") from exc

        if len(data) > MAX_RESPONSE_BYTES:
            raise ProviderError("Ollama's response exceeded the size limit.")
        try:
            response = json.loads(data)
            if response.get("done") is not True or response.get("done_reason") == "length":
                raise ProviderError("Ollama returned an incomplete response.")
            message = response["message"]
            content = message.get("content", "")
            thinking = message.get("thinking", "")
            raw_calls = message.get("tool_calls", [])
            if (message.get("role") != "assistant" or not isinstance(content, str)
                    or not isinstance(thinking, str) or not isinstance(raw_calls, list)):
                raise ValueError("Invalid assistant message")
            calls = []
            for raw_call in raw_calls:
                function = raw_call["function"]
                name = function["name"]
                if not isinstance(name, str) or not name:
                    raise ValueError("Invalid tool name")
                calls.append(ToolCall(uuid4().hex, name, function.get("arguments")))
            if not content.strip() and not calls:
                raise ValueError("Empty assistant reply")
            return Reply(content, tuple(calls), thinking)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderError("Ollama returned an invalid chat response.") from exc
