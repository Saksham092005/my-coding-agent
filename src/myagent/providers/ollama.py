import json
from contextlib import contextmanager
from http.client import HTTPException
from time import monotonic
from urllib import error, request
from uuid import uuid4

from myagent.core.types import Message, Prompt, Reply, ToolCall, ToolResult, ToolSpec
from myagent.providers.base import ProviderError, TextSink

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
    def __init__(
        self, model: str, base_url: str = "http://127.0.0.1:11434", *, think: bool | None = None,
    ):
        self.model = model
        self.think = think
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url + "/api/chat"

    def chat(
        self, messages: tuple[Message, ...], tools: tuple[ToolSpec, ...],
        *, timeout: float, on_text: TextSink | None = None,
    ) -> Reply:
        payload = {
            "model": self.model,
            "messages": [_message(message) for message in messages],
            "tools": [{"type": "function", "function": {
                "name": tool.name, "description": tool.description, "parameters": tool.parameters,
            }} for tool in tools],
            "stream": on_text is not None,
        }
        if self.think is not None:
            payload["think"] = self.think
        elif self.model == "qwen3:4b":
            payload["think"] = False
        chat_request = request.Request(self.url, data=json.dumps(payload).encode("utf-8"),
                                       headers={"Content-Type": "application/json"})
        deadline = monotonic() + timeout
        with self._open(chat_request, timeout) as response:
            if on_text is not None:
                return self._stream_reply(response, deadline, on_text)
            payload = self._read_json(response)
        if payload.get("done") is not True or payload.get("done_reason") == "length":
            raise ProviderError("Ollama returned an incomplete response.")
        return self._complete_reply(self._fragment(payload.get("message")))

    def installed_models(self, *, timeout: float = 5) -> tuple[str, ...]:
        with self._open(request.Request(self.base_url + "/api/tags"), timeout) as response:
            payload = self._read_json(response)
        entries = payload.get("models")
        if not isinstance(entries, list) or any(
            not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"]
            for entry in entries
        ):
            raise ProviderError("Ollama returned an invalid model list.")
        return tuple(sorted({entry["name"] for entry in entries}))

    @staticmethod
    @contextmanager
    def _open(http_request: request.Request, timeout: float):
        try:
            with request.urlopen(http_request, timeout=timeout) as response:
                yield response
        except error.HTTPError as exc:
            with exc:
                try:
                    detail = json.loads(exc.read(4096)).get("error", "")
                except (ValueError, AttributeError, OSError, HTTPException):
                    detail = ""
            raise ProviderError(f"Ollama returned HTTP {exc.code}. {detail}".rstrip()) from exc
        except (OSError, HTTPException) as exc:
            raise ProviderError(f"Could not complete the Ollama request at {http_request.full_url}: {exc}") from exc

    @staticmethod
    def _read_json(response) -> dict:
        data = response.read(MAX_RESPONSE_BYTES + 1)
        if len(data) > MAX_RESPONSE_BYTES:
            raise ProviderError("Ollama's response exceeded the size limit.")
        return OllamaProvider._json(data)

    @staticmethod
    def _json(data: bytes) -> dict:
        try:
            payload = json.loads(data)
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
        except (ValueError, RecursionError) as exc:
            raise ProviderError("Ollama returned an invalid JSON response.") from exc
        if payload.get("error"):
            raise ProviderError(f"Ollama reported an error: {payload['error']}")
        return payload

    @staticmethod
    def _fragment(message: object) -> Reply:
        try:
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
            return Reply(content, tuple(calls), thinking)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderError("Ollama returned an invalid chat response.") from exc

    @staticmethod
    def _complete_reply(reply: Reply) -> Reply:
        if not reply.content.strip() and not reply.calls:
            raise ProviderError("Ollama returned an empty assistant reply.")
        return reply

    def _stream_reply(self, response, deadline: float, on_text: TextSink) -> Reply:
        remaining_bytes = MAX_RESPONSE_BYTES
        content: list[str] = []
        thinking: list[str] = []
        calls: list[ToolCall] = []
        while monotonic() < deadline:
            line = response.readline(remaining_bytes + 1)
            if monotonic() >= deadline:
                break
            if not line:
                raise ProviderError("Ollama closed the stream before completing the response.")
            remaining_bytes -= len(line)
            if remaining_bytes < 0:
                raise ProviderError("Ollama's response exceeded the size limit.")
            payload = self._json(line)
            done = payload.get("done") is True
            if done and payload.get("done_reason") == "length":
                raise ProviderError("Ollama returned an incomplete response.")
            if "message" in payload or not done:
                fragment = self._fragment(payload.get("message"))
                content.append(fragment.content)
                thinking.append(fragment.thinking)
                calls.extend(fragment.calls)
                if fragment.content:
                    on_text(fragment.content)
            if done:
                return self._complete_reply(Reply("".join(content), tuple(calls), "".join(thinking)))
        raise ProviderError("The Ollama response stream exceeded its time limit.")
