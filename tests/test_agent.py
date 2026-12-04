import unittest
from unittest.mock import patch

from myagent.core.agent import Agent, AgentLimit
from myagent.core.executor import Tool, ToolError, ToolRegistry
from myagent.core.types import Reply, ToolCall, ToolResult


class FakeProvider:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def chat(self, messages, tools, *, timeout, on_text=None):
        self.requests.append((messages, tools, timeout))
        return next(self.replies)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.tools.register(Tool("echo", "Repeat", {"value": "Text"}, lambda value: value))

    def test_round_trip_preserves_call_and_result(self):
        reply = Reply("", (ToolCall("call-1", "echo", {"value": "hello"}),))
        model = FakeProvider(reply, Reply("Done"))
        self.assertEqual(Agent(model, self.tools).run("Echo hello"), "Done")
        messages, tools, timeout = model.requests[1]
        self.assertEqual(messages[-2:], (reply, ToolResult("call-1", "echo", "hello")))
        self.assertEqual(tools[0].parameters["required"], ["value"])
        self.assertGreater(timeout, 0)

    def test_invalid_arguments_unknown_tool_and_expected_failures(self):
        def fail():
            raise ToolError("Denied")

        self.tools.register(Tool("fail", "Fail", {}, fail))
        calls = (ToolCall("a", "echo", {"value": 1}), ToolCall("b", "missing", {}),
                 ToolCall("c", "fail", {}))
        model = FakeProvider(Reply("", calls), Reply("Recovered"))
        self.assertEqual(Agent(model, self.tools).run("Try tools"), "Recovered")
        results = model.requests[1][0][-3:]
        self.assertEqual([result.call_id for result in results], ["a", "b", "c"])
        self.assertTrue(all(result.failed for result in results))
        self.assertEqual(results[-1].content, "Denied")

    def test_final_turn_stops_before_running_more_tools(self):
        reply = Reply("", (ToolCall("a", "echo", {"value": "hello"}),))
        model = FakeProvider(reply, reply)
        with patch.object(self.tools, "execute", wraps=self.tools.execute) as execute:
            with self.assertRaisesRegex(AgentLimit, "turn limit"):
                Agent(model, self.tools, max_turns=2).run("Keep going")
            self.assertEqual(execute.call_count, 1)

    def test_tool_budget_rejects_whole_batch(self):
        call = ToolCall("a", "echo", {"value": "hello"})
        model = FakeProvider(Reply("", (call, call)))
        with patch.object(self.tools, "execute") as execute:
            with self.assertRaisesRegex(AgentLimit, "tool call limit"):
                Agent(model, self.tools, max_tool_calls=1).run("Keep going")
            execute.assert_not_called()

    def test_late_reply_cannot_execute_a_tool(self):
        model = FakeProvider(Reply("", (ToolCall("a", "echo", {"value": "hello"}),)))
        with patch("myagent.core.agent.monotonic", side_effect=[0, 0, 10]):
            with patch.object(self.tools, "execute") as execute:
                with self.assertRaisesRegex(AgentLimit, "time limit"):
                    Agent(model, self.tools, timeout=10).run("Keep going")
                execute.assert_not_called()
