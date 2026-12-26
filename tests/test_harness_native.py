"""原生 function calling 与 Leader 决策校验的测试。

覆盖三层加固：
  - Leader 决策必须通过结构校验，坏格式会触发一次修复重试，
    两次都坏则显式失败（不再降级成"看起来要跑实验"的猜测）。
  - SDK 型 provider 的 worker 走原生 tool_calls，而不是正则解析文本。
  - PID 交接仍然只认工具返回的结构化结果。
"""

import json
import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from core.agents import AgentDispatcher, _extract_json_object


class _FakeRegistry:
    def __init__(self, tools, outputs):
        self._tools = tools
        self._outputs = outputs
        self.calls = []

    def get_tools_for(self, agent_type):
        return self._tools

    def execute_tool(self, name, args):
        self.calls.append((name, args))
        return self._outputs.get(name, json.dumps({"ok": True}))


_TOOL_DEFS = [
    {
        "name": "launch_experiment",
        "description": "启动一次训练",
        "input_schema": {"type": "object", "properties": {}},
    }
]


class ExtractJsonTests(unittest.TestCase):
    def test_handles_nested_objects(self):
        text = '看下结果：{"action": "experiment", "meta": {"a": {"b": 1}}, "task": "跑"} 完毕'
        payload = _extract_json_object(text)
        self.assertEqual(json.loads(payload)["meta"]["a"]["b"], 1)

    def test_returns_none_without_object(self):
        self.assertIsNone(_extract_json_object("没有 JSON"))


class LeaderDecisionValidationTests(unittest.TestCase):
    def setUp(self):
        self.dispatcher = AgentDispatcher(provider="openai", model="m", api_key="k")

    def test_accepts_valid_decision(self):
        decision, error = self.dispatcher._validate_decision(
            '```json\n{"action": "experiment", "agent": "code", "task": "跑基线"}\n```'
        )
        self.assertEqual(error, "")
        self.assertEqual(decision["task"], "跑基线")

    def test_rejects_experiment_without_task(self):
        decision, error = self.dispatcher._validate_decision('{"action": "experiment"}')
        self.assertIsNone(decision)
        self.assertIn("task", error)

    def test_rejects_unknown_action(self):
        decision, error = self.dispatcher._validate_decision('{"action": "写论文"}')
        self.assertIsNone(decision)
        self.assertTrue(error)

    def test_repairs_once_then_succeeds(self):
        turns = [
            "我计划跑一个实验",  # 没有 JSON
            '{"action": "experiment", "task": "把 lr 调小"}',
        ]
        with patch.object(self.dispatcher, "_call_llm", side_effect=turns) as call:
            decision = self.dispatcher.dispatch_leader("think", {})
        self.assertEqual(call.call_count, 2)  # 原始 + 一次修复
        self.assertEqual(decision["action"], "experiment")
        self.assertEqual(decision["task"], "把 lr 调小")

    def test_two_bad_responses_fail_explicitly(self):
        with patch.object(self.dispatcher, "_call_llm", return_value="随便聊聊"):
            decision = self.dispatcher.dispatch_leader("think", {})
        self.assertEqual(decision["action"], "wait")
        self.assertIn("决策解析失败", decision["reason"])


class NativeWorkerLoopTests(unittest.TestCase):
    def _openai_stub(self, tool_call_turns):
        """构造一个按序返回 (content, tool_calls) 的假 openai 模块。"""
        turns = iter(tool_call_turns)
        captured = {}

        def create(**kwargs):
            captured["kwargs"] = kwargs
            content, tool_calls = next(turns)
            message = types.SimpleNamespace(content=content, tool_calls=tool_calls)
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=message)]
            )

        create_mock = MagicMock(side_effect=create)
        client = types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=create_mock)
            )
        )
        module = types.SimpleNamespace(OpenAI=MagicMock(return_value=client))
        return module, captured

    def test_native_tool_call_executes_and_hands_off_pid(self):
        call = types.SimpleNamespace(
            id="call_1",
            function=types.SimpleNamespace(
                name="launch_experiment", arguments='{"cmd": "train.py"}'
            ),
        )
        module, captured = self._openai_stub([(None, [call]), ("训练已启动", [])])

        dispatcher = AgentDispatcher(provider="openai", model="m", api_key="k")
        registry = _FakeRegistry(
            tools=_TOOL_DEFS,
            outputs={"launch_experiment": json.dumps({"pid": 4321, "log_file": "/tmp/exp.log"})},
        )

        with patch.dict(sys.modules, {"openai": module}):
            result = dispatcher.dispatch_worker("code", "跑一下", registry)

        self.assertEqual(registry.calls, [("launch_experiment", {"cmd": "train.py"})])
        self.assertTrue(result["experiment_launched"])
        self.assertEqual(result["pid"], 4321)
        self.assertEqual(result["log_file"], "/tmp/exp.log")
        # 工具 schema 走原生 tools 参数，而不是拼进 system prompt
        self.assertEqual(
            captured["kwargs"]["tools"][0]["function"]["name"], "launch_experiment"
        )

    def test_malformed_arguments_are_reported_back_not_executed(self):
        call = types.SimpleNamespace(
            id="bad_1",
            function=types.SimpleNamespace(name="launch_experiment", arguments="{not json"),
        )
        module, _ = self._openai_stub([(None, [call]), ("我改好了", [])])

        dispatcher = AgentDispatcher(provider="openai", model="m", api_key="k")
        registry = _FakeRegistry(tools=_TOOL_DEFS, outputs={})

        with patch.dict(sys.modules, {"openai": module}):
            dispatcher.dispatch_worker("code", "跑一下", registry)

        self.assertEqual(registry.calls, [])

    def test_text_protocol_is_used_for_cli_providers(self):
        dispatcher = AgentDispatcher(provider="claude_cli", model="ignored")
        profile = dispatcher._profile_for("code")
        self.assertFalse(dispatcher._use_native_tools(profile, _TOOL_DEFS))


if __name__ == "__main__":
    unittest.main()
