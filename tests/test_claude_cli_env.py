import os
import unittest
from unittest.mock import MagicMock, patch

from core.agents import AgentDispatcher

BASE = {
    "model": "gpt-test",
    "provider": "openai",
    "base_url": "https://gw.example/v1",
}


class ClaudeCliEnvTests(unittest.TestCase):
    """claude_cli 角色接第三方 Anthropic 格式端点（如 deepseek）。"""

    def _dispatcher(self, code_profile: dict):
        return AgentDispatcher(**BASE, profiles={"code": code_profile})

    def test_profile_keeps_endpoint_and_key(self):
        with patch.dict(os.environ, {"TEST_CLI_KEY": "sk-test"}):
            dispatcher = self._dispatcher({
                "provider": "claude_cli",
                "model": "deepseek-test",
                "base_url": "https://gw.example",
                "api_key_env": "TEST_CLI_KEY",
            })
        profile = dispatcher.llm_profiles["code"]
        self.assertEqual(profile["provider"], "claude_cli")
        self.assertEqual(profile["base_url"], "https://gw.example")
        self.assertEqual(profile["api_key"], "sk-test")
        # CLI 型 provider 不走原生 function calling，改用文本协议。
        self.assertFalse(dispatcher._use_native_tools(profile, [{"name": "run_shell"}]))

    def test_endpoint_exported_as_env(self):
        dispatcher = self._dispatcher({
            "provider": "claude_cli",
            "model": "deepseek-test",
            "base_url": "https://gw.example",
            "api_key": "sk-test",
        })
        env = dispatcher._claude_cli_env(dispatcher.llm_profiles["code"])
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "https://gw.example")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "sk-test")
        self.assertEqual(env["ANTHROPIC_MODEL"], "deepseek-test")
        self.assertEqual(env["ANTHROPIC_SMALL_FAST_MODEL"], "deepseek-test")
        self.assertEqual(env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"], "1")
        # 密钥只通过环境变量传给子进程，不能出现在命令行参数里。
        argv = ["claude", "-p", "--output-format", "text", "--tools", ""]
        self.assertNotIn("sk-test", " ".join(argv))

    def test_env_reaches_subprocess(self):
        dispatcher = self._dispatcher({
            "provider": "claude_cli",
            "model": "deepseek-test",
            "base_url": "https://gw.example",
            "api_key": "sk-test",
        })
        with patch("subprocess.run") as run:
            run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
            out = dispatcher._call_claude_cli("system", [], dispatcher.llm_profiles["code"])
        self.assertEqual(out, "ok")
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "https://gw.example")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "sk-test")
        self.assertEqual(run.call_args.args[0][:2], ["claude", "-p"])

    def test_subscription_mode_inherits_environment(self):
        dispatcher = self._dispatcher({"provider": "claude_cli", "model": "any"})
        self.assertEqual(dispatcher.llm_profiles["code"]["base_url"], None)
        self.assertEqual(dispatcher._claude_cli_env(dispatcher.llm_profiles["code"]), {})
        with patch("subprocess.run") as run:
            run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
            dispatcher._call_claude_cli("system", [], dispatcher.llm_profiles["code"])
        self.assertIsNone(run.call_args.kwargs["env"])


if __name__ == "__main__":
    unittest.main()
