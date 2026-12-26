import io
import json
import subprocess
import sys
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from core.agents import AgentDispatcher
from core.queue import TrainingQueue
from core.tools import ToolRegistry

HELPER = Path(__file__).resolve().parents[1] / "core" / "coder_helper"
CODE_PROFILE = {
    "provider": "claude_cli",
    "model": "deepseek-test",
    "base_url": "https://gw.example",
    "api_key": "sk-test",
}


def _event(**fields):
    return json.dumps(fields) + "\n"


ASSISTANT_TOOL = _event(
    type="assistant",
    message={"content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
)
RESULT = _event(type="result", subtype="success", is_error=False, result="all done")


class _Stdin(io.StringIO):
    """框架写完提示词会关闭 stdin；这里保持内容可读，供测试断言。"""

    def close(self):
        pass


class FakeProc:
    """假的 `claude -p` 进程：按行吐出事件流。"""

    def __init__(self, events, on_event=None):
        self.events = list(events)
        self.on_event = on_event
        self.pid = 4242
        self.returncode = 0
        self.stdin = _Stdin()

    @property
    def stdout(self):
        for event in self.events:
            if self.on_event:
                self.on_event(event)
            yield event
        yield None

    def send_signal(self, sig):
        self.returncode = -sig

    def wait(self, timeout=None):
        return self.returncode


class NativeCoderDispatchTests(unittest.TestCase):
    def _dispatcher(self, **kwargs):
        return AgentDispatcher(
            model="gpt-test", provider="openai", base_url="https://gw.example/v1",
            profiles={"code": CODE_PROFILE}, **kwargs,
        )

    def _dispatch(self, dispatcher, events=(ASSISTANT_TOOL, RESULT), on_event=None):
        proc = FakeProc(events, on_event=on_event)
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "train.py").write_text("print(1)\n")
            dispatcher.coder_workspace = str(workspace)
            with patch("subprocess.Popen", return_value=proc) as popen, patch(
                "os.killpg", side_effect=ProcessLookupError
            ):
                result = dispatcher.dispatch_worker("code", "write train.py", ToolRegistry(None))
        return popen.call_args, result, proc.stdin.getvalue(), workspace

    def test_native_mode_opens_claude_code_tools(self):
        call, result, _, _ = self._dispatch(self._dispatcher(native_coder_tools=True))
        argv = call.args[0]
        self.assertIn("--allowedTools", argv)
        self.assertEqual(argv[argv.index("--allowedTools") + 1], "Read,Edit,Write,Bash,TodoWrite")
        self.assertNotIn("--tools", argv)
        # 事件流：框架据此计数工具调用、判断会话是否在空转。
        self.assertEqual(argv[argv.index("--output-format") + 1], "stream-json")
        # 端点与密钥通过环境变量传给 Claude Code。
        self.assertEqual(call.kwargs["env"]["ANTHROPIC_BASE_URL"], "https://gw.example")
        self.assertEqual(call.kwargs["env"]["ANTHROPIC_AUTH_TOKEN"], "sk-test")
        # 命令行参数里不出现密钥本身。
        self.assertNotIn("sk-test", " ".join(argv))
        self.assertEqual(result["response"], "all done")
        self.assertEqual(result["coder_stats"], {
            "stop_reason": "completed", "tool_calls": 1, "returncode": 0,
        })

    def test_prompt_states_working_discipline_and_limits(self):
        call, _, prompt, workspace = self._dispatch(self._dispatcher(native_coder_tools=True))
        self.assertIn("Working discipline", prompt)
        self.assertIn("40 tool calls", prompt)
        self.assertIn("grep -rn .", prompt)
        self.assertIn("TodoWrite", prompt)
        argv = call.args[0]
        settings = json.loads(argv[argv.index("--settings") + 1])
        hooks = settings["hooks"]["PreToolUse"]
        self.assertEqual(hooks[0]["matcher"], "Bash")
        self.assertIn("hook_bash.py", hooks[0]["hooks"][0]["command"])
        self.assertIn("launch.py", prompt)
        self.assertIn(f'--workspace "{workspace.resolve()}"', prompt)
        self.assertIn("write train.py", prompt)

    def test_limits_come_from_config(self):
        dispatcher = self._dispatcher(
            native_coder_tools=True, native_coder_limits={"idle_tool_calls": 12},
        )
        _, _, prompt, _ = self._dispatch(dispatcher)
        self.assertIn("12 tool calls", prompt)
        self.assertIn("8 minutes", prompt)

    def test_session_is_cut_after_idle_tool_calls(self):
        dispatcher = self._dispatcher(
            native_coder_tools=True, native_coder_limits={"idle_tool_calls": 5},
        )
        _, result, _, _ = self._dispatch(dispatcher, events=[ASSISTANT_TOOL] * 50 + [RESULT])
        self.assertEqual(result["coder_stats"]["stop_reason"], "idle_tool_calls")
        self.assertEqual(result["coder_stats"]["tool_calls"], 5)
        self.assertIn("session ended: idle_tool_calls", result["response"])

    def test_workspace_change_resets_idle_counter(self):
        dispatcher = self._dispatcher(
            native_coder_tools=True, native_coder_limits={"idle_tool_calls": 5},
        )
        counter = {"n": 0}

        def write_each(_event):
            counter["n"] += 1
            (workspace / f"out_{counter['n']}.txt").write_text("x")
            time.sleep(0.05)  # 让主循环在两次事件之间看到工作区变化

        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "train.py").write_text("print(1)\n")
            dispatcher.coder_workspace = tmp
            proc = FakeProc([ASSISTANT_TOOL] * 12 + [RESULT], on_event=write_each)
            with patch("subprocess.Popen", return_value=proc), patch(
                "os.killpg", side_effect=ProcessLookupError
            ):
                result = dispatcher.dispatch_worker("code", "t", ToolRegistry(None))

        self.assertEqual(result["coder_stats"]["stop_reason"], "completed")
        self.assertEqual(result["coder_stats"]["tool_calls"], 12)

    def test_session_is_cut_without_first_artifact(self):
        dispatcher = self._dispatcher(
            native_coder_tools=True,
            native_coder_limits={"first_artifact_minutes": 0.01},  # 0.6s
        )
        _, result, _, _ = self._dispatch(
            dispatcher, events=[ASSISTANT_TOOL] * 6,
            on_event=lambda _e: time.sleep(0.3),
        )
        self.assertEqual(result["coder_stats"]["stop_reason"], "no_first_artifact")

    def test_disabled_or_other_provider_keeps_text_protocol(self):
        for kwargs in (
            {"native_coder_tools": False, "coder_workspace": "/tmp/ws"},
            {"native_coder_tools": True, "coder_workspace": None},
        ):
            with patch("subprocess.run") as run:
                run.return_value = MagicMock(returncode=0, stdout="done", stderr="")
                self._dispatcher(**kwargs).dispatch_worker("code", "t", ToolRegistry(None))
            argv = run.call_args.args[0]
            self.assertEqual(argv[argv.index("--tools") + 1], "", kwargs)
            self.assertNotIn("--settings", argv)
        openai = AgentDispatcher(
            model="gpt-test", provider="openai", base_url="https://gw.example/v1",
            profiles={"code": {"provider": "openai", "model": "gpt-test"}},
            native_coder_tools=True, coder_workspace="/tmp/ws",
        )
        with patch("subprocess.run") as run, patch.object(
            openai, "_run_native_worker", return_value=("ok", [])
        ):
            openai.dispatch_worker("code", "task", ToolRegistry(None))
        run.assert_not_called()

    def test_leader_is_not_affected(self):
        dispatcher = self._dispatcher(native_coder_tools=True, coder_workspace="/tmp/ws")
        self.assertFalse(dispatcher._uses_native_coder_tools("leader", dispatcher.llm_profiles["code"]))


class CoderHelperScriptTests(unittest.TestCase):
    def _run(self, script, argv, stdin=None):
        return subprocess.run(
            [sys.executable, str(HELPER / script), *argv],
            input=stdin, capture_output=True, text=True, timeout=60,
        )

    def test_launch_adds_pending_item_to_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = self._run("launch.py", [
                "--workspace", tmp, "--name", "lr sweep", "--log", "logs/a.log",
                "--result", "result_a.json", "--hypothesis", "h",
                "--", "python", "train.py", "--lr", "0.1",
            ])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["status"], "queued")
            pending = TrainingQueue(Path(tmp)).pending()
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["command"], "python train.py --lr 0.1")
            self.assertEqual(pending[0]["result_file"], "result_a.json")
            self.assertEqual(pending[0]["hypothesis"], "h")

    def test_launch_rejects_dangerous_or_outside_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = self._run("launch.py", ["--workspace", tmp, "--", "sudo", "make", "install"])
            self.assertEqual(blocked.returncode, 1)
            self.assertIn("Blocked executable", json.loads(blocked.stdout)["error"])

            outside = self._run("launch.py", [
                "--workspace", tmp, "--result", "../result.json", "--", "python", "train.py",
            ])
            self.assertEqual(outside.returncode, 1)
            self.assertIn("workspace", json.loads(outside.stdout)["error"])

            missing = self._run("launch.py", ["--workspace", tmp])
            self.assertEqual(missing.returncode, 1)
            self.assertEqual(TrainingQueue(Path(tmp)).items(), [])

    def test_hook_blocks_blocklisted_and_harness_files(self):
        def hook(command):
            payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})
            return self._run("hook_bash.py", [], stdin=payload)

        self.assertEqual(hook("python train.py --dry_run").returncode, 0)
        blocked = hook("rm -rf /")
        self.assertEqual(blocked.returncode, 2)
        self.assertIn("Blocked by AutoResearcher", blocked.stderr)
        managed = hook("echo '{}' > queue.json")
        self.assertEqual(managed.returncode, 2)
        self.assertIn("managed by the harness", managed.stderr)

    def test_hook_lets_unreadable_input_through(self):
        proc = self._run("hook_bash.py", [], stdin="not json")
        self.assertEqual(proc.returncode, 0)

    def test_hook_blocks_whole_workspace_search_and_whole_file_cat(self):
        def hook(command, cwd=None):
            payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})
            return subprocess.run(
                [sys.executable, str(HELPER / "hook_bash.py")],
                input=payload, capture_output=True, text=True, timeout=60, cwd=cwd,
            )

        blocked = hook('grep -rn "def main" .')
        self.assertEqual(blocked.returncode, 2)
        self.assertIn("Narrow it down", blocked.stderr)
        self.assertEqual(hook("rg loss .").returncode, 2)
        self.assertEqual(hook('grep -rn "def main" . && echo ok').returncode, 2)

        for allowed in (
            'grep -rn "def main" scripts/',
            'grep -n "loss" scripts/train.py',
            'rg "loss" core/model.py',
            "cat result.json",
        ):
            self.assertEqual(hook(allowed).returncode, 0, allowed)

        with tempfile.TemporaryDirectory() as tmp:
            big = Path(tmp) / "big.py"
            big.write_text("x = 1\n" * 400)
            (Path(tmp) / "small.py").write_text("x = 1\n")
            self.assertEqual(hook("cat big.py", cwd=tmp).returncode, 2)
            self.assertEqual(hook("cat small.py", cwd=tmp).returncode, 0)
            self.assertEqual(hook("cat missing.py", cwd=tmp).returncode, 0)


if __name__ == "__main__":
    unittest.main()
