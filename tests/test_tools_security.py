import json
import tempfile
import unittest
from pathlib import Path

from core.execution import LocalExecutionBackend
from core.tools import ToolRegistry


class RecordingBackend:
    def __init__(self):
        self.calls = []

    def read_file(self, path):
        self.calls.append(("read_file", path))
        return ""

    def write_file(self, path, content):
        self.calls.append(("write_file", path, content))
        return {"status": "written"}

    def list_files(self, path="."):
        self.calls.append(("list_files", path))
        return []

    def run_command(self, argv, timeout=120, env=None):
        self.calls.append(("run_command", argv, timeout, env))
        return {"returncode": 0, "stdout": "", "stderr": ""}

    def launch_command(self, argv, log_file, env=None):
        self.calls.append(("launch_command", argv, log_file, env))
        return {"pid": 1, "log_file": log_file, "status": "launched"}


class ToolRegistrySecurityTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tempdir.name) / "workspace"
        self.workspace.mkdir()
        self.registry = ToolRegistry(LocalExecutionBackend(self.workspace))

    def tearDown(self):
        self.tempdir.cleanup()

    def test_write_file_rejects_path_traversal(self):
        result = json.loads(
            self.registry.execute_tool("write_file", {"path": "../escape.txt", "content": "owned"})
        )
        self.assertIn("error", result)
        self.assertIn("escapes workspace", result["error"])
        self.assertFalse((self.workspace.parent / "escape.txt").exists())

    def test_read_file_rejects_absolute_path(self):
        backend = RecordingBackend()
        registry = ToolRegistry(backend)
        result = json.loads(registry.execute_tool("read_file", {"path": "/etc/hosts"}))
        self.assertIn("error", result)
        self.assertIn("relative to workspace", result["error"])
        self.assertEqual(backend.calls, [])

    def test_list_files_rejects_parent_escape(self):
        result = json.loads(self.registry.execute_tool("list_files", {"path": ".."}))
        self.assertIn("error", result)
        self.assertIn("escapes workspace", result["error"])

    def test_run_shell_interprets_compound_commands_by_design(self):
        """复合命令必须经 shell 解释。

        旧实现把命令 shlex 切开直接交给 subprocess，语义会错位：模型写
        ``mkdir -p logs && python3 train.py --lr 0.1`` 时，``&&`` 之后的每个词都被
        mkdir 当成操作数，工作区里于是出现名为 ``--lr``、``0.1``、``&&`` 的空目录。
        """
        result = json.loads(
            self.registry.execute_tool(
                "run_shell", {"command": "mkdir -p logs && echo hello > logs/a.txt"}
            )
        )
        self.assertEqual(result["returncode"], 0)
        self.assertTrue((self.workspace / "logs" / "a.txt").exists())
        # 不应该出现被当成目录名的命令片段
        self.assertFalse(
            any(p.is_dir() for p in self.workspace.iterdir() if p.name != "logs")
        )

    def test_run_shell_blocks_dangerous_binaries_after_operators(self):
        """分段校验：``&&`` 后面的危险可执行文件同样要被拦住。"""
        result = json.loads(
            self.registry.execute_tool("run_shell", {"command": "echo hi && rm -rf logs"})
        )
        self.assertIn("error", result)
        self.assertIn("Blocked executable", result["error"])

    def test_run_shell_blocks_dangerous_binaries(self):
        result = json.loads(self.registry.execute_tool("run_shell", {"command": "rm -rf tmp"}))
        self.assertIn("error", result)
        self.assertIn("Blocked executable", result["error"])

    def test_launch_experiment_rejects_log_path_traversal(self):
        result = json.loads(
            self.registry.execute_tool(
                "launch_experiment",
                {
                    "command": 'python3 -c "print(\'hi\')"',
                    "log_file": "../outside.log",
                },
            )
        )
        self.assertIn("error", result)
        self.assertIn("escapes workspace", result["error"])


if __name__ == "__main__":
    unittest.main()
