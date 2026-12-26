import json
import os
import tempfile
import unittest
from pathlib import Path

from core import brief
from core.loop import ResearchLoop


PLAIN_IDEA = """# 烟雾世界模型

目标：用未来多步预测监督驱动视觉估计器，把 MAE@50 降下来，同时保持 MAE@20。

指标：MAE@50、MAE@20（越低越好），EAH@0.15（越高越好）。

验收：MAE@20 相对基线改善 10% 才算过闸门。

硬性约束：
- 不删除原始基线
- 未来真值只能用于监督
"""

EXTRACTED = {
    "mode": "guided",
    "objective": "用未来多步预测监督驱动视觉估计器，降低 MAE@50 与 MAE@20",
    "metrics": [
        {"name": "MAE@50", "direction": "lower_better"},
        {"name": "MAE@20", "direction": "lower_better"},
        {"name": "EAH@0.15", "direction": "higher_better"},
    ],
    "gate": {"type": "relative", "metric": "MAE@20", "improvement": 0.1},
    "current_stage": "R02",
    "constraints": ["不删除原始基线", "未来真值只能用于监督"],
}


class StubDispatcher:
    def __init__(self, reply="", error=None):
        self.reply = reply
        self.error = error
        self.calls = 0

    def complete(self, system, user, role="guard"):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def _loop(tmp, idea_cfg=None, write=True):
    project_dir = Path(tmp)
    if write:
        (project_dir / "PROJECT_BRIEF.md").write_text(PLAIN_IDEA)
    config = {
        "project": {"workspace": "workspace"},
        "agent": {"max_cycles": 1, "cooldown_interval": 0},
        "obsidian": {"enabled": False},
        "ledger": {"enabled": True},
        "gates": {"enabled": True},
        "idea": idea_cfg if idea_cfg is not None else {"enabled": True, "auto_extract": True},
    }
    return ResearchLoop(config=config, project_dir=str(project_dir))


class ExtractMetaTests(unittest.TestCase):
    def test_extract_parses_llm_json(self):
        stub = StubDispatcher(json.dumps(EXTRACTED, ensure_ascii=False))
        meta = brief.extract_brief_meta(stub, PLAIN_IDEA, role="leader")
        self.assertEqual(meta["mode"], "guided")
        self.assertEqual(len(meta["metrics"]), 3)

    def test_extract_returns_none_on_error(self):
        stub = StubDispatcher(error=RuntimeError("api down"))
        self.assertIsNone(brief.extract_brief_meta(stub, PLAIN_IDEA))

    def test_extract_returns_none_without_json(self):
        stub = StubDispatcher("I think the metrics are good")
        self.assertIsNone(brief.extract_brief_meta(stub, PLAIN_IDEA))

    def test_apply_meta_fills_missing_only(self):
        parsed = brief.parse_brief("---\nobjective: \"手写目标\"\n---\n\nbody")
        brief.apply_meta(parsed, EXTRACTED, only_missing=True)
        self.assertEqual(parsed.objective, "手写目标")
        self.assertEqual(parsed.metrics[0], "MAE@50")
        self.assertEqual(parsed.direction_for("EAH@0.15"), "higher_better")
        self.assertAlmostEqual(parsed.gate_relative["improvement"], 0.10)


class AutoExtractLoopTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _loop(self.tempdir.name)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_idea_is_parsed_without_front_matter(self):
        stub = StubDispatcher(json.dumps(EXTRACTED, ensure_ascii=False))
        self.loop.dispatcher = stub

        self.loop._prepare_idea()

        self.assertEqual(stub.calls, 1)
        self.assertEqual(self.loop.brief.metrics, ["MAE@50", "MAE@20", "EAH@0.15"])
        self.assertEqual(self.loop.brief.direction_for("MAE@20"), "lower_better")
        self.assertAlmostEqual(self.loop.brief.gate_relative["improvement"], 0.10)
        self.assertEqual(self.loop.brief.constraints, ["不删除原始基线", "未来真值只能用于监督"])
        self.assertEqual(self.loop.brief.current_stage, "R02")
        # 覆盖到 config 层：ledger 取首项指标，闸门用 gate 指标的方向
        self.assertEqual(self.loop._ledger_cfg["metric_key"], "MAE@50")
        self.assertEqual(self.loop._ledger_cfg["metric_direction"], "lower_better")
        # 解析结果进入 leader 上下文
        context = {}
        self.loop._enrich_context(context)
        self.assertIn("MAE@20", context["objective"] + " " + context.get("constraints", ""))
        self.assertIn("EAH", self.loop._brief_text())

    def test_second_run_uses_cache(self):
        stub = StubDispatcher(json.dumps(EXTRACTED, ensure_ascii=False))
        self.loop.dispatcher = stub

        self.loop._prepare_idea()
        # 模拟重启：新 loop 读同一份缓存
        restarted = _loop(self.tempdir.name)
        restarted.dispatcher = stub
        restarted._prepare_idea()

        self.assertEqual(stub.calls, 1)  # 只解析一次
        self.assertEqual(restarted.brief.metrics, ["MAE@50", "MAE@20", "EAH@0.15"])

    def test_document_change_invalidates_cache(self):
        stub = StubDispatcher(json.dumps(EXTRACTED, ensure_ascii=False))
        self.loop.dispatcher = stub
        self.loop._prepare_idea()

        (self.loop.brief.path).write_text(PLAIN_IDEA + "\n补充：新约束。\n")
        restarted = _loop(self.tempdir.name, write=False)
        restarted.dispatcher = stub
        restarted._prepare_idea()

        self.assertEqual(stub.calls, 2)  # 文档变了要重解析

    def test_extraction_failure_keeps_plain_brief(self):
        self.loop.dispatcher = StubDispatcher(error=RuntimeError("api down"))
        self.loop._prepare_idea()
        self.assertEqual(self.loop.brief.metrics, [])
        self.loop._enrich_context({})  # 不应抛异常

    def test_automatic_extraction_can_be_disabled(self):
        self.tempdir.cleanup()
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _loop(self.tempdir.name, idea_cfg={"enabled": True, "auto_extract": False})
        stub = StubDispatcher(json.dumps(EXTRACTED, ensure_ascii=False))
        self.loop.dispatcher = stub

        self.loop._prepare_idea()

        self.assertEqual(stub.calls, 0)
        self.assertEqual(self.loop.brief.metrics, [])

    def test_handwritten_front_matter_wins(self):
        (self.loop.brief.path).write_text(
            "---\nobjective: \"手写目标\"\nmetrics: [score]\n---\n\n正文"
        )
        restarted = _loop(self.tempdir.name, write=False)
        stub = StubDispatcher(json.dumps(EXTRACTED, ensure_ascii=False))
        restarted.dispatcher = stub

        restarted._prepare_idea()

        self.assertEqual(stub.calls, 0)
        self.assertEqual(restarted.brief.objective, "手写目标")
        self.assertEqual(restarted.brief.metrics, ["score"])


class EnvFileTests(unittest.TestCase):
    def test_dotenv_key_is_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, ".env").write_text("TRAE_TEST_KEY_XYZ=abc123\n")
            os.environ.pop("TRAE_TEST_KEY_XYZ", None)
            try:
                _loop(tmp)
                self.assertEqual(os.environ.get("TRAE_TEST_KEY_XYZ"), "abc123")
            finally:
                os.environ.pop("TRAE_TEST_KEY_XYZ", None)

    def test_existing_env_wins_over_dotenv(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, ".env").write_text("TRAE_TEST_KEY_XYZ=from_file\n")
            os.environ["TRAE_TEST_KEY_XYZ"] = "from_env"
            try:
                _loop(tmp)
                self.assertEqual(os.environ["TRAE_TEST_KEY_XYZ"], "from_env")
            finally:
                os.environ.pop("TRAE_TEST_KEY_XYZ", None)


class WorkspaceDocTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        (self.root / "workspace").mkdir()
        (self.root / "workspace" / "IDEA.md").write_text(PLAIN_IDEA)
        self.loop = ResearchLoop(
            config={
                "project": {"workspace": "workspace"},
                "agent": {"max_cycles": 1, "cooldown_interval": 0},
                "obsidian": {"enabled": False},
                "ledger": {"enabled": True},
                "idea": {"enabled": True, "auto_extract": True},
            },
            project_dir=str(self.root),
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_workspace_doc_discovered_and_spec_written(self):
        stub = StubDispatcher(json.dumps(EXTRACTED, ensure_ascii=False))
        self.loop.dispatcher = stub

        self.loop._prepare_idea()

        self.assertEqual(self.loop.brief.path.name, "IDEA.md")
        self.assertEqual(stub.calls, 1)
        spec = (self.root / "workspace" / "IDEA_SPEC.md").read_text()
        self.assertIn("MAE@50", spec)
        self.assertIn("MAE@20 (lower_better)", spec)
        self.assertIn("Evaluation contract", spec)

    def test_source_file_override_wins(self):
        (self.root / "PROJECT_BRIEF.md").write_text("旧的玩具 brief")
        loop = ResearchLoop(
            config={
                "project": {"workspace": "workspace"},
                "agent": {"max_cycles": 1, "cooldown_interval": 0},
                "obsidian": {"enabled": False},
                "ledger": {"enabled": True},
                "idea": {
                    "enabled": True,
                    "auto_extract": True,
                    "source_file": "workspace/IDEA.md",
                },
            },
            project_dir=str(self.root),
        )
        loop.dispatcher = StubDispatcher(json.dumps(EXTRACTED, ensure_ascii=False))

        loop._prepare_idea()

        self.assertEqual(loop.brief.path.name, "IDEA.md")
        self.assertEqual(loop.brief.metrics, ["MAE@50", "MAE@20", "EAH@0.15"])


if __name__ == "__main__":
    unittest.main()
