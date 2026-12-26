import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from core.agents import LeaderDecision
from core.human import PLACEHOLDER, HumanQueue
from core.loop import ResearchLoop


def _loop(tmp):
    project = Path(tmp)
    (project / "PROJECT_BRIEF.md").write_text(
        "---\nobjective: \"目标\"\nmetrics: [score]\n---\n\n正文"
    )
    return ResearchLoop(
        config={
            "project": {"workspace": "workspace"},
            "agent": {"max_cycles": 1, "cooldown_interval": 0},
            "obsidian": {"enabled": False},
            "idea": {"enabled": True, "auto_extract": False},
        },
        project_dir=str(project),
    )


class HumanQueueTests(unittest.TestCase):
    def test_add_renders_and_parses(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = HumanQueue(Path(tmp))
            entry = queue.add(
                "是否放宽阶段门槛？",
                options=["A. 放宽", "B. 不放宽"],
                reason="连续停滞且无可行路线",
                cycle=3,
            )
            self.assertEqual(entry["id"], "Q1")

            text = (Path(tmp) / "HUMAN_QUESTIONS.md").read_text()
            self.assertIn("Q1", text)
            self.assertIn("是否放宽阶段门槛", text)
            self.assertIn("连续停滞", text)
            self.assertIn(PLACEHOLDER, text)
            self.assertEqual(len(HumanQueue(Path(tmp)).pending()), 1)

    def test_same_question_is_deduped(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = HumanQueue(Path(tmp))
            self.assertIsNotNone(queue.add("是否换路线？"))
            self.assertIsNone(queue.add("是否换路线？"))
            self.assertEqual(len(queue.entries()), 1)

    def test_human_answer_is_read_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = HumanQueue(Path(tmp))
            queue.add("是否换路线？", options=["A. 换", "B. 不换"])
            path = Path(tmp) / "HUMAN_QUESTIONS.md"
            path.write_text(path.read_text().replace(PLACEHOLDER, "A：换路线，目标不变"))

            reloaded = HumanQueue(Path(tmp))
            self.assertEqual(reloaded.pending(), [])
            self.assertIn("换路线", reloaded.answered()[0]["answer"])


class LeaderHumanFlagTests(unittest.TestCase):
    def test_needs_human_requires_question(self):
        with self.assertRaises(ValidationError):
            LeaderDecision(action="wait", needs_human=True)

    def test_human_fields_survive_dump(self):
        decision = LeaderDecision(
            action="wait",
            needs_human=True,
            human_question="是否放宽门槛？",
            human_options=["A. 放宽", "B. 保持"],
        )
        dumped = decision.model_dump()
        self.assertTrue(dumped["needs_human"])
        self.assertEqual(dumped["human_options"], ["A. 放宽", "B. 保持"])


class LoopHumanQueueTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _loop(self.tempdir.name)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_leader_request_is_written_and_injected(self):
        self.loop._capture_human_request(
            {
                "needs_human": True,
                "human_question": "目标是否仍然以 MAE@50 为准？",
                "human_options": ["A. 是", "B. 改成 MAE@20"],
                "reason": "文档内部指标优先级不一致",
            }
        )

        text = (self.loop.workspace / "HUMAN_QUESTIONS.md").read_text()
        self.assertIn("MAE@50", text)

        context = {}
        self.loop._enrich_context(context)
        self.assertIn("MAE@50", context["open_human_questions"])
        self.assertNotIn("human_decisions", context)

    def test_answer_is_injected_after_restart(self):
        self.loop._capture_human_request(
            {"needs_human": True, "human_question": "是否换路线？", "human_options": ["A", "B"]}
        )
        path = self.loop.workspace / "HUMAN_QUESTIONS.md"
        path.write_text(path.read_text().replace(PLACEHOLDER, "A：换路线，目标不变"))

        restarted = _loop(self.tempdir.name)
        context = {}
        restarted._enrich_context(context)

        self.assertIn("human_decisions", context)
        self.assertIn("换路线", context["human_decisions"])
        self.assertNotIn("open_human_questions", context)

    def test_queue_can_be_disabled(self):
        (Path(self.tempdir.name) / "PROJECT_BRIEF.md").write_text("目标")
        disabled = ResearchLoop(
            config={
                "project": {"workspace": "workspace"},
                "agent": {"max_cycles": 1, "cooldown_interval": 0},
                "obsidian": {"enabled": False},
                "idea": {"enabled": True, "auto_extract": False},
                "human": {"enabled": False},
            },
            project_dir=self.tempdir.name,
        )
        self.assertIsNone(disabled._ask_human("是否放宽门槛？"))
        self.assertFalse((disabled.workspace / "HUMAN_QUESTIONS.md").exists())


if __name__ == "__main__":
    unittest.main()
