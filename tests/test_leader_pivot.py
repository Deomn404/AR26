import tempfile
import unittest
from pathlib import Path

from core import alignment
from core.agents import LeaderDecision
from core.brief import parse_brief
from core.loop import ResearchLoop


class LeaderPivotPromptTests(unittest.TestCase):
    def test_leader_prompt_grants_route_pivot_without_changing_goal(self):
        text = (Path(__file__).parent.parent / "agents" / "leader.md").read_text()
        self.assertIn("Route Pivot", text)
        self.assertIn("pivot_reason", text)
        self.assertIn("FIXED", text)

    def test_decision_accepts_pivot_reason(self):
        decision = LeaderDecision(
            action="experiment",
            task="改用历史帧输入替代单帧重建",
            pivot_reason="连续 3 轮同一机制的 verdict 都是 noise",
        )
        self.assertIn("noise", decision.pivot_reason)


class AlignmentPivotTests(unittest.TestCase):
    def test_prompt_allows_route_pivot(self):
        self.assertIn("route pivot", alignment._SYSTEM.lower())

    def test_user_prompt_lists_all_metrics(self):
        brief = parse_brief(
            "---\nobjective: \"降低 MAE\"\nmetrics: [MAE@50, MAE@20]\n"
            "direction: lower_better\n---\n\nbody"
        )
        prompt = alignment._build_user_prompt(brief, {"action": "experiment", "task": "t"})
        self.assertIn("MAE@50 (lower_better)", prompt)
        self.assertIn("MAE@20 (lower_better)", prompt)


class RouteHintTests(unittest.TestCase):
    def test_dead_ends_trigger_route_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            (project / "PROJECT_BRIEF.md").write_text(
                "---\nobjective: \"目标\"\nmetrics: [score]\n---\n\n正文"
            )
            loop = ResearchLoop(
                config={
                    "project": {"workspace": "workspace"},
                    "agent": {"max_cycles": 1, "cooldown_interval": 0},
                    "obsidian": {"enabled": False},
                    "idea": {"enabled": True, "auto_extract": False},
                },
                project_dir=str(project),
            )
            for i in range(3):
                loop.journal.append_dead_end(f"dead end {i}")

            context = {}
            loop._enrich_context(context)

            self.assertIn("dead_ends", context)
            self.assertIn("route_hint", context)
            self.assertIn("same objective", context["route_hint"])


if __name__ == "__main__":
    unittest.main()
