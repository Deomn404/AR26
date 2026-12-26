import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from core.agents import LeaderDecision
from core.loop import ResearchLoop
from core.planner import TaskPlanner, parse_plan, self_satisfying_check, single_step_plan
from core import workspace_snapshot

GOOD_PLAN = {
    "steps": [
        {"id": 1, "title": "write trainer", "file": "scripts/train.py",
         "verify": f"{sys.executable} -c 'import scripts.train'"},
        {"id": 2, "title": "tests", "file": "tests/test_train.py",
         "verify": "python -m pytest tests/test_train.py -q", "depends_on": [1]},
    ]
}


class FakeDispatcher:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user, role="guard"):
        self.calls.append((system, user, role))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class PlanValidationTests(unittest.TestCase):
    def test_valid_plan_is_normalized(self):
        plan, error = parse_plan(json.dumps(GOOD_PLAN))
        self.assertEqual(error, "")
        self.assertEqual(len(plan["steps"]), 2)
        self.assertFalse(plan["degraded"])
        self.assertEqual(plan["steps"][1]["depends_on"], [1])

    def test_plan_wrapped_in_object_is_accepted(self):
        plan, error = parse_plan(json.dumps({"plan": GOOD_PLAN}))
        self.assertEqual(error, "")
        self.assertEqual(len(plan["steps"]), 2)

    def test_code_level_rejections(self):
        six_steps = [
            {"id": index, "title": "t", "file": "a.py", "verify": "true"}
            for index in range(1, 7)
        ]
        cases = [
            ({"steps": six_steps}, "超过上限"),
            ({"steps": [{"title": "t", "file": "/etc/passwd", "verify": "true"}]}, "相对路径"),
            ({"steps": [{"title": "t", "file": "../escape.py", "verify": "true"}]}, "相对路径"),
            ({"steps": [{"title": "t", "file": "a.py"}]}, "verify"),
            ({"steps": [{"title": "t", "file": "a.py", "verify": "true", "depends_on": [9]}]},
             "不存在的步骤"),
            ({"steps": []}, "steps"),
        ]
        for plan, expected in cases:
            with self.subTest(plan=plan):
                _, error = parse_plan(json.dumps(plan))
                self.assertIn(expected, error)

    def test_no_json_is_an_error(self):
        self.assertEqual(parse_plan("no json here")[1], "未找到 JSON 对象")


class SelfSatisfyingCheckTests(unittest.TestCase):
    def test_levels(self):
        step = {"file": "runs/out/metrics.json", "verify": "test -f runs/out/metrics.json"}
        self.assertEqual(self_satisfying_check(step), "warning")
        step["verify"] = "python -c 'import json; json.load(open(\"runs/out/metrics.json\"))'"
        self.assertEqual(self_satisfying_check(step), "info")
        step["verify"] = "python -m pytest tests/test_eval.py -q"
        self.assertEqual(self_satisfying_check(step), "")


class TaskPlannerTests(unittest.TestCase):
    def test_invalid_plan_is_replanned_once(self):
        dispatcher = FakeDispatcher(["not json", json.dumps(GOOD_PLAN)])
        plan = TaskPlanner(dispatcher).plan("big task")
        self.assertEqual(len(plan["steps"]), 2)
        self.assertEqual(len(dispatcher.calls), 2)
        self.assertEqual(dispatcher.calls[0][2], "planner")

    def test_still_invalid_degrades_to_single_step(self):
        dispatcher = FakeDispatcher(["not json", "still not json"])
        plan = TaskPlanner(dispatcher).plan("big task")
        self.assertTrue(plan["degraded"])
        self.assertEqual(len(plan["steps"]), 1)
        self.assertEqual(plan["steps"][0]["verify"], "")

    def test_llm_failure_degrades_without_retry(self):
        dispatcher = FakeDispatcher([RuntimeError("api down")])
        plan = TaskPlanner(dispatcher).plan("big task")
        self.assertTrue(plan["degraded"])
        self.assertEqual(len(dispatcher.calls), 1)

    def test_acceptance_is_passed_verbatim(self):
        dispatcher = FakeDispatcher([json.dumps(GOOD_PLAN)])
        TaskPlanner(dispatcher).plan(
            "big task", {"inputs": ["data/a.json"], "files": ["scripts/train.py"],
                         "verify": "make check", "outputs": ["runs/out.json"]}
        )
        prompt = dispatcher.calls[0][1]
        for text in ("data/a.json", "scripts/train.py", "make check", "runs/out.json"):
            self.assertIn(text, prompt)
        self.assertEqual(single_step_plan("x")["steps"][0]["title"], "x")


def _planned_loop(tmp):
    project = Path(tmp)
    (project / "PROJECT_BRIEF.md").write_text("---\nobjective: \"目标\"\n---\n\n正文")
    config = {
        "project": {"workspace": "workspace"},
        "agent": {"max_cycles": 1, "cooldown_interval": 0},
        "obsidian": {"enabled": False},
        "idea": {"enabled": True, "auto_extract": False, "auto_plan": False},
        "ledger": {"enabled": False},
        "verdict": {"enabled": False},
        "planner": {"enabled": True},
    }
    return ResearchLoop(config=config, project_dir=str(project))


class PlannedExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _planned_loop(self.tempdir.name)
        self.addCleanup(self.tempdir.cleanup)

    def _fake_dispatch(self, behaviour):
        self.dispatches = []

        def dispatch(agent_type, task, tool_registry, stream_log=None):
            self.dispatches.append(task)
            behaviour(len(self.dispatches), task, stream_log)
            return {"agent": "code", "response": f"done {len(self.dispatches)}",
                    "coder_stats": {"stop_reason": "completed", "tool_calls": 2}}

        self.loop.dispatcher.dispatch_worker = dispatch

    def test_steps_retry_skip_and_report(self):
        three = GOOD_PLAN["steps"] + [
            {"id": 3, "title": "report", "file": "docs/report.md",
             "verify": "test -f docs/report.md", "depends_on": [2]},
        ]

        def behaviour(n, task, stream_log):
            # 步骤 1：写出主文件并通过验收；步骤 2：两次都没有任何改动。
            if "Step 1 of" in task:
                self.loop.execution_backend.write_file("scripts/train.py", "print('ok')\n")
            Path(stream_log).parent.mkdir(parents=True, exist_ok=True)
            Path(stream_log).write_text("{}\n")

        self._fake_dispatch(behaviour)
        with patch.object(TaskPlanner, "plan", return_value={"steps": three, "degraded": False}):
            result = self.loop._execute({"task": "big task", "hypothesis": "h"})

        # 1 + 2 次重试 + 3 被跳过（不派发）
        self.assertEqual(len(self.dispatches), 3)
        self.assertIn("skeleton", self.dispatches[2])
        self.assertIn("Step 2 of", self.dispatches[2])
        summary = result["plan_summary"]
        self.assertEqual((summary["done"], summary["failed"], summary["skipped"]), (1, 1, 1))
        report = json.loads((self.loop.workspace / summary["path"]).read_text())
        self.assertEqual([s["status"] for s in report["steps"]], ["done", "failed", "skipped"])
        self.assertEqual(report["steps"][0]["artifacts"], ["scripts/train.py"])
        self.assertEqual(len(report["steps"][1]["attempts"]), 2)
        self.assertEqual(report["steps"][2]["reason"], "依赖的步骤未完成：2")
        self.assertTrue((self.loop.workspace / report["steps"][0]["log"]).exists())

    def test_verify_failure_marks_step_failed_and_flags_self_check(self):
        plan = {"steps": [{"id": 1, "title": "t", "file": "out.json",
                           "verify": "test -f out.json; false"}], "degraded": False}

        def behaviour(n, task, stream_log):
            self.loop.execution_backend.write_file("out.json", "{}")

        self._fake_dispatch(behaviour)
        with patch.object(TaskPlanner, "plan", return_value=plan):
            result = self.loop._execute({"task": "t"})

        report = json.loads((self.loop.workspace / result["plan_summary"]["path"]).read_text())
        self.assertEqual(report["steps"][0]["status"], "failed")
        self.assertEqual(report["steps"][0]["self_check"], "warning")
        self.assertIn("验收命令未通过", report["steps"][0]["reason"])

    def test_blocked_verify_command_is_not_run(self):
        plan = {"steps": [{"id": 1, "title": "t", "file": "a.py", "verify": "sudo make"}],
                "degraded": False}

        def behaviour(n, task, stream_log):
            self.loop.execution_backend.write_file("a.py", "x")

        self._fake_dispatch(behaviour)
        with patch.object(TaskPlanner, "plan", return_value=plan), patch.object(
            self.loop.execution_backend, "run_command"
        ) as run:
            self.loop._execute({"task": "t"})
        run.assert_not_called()

    def test_batch_experiments_and_other_agents_skip_planner(self):
        self._fake_dispatch(lambda n, task, log: None)
        with patch.object(TaskPlanner, "plan") as plan:
            self.loop._execute({"task": "t", "agent": "writing"})
            self.loop._execute({"task": "t", "experiments": [{"name": "a", "task": "run a"}]})
        plan.assert_not_called()
        self.assertEqual(self.dispatches[1].count("name: a"), 1)

    def test_snapshot_ignores_harness_files(self):
        root = Path(self.tempdir.name) / "ws"
        (root / "runs" / "_harness").mkdir(parents=True)
        (root / "src" / "__pycache__").mkdir(parents=True)
        (root / "queue.json").write_text("{}")
        (root / "runs" / "_harness" / "x.json").write_text("{}")
        (root / "src" / "__pycache__" / "m.pyc").write_text("")
        before = workspace_snapshot.snapshot(root)
        (root / "queue.json").write_text("{1}")
        (root / "src" / "a.py").write_text("print(1)")
        time.sleep(0.01)
        (root / "src" / "a.py").write_text("print(2)")
        after = workspace_snapshot.snapshot(root)
        self.assertEqual(before, {})
        changes = workspace_snapshot.diff(before, after)
        self.assertEqual(changes["added"], ["src/a.py"])
        self.assertTrue(workspace_snapshot.has_changes(changes))


class LeaderContextTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _planned_loop(self.tempdir.name)
        self.addCleanup(self.tempdir.cleanup)

    def test_recent_result_contracts_are_injected(self):
        self.loop.execution_backend.write_file("results/cycle_18.json", json.dumps(
            {"status": "ok", "metrics": {"Ref-MAE": 0.014831, "Ref-IoU": 0.6819}}))
        self.loop.execution_backend.write_file("results/cycle_19_T1.json", json.dumps(
            {"status": "crashed", "metrics": {"Ref-MAE": 0.013}}))
        self.loop.execution_backend.write_file("results/cycle_17.json", "{}")
        self.loop.execution_backend.write_file("results/notes.txt", "x")

        text = self.loop._recent_result_contracts(limit=3)

        self.assertIn("Cycle 18 (cycle_18.json): Ref-MAE=0.014831, Ref-IoU=0.6819", text)
        self.assertIn("Cycle 19 (cycle_19_T1.json): Ref-MAE=0.013 [status=crashed]", text)
        self.assertNotIn("Cycle 17", text)

        context = {}
        self.loop._enrich_context(context)
        self.assertEqual(context["recent_result_contracts"], text)

    def test_analysis_and_roadmap_reach_memory_and_next_context(self):
        self.loop._remember_leader_analysis({
            "analysis": "Ref-MAE=0.01483 (Δ -0.0002)", "roadmap": "1. baseline 【本轮】\n2. ablation",
        })
        self.assertIn("Ref-MAE=0.01483", self.loop.memory.get_log())
        context = {}
        self.loop._enrich_context(context)
        self.assertIn("【本轮】", context["previous_roadmap"])

    def test_decision_model_accepts_new_fields(self):
        decision = LeaderDecision(
            action="experiment", task="t", analysis="a", roadmap="r",
            acceptance={"inputs": ["a"], "files": ["b"], "verify": "true", "outputs": ["c"]},
        )
        self.assertEqual(decision.acceptance["verify"], "true")
        self.assertEqual(LeaderDecision(action="wait").roadmap, "")

    def test_throttle_wait_is_announced(self):
        now = time.time()
        self.loop.max_cycles_per_hour = 3
        self.loop._save_cycle_times([now - 60, now - 50, now - 40])
        message = ResearchLoop._throttle_message(self.loop._throttle_wait())
        self.assertIn("限流等待", message)
        self.assertIn("59 分", message)  # 最早一轮是 1 分钟前启动的，约 59 分钟后放行


if __name__ == "__main__":
    unittest.main()
