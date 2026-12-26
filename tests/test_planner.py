import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from core import workspace_snapshot
from core.agents import LeaderDecision
from core.loop import ResearchLoop
from core.planner import (
    TaskPlanner,
    parse_plan,
    repo_view,
    self_satisfying_check,
    single_step_plan,
)

GOOD_PLAN = {
    "steps": [
        {"id": 1, "title": "write trainer", "action": "add a trainer entrypoint",
         "files": ["scripts/train.py"], "artifact": "scripts/train.py",
         "verify": f"{sys.executable} -c 'import scripts.train'"},
        {"id": 2, "title": "tests", "action": "add a test",
         "files": ["tests/test_train.py"], "artifact": "tests/test_train.py",
         "verify": "true", "depends_on": [1]},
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
        self.assertEqual(plan["steps"][0]["files"], ["scripts/train.py"])
        self.assertEqual(plan["steps"][1]["depends_on"], [1])
        self.assertFalse(plan["steps"][0]["gpu"])

    def test_plan_wrapped_in_object_is_accepted(self):
        plan, error = parse_plan(json.dumps({"plan": GOOD_PLAN}))
        self.assertEqual(error, "")
        self.assertEqual(len(plan["steps"]), 2)

    def test_code_level_rejections(self):
        six_steps = [
            {"id": index, "title": "t", "files": ["a.py"], "verify": "true"}
            for index in range(1, 7)
        ]
        cases = [
            ({"steps": six_steps}, "超过上限"),
            ({"steps": [{"title": "t", "files": ["/etc/passwd"], "verify": "true"}]},
             "相对路径"),
            ({"steps": [{"title": "t", "files": ["../escape.py"], "verify": "true"}]},
             "相对路径"),
            ({"steps": [{"title": "t", "files": ["a.py"]}]}, "verify"),
            ({"steps": [{"title": "t", "files": ["a.py", "b.py", "c.py"], "verify": "true"}]},
             "超过上限"),
            ({"steps": [{"title": "t", "verify": "true"}]}, "缺少 files"),
            ({"steps": [{"title": "t", "files": ["a.py"], "verify": "true",
                         "depends_on": [9]}]}, "不存在的步骤"),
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
        step = {"files": ["runs/out/metrics.json"], "artifact": "",
                "verify": "test -f runs/out/metrics.json"}
        self.assertEqual(self_satisfying_check(step), "warning")
        step["verify"] = (
            "python -c 'import json; json.load(open(\"runs/out/metrics.json\"))'"
        )
        self.assertEqual(self_satisfying_check(step), "info")
        step["verify"] = "python -m pytest tests/test_eval.py -q"
        self.assertEqual(self_satisfying_check(step), "")

    def test_artifact_counts_as_own_output(self):
        step = {"files": ["scripts/train.py"], "artifact": "runs/out.json",
                "verify": "test -f runs/out.json"}
        self.assertEqual(self_satisfying_check(step), "warning")


class RepoViewTests(unittest.TestCase):
    def test_repo_map_and_top_level_are_included_and_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "REPO_MAP.md").write_text("# map\n- core/model.py\n")
            (root / "core").mkdir()
            (root / "train.py").write_text("x")
            text = repo_view(root)
            self.assertIn("REPO_MAP.md", text)
            self.assertIn("core/", text)
            self.assertIn("train.py", text)
            self.assertLessEqual(len(text), 6000)
            # 同一份内容复用缓存，不再读盘
            with patch.object(Path, "read_text", side_effect=AssertionError("re-read")):
                self.assertEqual(repo_view(root), text)

    def test_budget_is_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "REPO_MAP.md").write_text("x" * 20000)
            self.assertLessEqual(len(repo_view(root, budget=500)), 500)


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

    def test_acceptance_and_repo_view_are_passed_to_the_planner(self):
        dispatcher = FakeDispatcher([json.dumps(GOOD_PLAN)])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "REPO_MAP.md").write_text("# map\n- core/model.py\n")
            TaskPlanner(dispatcher, workspace=tmp).plan(
                "big task",
                {"inputs": ["data/a.json"], "files": ["scripts/train.py"],
                 "verify": "make check", "outputs": ["runs/out.json"],
                 "expected_artifacts": ["docs/structure/net.md"]},
            )
        prompt = dispatcher.calls[0][1]
        for text in ("data/a.json", "scripts/train.py", "make check", "runs/out.json",
                     "docs/structure/net.md", "core/model.py"):
            self.assertIn(text, prompt)
        self.assertEqual(single_step_plan("x")["steps"][0]["title"], "x")


def _planned_loop(tmp, gpu=None):
    project = Path(tmp)
    (project / "PROJECT_BRIEF.md").write_text("---\nobjective: \"目标\"\n---\n\n正文")
    config = {
        "project": {"workspace": "workspace"},
        "agent": {"max_cycles": 1, "cooldown_interval": 0},
        "obsidian": {"enabled": False},
        "idea": {"enabled": True, "auto_extract": False, "auto_plan": False},
        "ledger": {"enabled": True, "metric_key": "score", "metric_direction": "higher_better"},
        "verdict": {"enabled": True, "llm_judge": False, "min_delta": 0.0},
        "planner": {"enabled": True, "max_parallel": 4},
    }
    if gpu is not None:
        config["gpu"] = {"available": gpu}
    return ResearchLoop(config=config, project_dir=str(project))


class PlannedExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _planned_loop(self.tempdir.name)
        self.addCleanup(self.tempdir.cleanup)
        self.dispatches = []

    def _fake_dispatch(self, behaviour):
        def dispatch(agent_type, task, tool_registry, stream_log=None):
            self.dispatches.append((task, stream_log))
            behaviour(len(self.dispatches), task, stream_log)
            return {"agent": "code", "response": f"done {len(self.dispatches)}",
                    "coder_stats": {"stop_reason": "completed", "tool_calls": 2}}

        self.loop.dispatcher.dispatch_worker = dispatch

    def _write_log(self, stream_log):
        Path(stream_log).parent.mkdir(parents=True, exist_ok=True)
        Path(stream_log).write_text("{}\n")

    def test_steps_retry_skip_and_report(self):
        steps = GOOD_PLAN["steps"] + [
            {"id": 3, "title": "report", "action": "write report",
             "files": ["docs/report.md"], "artifact": "docs/report.md",
             "verify": "true", "depends_on": [2]},
        ]

        def behaviour(n, task, stream_log):
            if "Step 1 of" in task:
                self.loop.execution_backend.write_file(
                    "scripts/train.py", "print('ok')\n"
                )
            self._write_log(stream_log)

        self._fake_dispatch(behaviour)
        planned = {"steps": steps, "degraded": False}
        with patch.object(TaskPlanner, "plan", return_value=planned):
            result = self.loop._execute({"task": "big task", "hypothesis": "h"})

        # 1 + 2 次重试 + 3 被跳过（不派发）
        self.assertEqual(len(self.dispatches), 3)
        self.assertIn("skeleton", self.dispatches[2][0])
        self.assertIn("Step 2 of", self.dispatches[2][0])
        summary = result["plan_summary"]
        self.assertEqual((summary["done"], summary["failed"], summary["skipped"]), (1, 1, 1))
        report = json.loads((self.loop.workspace / summary["path"]).read_text())
        self.assertEqual([s["status"] for s in report["steps"]], ["done", "failed", "skipped"])
        self.assertEqual(report["steps"][0]["artifacts"], ["scripts/train.py"])
        self.assertEqual(len(report["steps"][1]["attempts"]), 2)
        self.assertEqual(report["steps"][2]["reason"], "依赖的步骤未完成：2")
        self.assertTrue((self.loop.workspace / report["steps"][0]["log"]).exists())

    def test_verify_failure_marks_step_failed_and_flags_self_check(self):
        plan = {"steps": [{"id": 1, "title": "t", "action": "a", "files": ["out.json"],
                           "artifact": "out.json", "verify": "test -f out.json; false"}],
                "degraded": False}

        def behaviour(n, task, stream_log):
            self.loop.execution_backend.write_file("out.json", "{}")
            self._write_log(stream_log)

        self._fake_dispatch(behaviour)
        with patch.object(TaskPlanner, "plan", return_value=plan):
            result = self.loop._execute({"task": "t"})

        report = json.loads((self.loop.workspace / result["plan_summary"]["path"]).read_text())
        self.assertEqual(report["steps"][0]["status"], "failed")
        self.assertEqual(report["steps"][0]["self_check"], "warning")
        self.assertIn("验收命令未通过", report["steps"][0]["reason"])

    def test_blocked_verify_command_is_not_run(self):
        plan = {"steps": [{"id": 1, "title": "t", "action": "a", "files": ["a.py"],
                           "verify": "sudo make"}], "degraded": False}

        def behaviour(n, task, stream_log):
            self.loop.execution_backend.write_file("a.py", "x")
            self._write_log(stream_log)

        self._fake_dispatch(behaviour)
        with patch.object(TaskPlanner, "plan", return_value=plan), patch.object(
            self.loop.execution_backend, "run_command"
        ) as run:
            self.loop._execute({"task": "t"})
        run.assert_not_called()

    def test_batch_experiments_and_other_agents_skip_planner(self):
        self._fake_dispatch(
            lambda n, task, log: self._write_log(log) if log is not None else None
        )
        with patch.object(TaskPlanner, "plan") as plan:
            self.loop._execute({"task": "t", "agent": "writing"})
            self.loop._execute({"task": "t", "experiments": [{"name": "a", "task": "run a"}]})
        plan.assert_not_called()
        self.assertEqual(self.dispatches[1][0].count("name: a"), 1)

    def test_step_metrics_are_collected_without_a_training_run(self):
        plan = {"steps": [{"id": 1, "title": "eval", "action": "score the model",
                           "files": ["result.json"], "artifact": "result.json",
                           "verify": "true"}], "degraded": False}

        def behaviour(n, task, stream_log):
            self.loop.execution_backend.write_file(
                "result.json", json.dumps({"status": "ok", "metrics": {"score": 0.87}})
            )
            self._write_log(stream_log)

        self._fake_dispatch(behaviour)
        with patch.object(TaskPlanner, "plan", return_value=plan):
            result = self.loop._execute({"task": "t"})

        self.assertAlmostEqual(result["final_metrics"]["score"], 0.87)
        self.assertEqual(result["metric_sources"], ["result.json"])

    def test_structure_doc_missing_is_reported_not_blocking(self):
        plan = {"steps": [{"id": 1, "title": "model", "action": "add a module",
                           "files": ["model/net.py"], "artifact": "model/net.py",
                           "verify": "true"}], "degraded": False}

        def behaviour(n, task, stream_log):
            self.loop.execution_backend.write_file("model/net.py", "class Net: pass\n")
            self._write_log(stream_log)

        self._fake_dispatch(behaviour)
        with patch.object(TaskPlanner, "plan", return_value=plan):
            result = self.loop._execute({"task": "t"})

        report = json.loads((self.loop.workspace / result["plan_summary"]["path"]).read_text())
        self.assertEqual(report["steps"][0]["status"], "done")
        self.assertEqual(report["steps"][0]["structure_doc_missing"], "model/net.py")
        self.assertEqual(
            self.loop._load_state()["pending_structure_docs"], ["model/net.py"]
        )

    def test_structure_doc_written_in_the_same_step_is_accepted(self):
        plan = {"steps": [{"id": 1, "title": "model", "action": "add a module",
                           "files": ["model/net.py", "docs/structure/net.md"],
                           "artifact": "model/net.py", "verify": "true"}],
                "degraded": False}

        def behaviour(n, task, stream_log):
            self.loop.execution_backend.write_file("model/net.py", "class Net: pass\n")
            self.loop.execution_backend.write_file(
                "docs/structure/net.md", "# Net\n"
            )
            self._write_log(stream_log)

        self._fake_dispatch(behaviour)
        with patch.object(TaskPlanner, "plan", return_value=plan):
            result = self.loop._execute({"task": "t"})

        report = json.loads((self.loop.workspace / result["plan_summary"]["path"]).read_text())
        self.assertEqual(report["steps"][0]["structure_doc_missing"], "")

    def test_log_paths_are_unique_under_concurrency(self):
        paths = set()
        for _ in range(5):
            paths.add(
                self.loop._reserve_log_path(
                    self.loop.workspace / "runs" / "_harness", "same_stem"
                ).name
            )
        self.assertEqual(len(paths), 5)
        self.assertTrue(all(name.startswith("same_stem") for name in paths))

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


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _planned_loop(self.tempdir.name)
        self.addCleanup(self.tempdir.cleanup)

    def _step(self, sid, files, depends=(), gpu=False):
        return {"id": sid, "title": f"s{sid}", "action": "", "files": list(files),
                "artifact": "", "verify": "true", "gpu": gpu,
                "depends_on": list(depends)}

    def test_dependencies_and_file_conflicts_shape_the_batches(self):
        steps = [
            self._step(1, ["a.py"]),
            self._step(2, ["b.py"]),
            self._step(3, ["a.py"]),          # 与 1 碰同一文件
            self._step(4, ["c.py"], [1]),     # 依赖 1
        ]
        batches = self.loop._plan_layers(steps)
        layout = [[step["id"] for step in batch] for batch in batches]
        # 1、2 独立同批；3 与 1 碰同一文件，落到下一批；4 依赖 1，排在再下一层
        self.assertEqual(layout, [[1, 2], [3], [4]])

    def test_cycle_in_dependencies_degrades_to_sequential(self):
        steps = [self._step(1, ["a.py"], [2]), self._step(2, ["b.py"], [1])]
        batches = self.loop._plan_layers(steps)
        self.assertEqual([[step["id"] for step in batch] for batch in batches],
                         [[1], [2]])

    def test_gpu_steps_are_separated_when_the_gpu_is_busy(self):
        steps = [self._step(1, ["a.py"]), self._step(2, ["b.py"], gpu=True),
                 self._step(3, ["c.py"])]
        idle = self.loop._plan_layers(steps, gpu_busy=False)
        self.assertEqual([[step["id"] for step in batch] for batch in idle], [[1, 2, 3]])
        busy = self.loop._plan_layers(steps, gpu_busy=True)
        layout = [[step["id"] for step in batch] for batch in busy]
        self.assertEqual(layout[0], [1, 3])
        self.assertEqual(layout[1], [2])


class GpuSchedulingTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def _setup(self, gpu, plan):
        loop = _planned_loop(self.tempdir.name, gpu=gpu)
        dispatches = []

        def dispatch(agent_type, task, tool_registry, stream_log=None):
            dispatches.append(task)
            for path in ("a.py", "out.json"):
                if path in task:
                    loop.execution_backend.write_file(path, "x\n")
            Path(stream_log).parent.mkdir(parents=True, exist_ok=True)
            Path(stream_log).write_text("{}\n")
            return {"agent": "code", "response": "ok", "coder_stats": {}}

        loop.dispatcher.dispatch_worker = dispatch
        patcher = patch.object(TaskPlanner, "plan", return_value={"steps": plan,
                                                                "degraded": False})
        patcher.start()
        self.addCleanup(patcher.stop)
        return loop, dispatches

    def test_gpu_step_is_deferred_not_failed_when_the_gpu_is_busy(self):
        plan = [
            {"id": 1, "title": "cpu", "action": "write a.py", "files": ["a.py"],
             "artifact": "a.py", "verify": "true"},
            {"id": 2, "title": "train", "action": "start training", "files": ["out.json"],
             "artifact": "out.json", "verify": "true", "gpu": True},
        ]
        loop, dispatches = self._setup(gpu=True, plan=plan)
        loop.queue.running = lambda: [{"id": "T1"}]
        result = loop._execute({"task": "t"})

        report = json.loads((loop.workspace / result["plan_summary"]["path"]).read_text())
        statuses = [step["status"] for step in report["steps"]]
        self.assertEqual(statuses, ["done", "deferred_gpu_busy"])
        self.assertEqual(len(dispatches), 1)
        self.assertEqual(result["deferred_steps"][0]["id"], 2)
        self.assertEqual(report["summary"]["failed"], 0)

    def test_dependent_step_follows_the_deferral(self):
        plan = [
            {"id": 1, "title": "train", "action": "start training", "files": ["out.json"],
             "artifact": "out.json", "verify": "true", "gpu": True},
            {"id": 2, "title": "eval", "action": "evaluate", "files": ["a.py"],
             "artifact": "a.py", "verify": "true", "depends_on": [1]},
        ]
        loop, dispatches = self._setup(gpu=True, plan=plan)
        loop.queue.running = lambda: [{"id": "T1"}]
        result = loop._execute({"task": "t"})

        report = json.loads((loop.workspace / result["plan_summary"]["path"]).read_text())
        self.assertEqual([step["status"] for step in report["steps"]],
                         ["deferred_gpu_busy", "deferred_gpu_busy"])
        self.assertEqual(dispatches, [])

    def test_deferred_step_runs_when_the_gpu_frees_up(self):
        plan = [{"id": 1, "title": "train", "action": "start training",
                 "files": ["out.json"], "artifact": "out.json", "verify": "true",
                 "gpu": True}]
        loop, dispatches = self._setup(gpu=True, plan=plan)
        calls = {"n": 0}

        def running():
            calls["n"] += 1
            return [{"id": "T1"}] if calls["n"] <= 2 else []

        loop.queue.running = running
        result = loop._execute({"task": "t"})

        report = json.loads((loop.workspace / result["plan_summary"]["path"]).read_text())
        self.assertEqual(report["steps"][0]["status"], "done")
        self.assertEqual(result["deferred_steps"], [])

    def test_machine_without_gpu_never_defers(self):
        plan = [{"id": 1, "title": "train", "action": "start training",
                 "files": ["out.json"], "artifact": "out.json", "verify": "true",
                 "gpu": True}]
        loop, dispatches = self._setup(gpu=False, plan=plan)
        loop.queue.running = lambda: [{"id": "T1"}]
        result = loop._execute({"task": "t"})

        report = json.loads((loop.workspace / result["plan_summary"]["path"]).read_text())
        self.assertEqual(report["steps"][0]["status"], "done")
        self.assertTrue(report["gpu_available"] is False)
        self.assertEqual(len(dispatches), 1)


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

    def test_pending_structure_docs_are_injected(self):
        self.loop._update_state({"pending_structure_docs": ["model/net.py"]})
        context = {}
        self.loop._enrich_context(context)
        self.assertIn("model/net.py", context["pending_structure_docs"])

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
        self.assertIn("59 分", message)


class MultiExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _planned_loop(self.tempdir.name)
        self.addCleanup(self.tempdir.cleanup)
        self.loop._monitor_experiment = lambda item: {
            "status": "completed", "log_tail": f"log {item['pid']}", "metrics": {},
        }

    def test_each_experiment_is_judged_and_archived_separately(self):
        self.loop.execution_backend.write_file(
            "result_a.json", json.dumps({"status": "ok", "metrics": {"score": 0.91}})
        )
        self.loop.execution_backend.write_file(
            "result_b.json", json.dumps({"status": "ok", "metrics": {"score": 0.93}})
        )
        execute = {
            "experiment_launched": True,
            "experiments": [
                {"pid": 11, "log_file": "a.log", "result_file": "result_a.json"},
                {"pid": 22, "log_file": "b.log", "result_file": "result_b.json"},
            ],
        }

        self.loop._monitor_and_judge(execute)

        self.assertEqual(execute["experiment_status"], "batch")
        self.assertEqual(len(execute["verdicts"]), 2)
        self.assertAlmostEqual(execute["final_metrics"]["score"], 0.93)
        for name in ("cycle_0_11.json", "cycle_0_22.json"):
            self.assertTrue((self.loop.workspace / "results" / name).exists(), name)

    def test_single_pid_still_works(self):
        self.loop.execution_backend.write_file(
            "result.json", json.dumps({"status": "ok", "metrics": {"score": 0.8}})
        )
        execute = {"experiment_launched": True, "pid": 33, "log_file": "c.log"}

        self.loop._monitor_and_judge(execute)

        self.assertEqual(execute["experiment_status"], "completed")
        self.assertAlmostEqual(execute["final_metrics"]["score"], 0.8)
        self.assertTrue(
            (self.loop.workspace / "results" / "cycle_0_33.json").exists()
        )


if __name__ == "__main__":
    unittest.main()
