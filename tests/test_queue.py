import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from core.agents import LeaderDecision
from core.loop import ResearchLoop
from core.queue import TrainingQueue

OK_SCRIPT = """
import json
import sys

value = float(sys.argv[1])
path = sys.argv[2]
with open(path, "w") as handle:
    json.dump({"status": "ok", "metrics": {"score": value}}, handle)
"""


def _loop(tmp, **experiment):
    project = Path(tmp)
    (project / "PROJECT_BRIEF.md").write_text(
        "---\nobjective: \"目标\"\nmetrics: [score]\n---\n\n正文"
    )
    config = {
        "project": {"workspace": "workspace"},
        "agent": {"max_cycles": 1, "cooldown_interval": 0},
        "obsidian": {"enabled": False},
        "idea": {"enabled": True, "auto_extract": False},
        "ledger": {"enabled": True, "metric_key": "score", "metric_direction": "higher_better"},
        "verdict": {"enabled": True, "llm_judge": False, "min_delta": 0.0},
        "monitor": {"poll_interval": 0.2},
        "experiment": {
            "max_parallel": 1,
            "max_runtime_hours": 0,
            "log_stale_minutes": 0,
            **experiment,
        },
    }
    return ResearchLoop(config=config, project_dir=str(project))


class QueueSemanticsTests(unittest.TestCase):
    def test_add_dedupe_and_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = TrainingQueue(Path(tmp), max_items=5)
            first = queue.add("a", "python train.py --lr 0.1", "logs/a.log", "result_a.json")
            self.assertEqual(first["id"], "T1")
            self.assertIsNone(queue.add("a2", "python train.py --lr 0.1", "logs/a2.log", "result_a2.json"))
            self.assertEqual(len(queue.pending()), 1)

            reloaded = TrainingQueue(Path(tmp), max_items=5)
            self.assertEqual(len(reloaded.items()), 1)
            self.assertEqual(reloaded.pending()[0]["name"], "a")

    def test_order_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = TrainingQueue(Path(tmp))
            for index in range(3):
                queue.add(f"run{index}", f"python train.py --seed {index}", f"logs/{index}.log")
            self.assertEqual([i["name"] for i in queue.pending()], ["run0", "run1", "run2"])

    def test_cap_blocks_overfill(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = TrainingQueue(Path(tmp), max_items=2)
            self.assertIsNotNone(queue.add("a", "cmd a", "logs/a.log"))
            self.assertIsNotNone(queue.add("b", "cmd b", "logs/b.log"))
            self.assertIsNone(queue.add("c", "cmd c", "logs/c.log"))


class QueueExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.loop = _loop(self.tempdir.name)
        self.loop.execution_backend.write_file("run_ok.py", OK_SCRIPT)
        self.loop.execution_backend.write_file("run_slow.py", "import time\ntime.sleep(30)\n")

    def tearDown(self):
        for item in self.loop.queue.running():
            if item.get("pid"):
                self.loop.execution_backend.terminate(int(item["pid"]))
        self.tempdir.cleanup()

    def test_two_items_run_and_are_judged_individually(self):
        python = sys.executable
        self.loop.queue.add(
            "a", f"{python} run_ok.py 0.91 result_a.json", "logs/a.log", "result_a.json"
        )
        self.loop.queue.add(
            "b", f"{python} run_ok.py 0.93 result_b.json", "logs/b.log", "result_b.json"
        )

        result = self.loop._run_queue()

        self.assertEqual(len(result["queue_results"]), 2)
        self.assertTrue(all(r["status"] == "done" for r in result["queue_results"]))
        self.assertTrue(all(r["verdict"] for r in result["queue_results"]))
        self.assertEqual(self.loop.queue.pending(), [])
        merged = {r["name"]: r["metrics"].get("score") for r in result["queue_results"]}
        self.assertAlmostEqual(merged["a"], 0.91)
        self.assertAlmostEqual(merged["b"], 0.93)
        # 每项契约独立归档、随后清空，互不覆盖
        for name in ("T1", "T2"):
            self.assertTrue((self.loop.workspace / "results" / f"cycle_0_{name}.json").exists())
        self.assertEqual(
            (self.loop.workspace / "result_a.json").read_text().strip(), "{}"
        )

    def test_timeout_kills_and_marks_item(self):
        self.loop._experiment_cfg["max_runtime_hours"] = 0.0001  # 0.36s
        self.loop.queue.add("slow", f"{sys.executable} run_slow.py", "logs/slow.log")

        result = self.loop._run_queue()

        item = result["queue_results"][0]
        self.assertEqual(item["status"], "timeout")
        self.assertIn("max_runtime_hours", item["reason"])

    def test_max_parallel_limits_started_processes(self):
        self.loop.queue.add("s1", f"{sys.executable} run_slow.py 1", "logs/s1.log")
        self.loop.queue.add("s2", f"{sys.executable} run_slow.py 2", "logs/s2.log")

        self.loop._fill_queue_slots(1)
        self.assertEqual(len(self.loop.queue.running()), 1)
        self.assertEqual(len(self.loop.queue.pending()), 1)

        self.loop._fill_queue_slots(2)
        self.assertEqual(len(self.loop.queue.running()), 2)

    def test_dead_running_item_is_recovered_on_restart(self):
        item = self.loop.queue.add("dead", "python nothing.py", "logs/dead.log")
        self.loop.queue.mark_running(item["id"], 999999)

        self.loop._resume_queue()

        recovered = self.loop.queue.get(item["id"])
        self.assertEqual(recovered["status"], "failed")
        self.assertTrue(recovered["judged"])


class LeaderBatchTests(unittest.TestCase):
    def test_batch_decision_does_not_need_single_task(self):
        decision = LeaderDecision(
            action="experiment",
            experiments=[{"name": "a", "task": "run a"}, {"task": "run b"}],
        )
        self.assertEqual(len(decision.experiments), 2)

    def test_empty_batch_still_requires_task(self):
        with self.assertRaises(ValidationError):
            LeaderDecision(action="experiment", task="  ")

    def test_batch_item_requires_task(self):
        with self.assertRaises(ValidationError):
            LeaderDecision(action="experiment", experiments=[{"name": "a"}])

    def test_batch_task_text_mentions_enqueue(self):
        loop = None
        with tempfile.TemporaryDirectory() as tmp:
            loop = _loop(tmp)
            text = loop._batch_task_text(
                "overall", [{"name": "a", "task": "run a", "success_criteria": "ok"}]
            )
        self.assertIn("enqueue_experiment", text)
        self.assertIn("run a", text)
        self.assertIn("name: a", text)


if __name__ == "__main__":
    unittest.main()
