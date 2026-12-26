import json
import tempfile
import unittest
from pathlib import Path

from core import judge, verdict
from core.brief import parse_brief
from core.loop import ResearchLoop

BRIEF = parse_brief("""---
objective: "把长程 MAE 降下来"
metrics: [MAE@50, MAE@20]
direction: {MAE@50: lower_better, MAE@20: lower_better}
gate: 0.1584
---

body""")

PAYLOAD = {"status": "ok", "metrics": {"MAE@50": 0.16, "MAE@20": 0.11}}


class FakeDispatcher:
    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.calls = []

    def complete(self, system, user, role="guard"):
        self.calls.append({"system": system, "user": user, "role": role})
        if self.error:
            raise self.error
        return self.reply


def mechanical(payload=PAYLOAD, baseline=0.17):
    return verdict.judge(
        payload=payload, metric_key="MAE@50", direction="lower_better", baseline=baseline
    )


class JudgeResultTests(unittest.TestCase):
    def test_llm_verdict_overrides_mechanical(self):
        dispatcher = FakeDispatcher(
            '{"verdict": "win", "gate_met": false, "metric_focus": "MAE@20", '
            '"reason": "MAE@20 明显下降", "gate_reason": "还没到 0.1584"}'
        )

        info = judge.judge_result(
            dispatcher, BRIEF, payload=PAYLOAD, mechanical=mechanical(),
            metric_key="MAE@50", recent="- cycle 1 ...", role="leader",
        )

        self.assertEqual(info["verdict"], "win")
        self.assertFalse(info["gate_met"])
        self.assertEqual(info["source"], "llm")
        self.assertEqual(info["metric_focus"], "MAE@20")
        self.assertEqual(dispatcher.calls[0]["role"], "leader")
        # prompt 里必须带上指标列表及各自方向
        self.assertIn("MAE@50 (lower_better)", dispatcher.calls[0]["user"])

    def test_invalid_verdict_falls_back(self):
        dispatcher = FakeDispatcher('{"verdict": "great"}')
        info = judge.judge_result(dispatcher, BRIEF, payload=PAYLOAD, mechanical=mechanical())
        self.assertEqual(info["verdict"], mechanical()["verdict"])
        self.assertNotEqual(info.get("source"), "llm")

    def test_llm_error_falls_back(self):
        dispatcher = FakeDispatcher(error=RuntimeError("api down"))
        info = judge.judge_result(dispatcher, BRIEF, payload=PAYLOAD, mechanical=mechanical())
        self.assertEqual(info["verdict"], mechanical()["verdict"])

    def test_missing_payload_skips_llm(self):
        dispatcher = FakeDispatcher('{"verdict": "win"}')
        mech = verdict.judge(payload=None, parse_error="missing", metric_key="MAE@50")
        info = judge.judge_result(dispatcher, BRIEF, payload=None, mechanical=mech)
        self.assertEqual(info, mech)
        self.assertEqual(dispatcher.calls, [])

    def test_non_ok_status_skips_llm(self):
        dispatcher = FakeDispatcher('{"verdict": "win"}')
        payload = {"status": "failed", "metrics": {"MAE@50": 0.1}}
        mech = verdict.judge(payload=payload, metric_key="MAE@50")
        info = judge.judge_result(dispatcher, BRIEF, payload=payload, mechanical=mech)
        self.assertEqual(info["verdict"], verdict.ERROR)
        self.assertEqual(dispatcher.calls, [])


class JudgeStub:
    def __init__(self, reply="", error=None):
        self.reply = reply
        self.error = error
        self.calls = 0

    def complete(self, system, user, role="guard"):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


class LoopLlmJudgeTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.project_dir = Path(self.tempdir.name)
        (self.project_dir / "PROJECT_BRIEF.md").write_text("""---
objective: "把长程 MAE 降下来"
metrics: [MAE@50, MAE@20]
direction: {MAE@50: lower_better, MAE@20: lower_better}
---

body""")
        self.loop = ResearchLoop(
            config={
                "project": {"workspace": "workspace"},
                "agent": {"max_cycles": 1, "cooldown_interval": 0},
                "obsidian": {"enabled": False},
                "ledger": {"enabled": True},
                "verdict": {"enabled": True, "llm_judge": True, "judge_role": "leader"},
            },
            project_dir=str(self.project_dir),
        )
        self.loop.execution_backend.write_file("result.json", json.dumps(PAYLOAD))

    def tearDown(self):
        self.tempdir.cleanup()

    def test_llm_judge_drives_verdict_and_archives(self):
        stub = JudgeStub(
            '{"verdict": "win", "gate_met": true, "reason": "两个指标同时变好"}'
        )
        self.loop.dispatcher = stub

        info = self.loop._judge_experiment()

        self.assertEqual(info["verdict"], "win")
        self.assertIs(info["gate_met"], True)
        self.assertEqual(info["source"], "llm")
        self.assertEqual(stub.calls, 1)
        # 契约被归档并清空，避免下一轮误判
        self.assertTrue(
            (self.loop.workspace / "results" / f"cycle_{self.loop.cycle_count}.json").exists()
        )
        self.assertEqual(
            self.loop.execution_backend.read_file("result.json").strip(), "{}"
        )

    def test_llm_failure_falls_back_to_mechanical(self):
        self.loop.dispatcher = JudgeStub(error=RuntimeError("api down"))

        info = self.loop._judge_experiment()

        # 无历史基线 → 机械裁决判 baseline
        self.assertEqual(info["verdict"], verdict.BASELINE)
        self.assertNotEqual(info.get("source"), "llm")

    def test_llm_judge_can_be_disabled(self):
        self.loop._verdict_cfg["llm_judge"] = False
        stub = JudgeStub('{"verdict": "win"}')
        self.loop.dispatcher = stub

        info = self.loop._judge_experiment()

        self.assertEqual(stub.calls, 0)
        self.assertEqual(info["verdict"], verdict.BASELINE)


if __name__ == "__main__":
    unittest.main()
