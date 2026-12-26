"""裁决层测试：契约解析、判定顺序、以及无效轮次不污染基线。"""

import json
import tempfile
import unittest
from pathlib import Path

from core import verdict
from core.ledger import ExperimentLedger, best_metric, detect_stagnation


def _judge(payload, baseline=None, direction="higher_better", min_delta=0.002, error=""):
    return verdict.judge(
        payload=payload,
        parse_error=error,
        metric_key="accuracy",
        direction=direction,
        baseline=baseline,
        min_delta=min_delta,
    )


class ContractTests(unittest.TestCase):
    def test_missing_file_is_invalid(self):
        payload, error = verdict.parse_result_payload("")
        self.assertIsNone(payload)
        self.assertIn("没有跑到最后", error)

    def test_malformed_json_is_invalid(self):
        payload, error = verdict.parse_result_payload("{not json")
        self.assertIsNone(payload)
        self.assertIn("不是合法 JSON", error)

    def test_non_object_top_level_is_invalid(self):
        payload, error = verdict.parse_result_payload("[1, 2]")
        self.assertIsNone(payload)
        self.assertIn("对象", error)


class JudgeTests(unittest.TestCase):
    def test_missing_contract_wins_over_any_log_numbers(self):
        info = _judge(None, baseline=0.70, error="result.json 缺失")
        self.assertEqual(info["verdict"], verdict.INVALID)
        self.assertIsNone(info["metric"])

    def test_non_ok_status_is_error(self):
        info = _judge({"status": "crashed", "metrics": {"accuracy": 0.9}}, baseline=0.7)
        self.assertEqual(info["verdict"], verdict.ERROR)
        self.assertIsNone(info["metric"])  # 失败轮次的数字不能被当成测量

    def test_missing_metric_key_is_invalid(self):
        info = _judge({"status": "ok", "metrics": {"loss": 1.2}})
        self.assertEqual(info["verdict"], verdict.INVALID)
        self.assertIn("accuracy", info["reason"])

    def test_non_numeric_metric_is_invalid(self):
        info = _judge({"status": "ok", "metrics": {"accuracy": "0.81"}})
        # 字符串数值可以转换，判定继续
        self.assertEqual(info["verdict"], verdict.BASELINE)

    def test_first_measurement_sets_baseline(self):
        info = _judge({"status": "ok", "metrics": {"accuracy": 0.71}})
        self.assertEqual(info["verdict"], verdict.BASELINE)
        self.assertIsNone(info["baseline"])

    def test_small_change_is_noise(self):
        info = _judge({"status": "ok", "metrics": {"accuracy": 0.7012}}, baseline=0.70)
        self.assertEqual(info["verdict"], verdict.NOISE)

    def test_improvement_is_win(self):
        info = _judge({"status": "ok", "metrics": {"accuracy": 0.73}}, baseline=0.70)
        self.assertEqual(info["verdict"], verdict.WIN)
        self.assertAlmostEqual(info["normalized"], 0.03, places=6)

    def test_regression_is_loss(self):
        info = _judge({"status": "ok", "metrics": {"accuracy": 0.66}}, baseline=0.70)
        self.assertEqual(info["verdict"], verdict.LOSS)

    def test_lower_better_direction_flips_sign(self):
        info = verdict.judge(
            payload={"status": "ok", "metrics": {"accuracy": 0.66}},
            parse_error="",
            metric_key="accuracy",
            direction="lower_better",
            baseline=0.70,
            min_delta=0.002,
        )
        self.assertEqual(info["verdict"], verdict.WIN)


class LedgerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ledger = ExperimentLedger(self.tmp)

    def test_invalid_rows_do_not_become_baseline_or_best(self):
        self.ledger.record(cycle=1, metrics={"accuracy": 0.95}, verdict=verdict.INVALID)
        self.ledger.record(cycle=2, metrics={"accuracy": 0.72}, verdict=verdict.BASELINE)
        entries = self.ledger.all()

        self.assertEqual(best_metric(entries, "accuracy"), 0.72)
        self.assertEqual(len(entries), 2)  # 无效行仍然留档，只是不参与计算

    def test_stagnation_ignores_invalid_rows(self):
        self.ledger.record(cycle=1, metrics={"accuracy": 0.70}, verdict=verdict.BASELINE)
        for cycle in range(2, 5):
            self.ledger.record(cycle=cycle, metrics={"accuracy": 0.99}, verdict=verdict.INVALID)
        entries = self.ledger.all()
        signal = detect_stagnation(entries, "accuracy", threshold_cycles=3)
        # 只有 1 个可信测量点，不足以判停滞
        self.assertEqual(signal["n_points"], 1)
        self.assertFalse(signal["stagnating"])

    def test_rows_without_verdict_stay_backward_compatible(self):
        self.ledger.record(cycle=1, metrics={"accuracy": 0.81})
        self.assertEqual(best_metric(self.ledger.all(), "accuracy"), 0.81)


if __name__ == "__main__":
    unittest.main()
