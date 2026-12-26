import tempfile
import unittest
from pathlib import Path

from core import alignment, brief
from core.loop import ResearchLoop


FRONT_MATTER_BRIEF = """---
mode: guided
objective: "把 score 提升到 0.995 以上"
metric: score
direction: higher_better
gate: 0.995
constraints:
  - "只用 Python 标准库"
  - "不要修改数据生成规则"
---

# Data

自行生成数据，规则固定。
"""


class BriefParsingTests(unittest.TestCase):
    def test_front_matter_fields(self):
        parsed = brief.parse_brief(FRONT_MATTER_BRIEF)
        self.assertTrue(parsed.has_front_matter)
        self.assertEqual(parsed.mode, "guided")
        self.assertEqual(parsed.objective, "把 score 提升到 0.995 以上")
        self.assertEqual(parsed.metric, "score")
        self.assertEqual(parsed.direction, "higher_better")
        self.assertAlmostEqual(parsed.gate, 0.995)
        self.assertEqual(len(parsed.constraints), 2)
        self.assertIn("自行生成数据", parsed.body)
        self.assertNotIn("mode: guided", parsed.body)

    def test_plain_markdown_without_front_matter(self):
        parsed = brief.parse_brief("# Goal\n\ntrain a model")
        self.assertFalse(parsed.has_front_matter)
        self.assertEqual(parsed.mode, "guided")
        self.assertEqual(parsed.body, "# Goal\n\ntrain a model")

    def test_malformed_front_matter_falls_back_to_body(self):
        text = "---\nmode: [\n---\n\n# Body\n"
        parsed = brief.parse_brief(text)
        self.assertFalse(parsed.has_front_matter)
        self.assertIn("# Body", parsed.body)

    def test_unknown_mode_falls_back_to_guided(self):
        parsed = brief.parse_brief("---\nmode: turbo\n---\n\nbody")
        self.assertEqual(parsed.mode, "guided")

    def test_render_meta_mentions_objective_and_constraints(self):
        text = brief.parse_brief(FRONT_MATTER_BRIEF).render_meta()
        self.assertIn("0.995", text)
        self.assertIn("只用 Python 标准库", text)

    def test_load_brief_missing_file_is_empty(self):
        parsed = brief.load_brief(Path("/nonexistent/PROJECT_BRIEF.md"))
        self.assertEqual(parsed.body, "")
        self.assertFalse(parsed.has_front_matter)


class FakeDispatcher:
    """记录调用顺序的假 dispatcher：complete 用于规划与对齐检查。"""

    def __init__(self, decisions=None, reviews=None, plan=""):
        self.decisions = list(decisions or [])
        self.reviews = list(reviews or [])
        self.plan = plan
        self.complete_calls = []
        self.contexts = []

    def dispatch_leader(self, task, context):
        self.contexts.append(context)
        if self.decisions:
            return self.decisions.pop(0)
        return {"action": "wait", "reason": "no more decisions"}

    def complete(self, system, user, role="guard"):
        self.complete_calls.append({"role": role, "system": system, "user": user})
        if "planning lead" in system:
            return self.plan
        if self.reviews:
            return self.reviews.pop(0)
        return '{"aligned": true, "reason": "ok"}'

    def reset_leader_history(self):
        pass


class EnsurePlanTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tempdir.name) / "workspace"
        self.workspace.mkdir()

    def tearDown(self):
        self.tempdir.cleanup()

    def test_explore_mode_generates_plan_once(self):
        parsed = brief.parse_brief("---\nmode: explore\n---\n\n做一个线性回归实验")
        dispatcher = FakeDispatcher(plan="# Plan\n\n## Stage 1: baseline")

        first = brief.ensure_plan(dispatcher, parsed, self.workspace)
        self.assertIn("Stage 1", first)
        self.assertEqual(len(dispatcher.complete_calls), 1)
        self.assertTrue((self.workspace / "PLAN.md").exists())

        second = brief.ensure_plan(dispatcher, parsed, self.workspace)
        self.assertEqual(second, first)
        self.assertEqual(len(dispatcher.complete_calls), 1)  # 不再重复规划

    def test_guided_mode_never_plans(self):
        parsed = brief.parse_brief(FRONT_MATTER_BRIEF)
        dispatcher = FakeDispatcher(plan="# Plan")
        self.assertIsNone(brief.ensure_plan(dispatcher, parsed, self.workspace))
        self.assertEqual(dispatcher.complete_calls, [])
        self.assertFalse((self.workspace / "PLAN.md").exists())


class AlignmentReviewTests(unittest.TestCase):
    def setUp(self):
        self.brief = brief.parse_brief(FRONT_MATTER_BRIEF)
        self.decision = {"action": "experiment", "task": "调大 lr"}

    def test_misaligned_decision_is_flagged(self):
        dispatcher = FakeDispatcher(
            reviews=['{"aligned": false, "reason": "改的是无关指标"}']
        )
        review = alignment.review_decision(dispatcher, self.brief, self.decision)
        self.assertFalse(review["aligned"])
        self.assertIn("无关指标", review["reason"])
        self.assertEqual(dispatcher.complete_calls[0]["role"], "guard")

    def test_checker_error_fails_open(self):
        class Boom:
            def complete(self, system, user, role="guard"):
                raise RuntimeError("api down")

        review = alignment.review_decision(Boom(), self.brief, self.decision)
        self.assertTrue(review["aligned"])

    def test_unparsable_output_fails_open(self):
        dispatcher = FakeDispatcher(reviews=["I think it is fine"])
        review = alignment.review_decision(dispatcher, self.brief, self.decision)
        self.assertTrue(review["aligned"])

    def test_no_objective_skips_llm(self):
        empty = brief.parse_brief("# Goal\n\nnothing declared")
        dispatcher = FakeDispatcher()
        review = alignment.review_decision(dispatcher, empty, self.decision)
        self.assertTrue(review["aligned"])
        self.assertEqual(dispatcher.complete_calls, [])


class IdeaInterfaceLoopTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.project_dir = Path(self.tempdir.name)
        (self.project_dir / "PROJECT_BRIEF.md").write_text(FRONT_MATTER_BRIEF)
        self.loop = ResearchLoop(
            config={
                "project": {"workspace": "workspace", "brief": "PROJECT_BRIEF.md"},
                "agent": {"max_cycles": 1, "cooldown_interval": 0},
                "obsidian": {"enabled": False},
                "ledger": {"enabled": True, "metric_key": "acc"},
                "gates": {"enabled": True, "threshold": 0.9},
            },
            project_dir=str(self.project_dir),
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_brief_overrides_config_metric_and_gate(self):
        self.assertEqual(self.loop._ledger_cfg["metric_key"], "score")
        self.assertAlmostEqual(self.loop._gates_cfg["threshold"], 0.995)

    def test_context_contains_objective_constraints_and_plan(self):
        (self.loop.workspace / "PLAN.md").write_text("# Plan\n\n## Stage 1: baseline")
        context = {}
        self.loop._enrich_context(context)
        self.assertIn("0.995", context["objective"])
        self.assertIn("只用 Python 标准库", context["constraints"])
        self.assertIn("Stage 1", context["plan"])

        rendered = self.loop.dispatcher._format_leader_input("think", context)
        self.assertIn("## Total Objective (must not drift)", rendered)
        self.assertIn("## Hard Constraints", rendered)
        self.assertIn("## Research Plan", rendered)

    def test_brief_text_keeps_front_matter_out_of_prompt(self):
        text = self.loop._brief_text()
        self.assertIn("Total objective", text)
        self.assertIn("自行生成数据", text)
        self.assertNotIn("mode: guided", text)

    def test_drifting_decision_is_bounced_then_wait(self):
        drifting = {"action": "experiment", "agent": "code", "task": "换一个无关任务"}
        self.loop.dispatcher = FakeDispatcher(
            decisions=[drifting, drifting],
            reviews=[
                '{"aligned": false, "reason": "与总目标无关"}',
                '{"aligned": false, "reason": "仍然无关"}',
            ],
        )

        result = self.loop._think_with_alignment()

        self.assertEqual(result["action"], "wait")
        self.assertIn("偏离总目标", result["reason"])
        # 第二次 THINK 拿到了打回原因
        self.assertEqual(
            self.loop.dispatcher.contexts[1].get("alignment_feedback"),
            "与总目标无关",
        )

    def test_aligned_decision_passes_and_skips_retry(self):
        plan = {"action": "experiment", "agent": "code", "task": "调大 lr 到 0.02"}
        self.loop.dispatcher = FakeDispatcher(
            decisions=[plan], reviews=['{"aligned": true, "reason": "服务 score"}']
        )

        result = self.loop._think_with_alignment()

        self.assertEqual(result["action"], "experiment")
        self.assertEqual(len(self.loop.dispatcher.contexts), 1)

    def test_directive_bypasses_alignment(self):
        plan = {"action": "experiment", "agent": "code", "task": "人指定的任务"}
        self.loop.dispatcher = FakeDispatcher(decisions=[plan])

        result = self.loop._think_with_alignment("立刻跑这个实验")

        self.assertEqual(result["action"], "experiment")
        self.assertEqual(
            [c for c in self.loop.dispatcher.complete_calls if c["role"] == "guard"], []
        )


RELATIVE_GATE_BRIEF = """---
mode: guided
objective: "把长程预测误差降下来"
metric: MAE@50
extra_metrics:
  - MAE@20
  - EAH@0.15
direction: lower_better
gate:
  relative_to: baseline
  improvement: 10%
  metric: MAE@20
current_stage: "R04"
constraints:
  - "不删除原始基线"
---

# Source

正文说明。
"""


class BriefExtendedFieldTests(unittest.TestCase):
    def test_metrics_list_stage_and_relative_gate(self):
        parsed = brief.parse_brief(RELATIVE_GATE_BRIEF)
        self.assertEqual(parsed.metrics, ["MAE@50", "MAE@20", "EAH@0.15"])
        self.assertEqual(parsed.metric, "MAE@50")
        self.assertEqual(parsed.direction_for("MAE@50"), "lower_better")
        self.assertEqual(parsed.current_stage, "R04")
        self.assertIsNone(parsed.gate)
        self.assertAlmostEqual(parsed.gate_relative["improvement"], 0.10)
        self.assertEqual(parsed.gate_relative["metric"], "MAE@20")

        meta = parsed.render_meta()
        self.assertIn("MAE@20", meta)       # 指标列表
        self.assertIn("10%", meta)          # 相对闸门
        self.assertIn("R04", meta)          # 当前阶段
        self.assertIn("不删除原始基线", meta)

    def test_metrics_list_with_per_metric_direction(self):
        parsed = brief.parse_brief("""---
metrics: [MAE@50, EAH@0.15]
direction: {MAE@50: lower_better, EAH@0.15: higher_better}
gate: 0.1584
---

body""")
        self.assertEqual(parsed.metrics, ["MAE@50", "EAH@0.15"])
        self.assertEqual(parsed.direction_for("MAE@50"), "lower_better")
        self.assertEqual(parsed.direction_for("EAH@0.15"), "higher_better")
        meta = parsed.render_meta()
        self.assertIn("MAE@50 (lower_better)", meta)
        self.assertIn("EAH@0.15 (higher_better)", meta)

    def test_gate_string_with_operator(self):
        parsed = brief.parse_brief(
            '---\nmetric: MAE@50\ndirection: lower_better\ngate: "<= 0.1584"\n---\n\nbody'
        )
        self.assertAlmostEqual(parsed.gate, 0.1584)
        self.assertEqual(parsed.gate_op, "<=")
        self.assertIn("<= 0.1584", parsed.render_meta())

    def test_import_plan_mode_parsed(self):
        parsed = brief.parse_brief("---\nmode: import_plan\nobjective: x\n---\n\nbody")
        self.assertTrue(parsed.is_import())


class CondenseTests(unittest.TestCase):
    def test_keeps_every_heading_and_drops_code_blocks(self):
        parts = ["# 总览\n\n第一段说明。\n"]
        for i in range(30):
            parts.append(
                f"## 阶段 {i}\n\n这一节说明第 {i} 件事。" + "细节" * 60
                + "\n\n```\nASCII 架构图\n```\n"
            )
        text = "\n".join(parts)

        out = brief.condense(text, max_chars=1200, per_section=40)

        self.assertLessEqual(len(out), 1200)
        self.assertIn("## 阶段 0", out)
        self.assertIn("## 阶段 29", out)
        self.assertNotIn("ASCII", out)

    def test_short_text_untouched(self):
        self.assertEqual(brief.condense("short", 100), "short")


class ImportPlanTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tempdir.name) / "workspace"
        self.workspace.mkdir()

    def tearDown(self):
        self.tempdir.cleanup()

    def _import_brief(self):
        body = "\n\n".join(
            f"# {i}、Phase {i}：任务 {i}\n\n阶段说明 {i}。" for i in range(4)
        )
        text = (
            "---\nmode: import_plan\n"
            'objective: "建成 SmokeWM V1.0"\ncurrent_stage: "R02"\n---\n\n'
            + body
            + "\n\n# 附录\n\n无关内容。"
        )
        return brief.parse_brief(text)

    def test_import_plan_uses_no_llm(self):
        class Boom:
            def complete(self, *args, **kwargs):
                raise AssertionError("import_plan 不应调用 LLM")

        parsed = self._import_brief()
        plan = brief.ensure_plan(Boom(), parsed, self.workspace)

        self.assertIn("Phase 0", plan)
        self.assertIn("Phase 3", plan)
        self.assertIn("Current stage: R02", plan)
        self.assertNotIn("附录", plan)  # 只抽 Phase 小节
        self.assertTrue((self.workspace / "PLAN.md").exists())

    def test_existing_plan_is_reused(self):
        (self.workspace / "PLAN.md").write_text("# 手工计划\n\n保留原文")

        class Boom:
            def complete(self, *args, **kwargs):
                raise AssertionError("已存在 PLAN.md 时不应再生成")

        plan = brief.ensure_plan(Boom(), self._import_brief(), self.workspace)
        self.assertIn("手工计划", plan)

    def test_phase_subsections_become_outline(self):
        body = (
            "# 四、Phase 3：未来监督\n\n这是核心阶段。\n\n"
            "## 7.1 核心思想\n\n正文一。\n\n"
            "## 7.2 实验矩阵\n\n正文二。\n"
        )

        class Boom:
            def complete(self, *args, **kwargs):
                raise AssertionError("import_plan 不应调用 LLM")

        parsed = brief.parse_brief("---\nmode: import_plan\n---\n\n" + body)
        plan = brief.ensure_plan(Boom(), parsed, self.workspace)

        self.assertIn("这是核心阶段。", plan)
        self.assertIn("7.1 核心思想", plan)
        self.assertIn("7.2 实验矩阵", plan)
        # 子节不能只有标题，必须带上首段内容
        self.assertIn("正文一", plan)
        self.assertIn("正文二", plan)


class RelativeGateLoopTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.project_dir = Path(self.tempdir.name)
        (self.project_dir / "PROJECT_BRIEF.md").write_text(RELATIVE_GATE_BRIEF)
        self.loop = ResearchLoop(
            config={
                "project": {"workspace": "workspace", "brief": "PROJECT_BRIEF.md"},
                "agent": {"max_cycles": 1, "cooldown_interval": 0},
                "obsidian": {"enabled": False},
                "ledger": {"enabled": True, "metric_key": "MAE@50"},
                "gates": {"enabled": True, "threshold": 0.9},
            },
            project_dir=str(self.project_dir),
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_relative_gate_uses_ledger_baseline(self):
        self.loop.ledger.record(
            cycle=1, hypothesis="baseline", status="completed",
            metrics={"MAE@20": 0.2}, ts=1.0,
        )

        context = {}
        self.loop._enrich_context(context)

        gate_text = context["phase_gate"]
        self.assertIn("0.18", gate_text)          # 0.2 × (1 - 10%)
        self.assertIn("relative gate", gate_text)

    def test_pending_gate_before_any_baseline(self):
        context = {}
        self.loop._enrich_context(context)
        self.assertIn("pending", context["phase_gate"])
        self.assertIn("10%", context["phase_gate"])

    def test_current_stage_reaches_prompt(self):
        context = {"brief": "b", "memory_log": "m", "cycle": 1}
        self.loop._enrich_context(context)
        self.assertEqual(context["current_stage"], "R04")

        rendered = self.loop.dispatcher._format_leader_input("think", context)
        self.assertIn("## Current Stage", rendered)
        self.assertIn("R04", rendered)


class MultiMetricVerdictTests(unittest.TestCase):
    def test_all_numeric_metrics_returned(self):
        from core import verdict as verdict_mod

        info = verdict_mod.judge(
            payload={
                "status": "ok",
                "metrics": {"MAE@50": 0.17, "MAE@20": 0.10, "note": "not numeric"},
            },
            metric_key="MAE@50",
            direction="lower_better",
            baseline=0.2,
        )
        self.assertAlmostEqual(info["metrics"]["MAE@20"], 0.10)
        self.assertAlmostEqual(info["metrics"]["MAE@50"], 0.17)
        self.assertNotIn("note", info["metrics"])

    def test_invalid_payload_still_reports_numeric_metrics(self):
        from core import verdict as verdict_mod

        info = verdict_mod.judge(
            payload={"status": "ok", "metrics": {"MAE@20": 0.1}},
            metric_key="MAE@50",
        )
        self.assertEqual(info["verdict"], verdict_mod.INVALID)
        self.assertEqual(info["metrics"], {"MAE@20": 0.1})


class LongBriefCondenseLoopTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.project_dir = Path(self.tempdir.name)
        sections = ["# 总览\n\n总览段落。"]
        for i in range(40):
            sections.append(
                f"## 阶段 {i}\n\n这一节说明第 {i} 件事。" + "细节说明" * 20
            )
        (self.project_dir / "PROJECT_BRIEF.md").write_text("\n\n".join(sections))
        self.loop = ResearchLoop(
            config={
                "project": {"workspace": "workspace"},
                "agent": {"max_cycles": 1, "cooldown_interval": 0},
                "obsidian": {"enabled": False},
                "memory": {"brief_max_chars": 3000},
            },
            project_dir=str(self.project_dir),
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_long_brief_is_condensed_not_hard_truncated(self):
        text = self.loop._brief_text()
        self.assertLessEqual(len(text), 3000)
        self.assertIn("## 阶段 0", text)
        self.assertIn("## 阶段 39", text)  # 硬截断会丢掉尾部阶段


class ImportPlanLoopTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.project_dir = Path(self.tempdir.name)
        body = "\n\n".join(
            f"# {i}、Phase {i}：任务 {i}\n\n阶段说明 {i}。" for i in range(3)
        )
        (self.project_dir / "PROJECT_BRIEF.md").write_text(
            "---\nmode: import_plan\nobjective: \"建成 SmokeWM\"\n---\n\n" + body
        )
        self.loop = ResearchLoop(
            config={
                "project": {"workspace": "workspace"},
                "agent": {"max_cycles": 1, "cooldown_interval": 0},
                "obsidian": {"enabled": False},
                "idea": {"enabled": True, "auto_plan": False},
            },
            project_dir=str(self.project_dir),
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_import_plan_runs_without_llm_and_injects_plan(self):
        class Boom:
            def complete(self, *args, **kwargs):
                raise AssertionError("import_plan 不应调用 LLM")

        self.loop.dispatcher = Boom()
        self.loop._ensure_plan()  # auto_plan=False 也要导入（不花 LLM）

        plan = (self.loop.workspace / "PLAN.md").read_text()
        self.assertIn("Phase 1", plan)

        context = {}
        self.loop._enrich_context(context)
        self.assertIn("Phase 1", context["plan"])


class PlanDigestTests(unittest.TestCase):
    def test_digest_focuses_current_stage_and_lists_others(self):
        text = "\n\n".join(
            f"## Phase {i}：阶段{i}\n\n" + ("阶段说明。" * 40) for i in range(4)
        )
        digest = brief.plan_digest(text, stage="Phase 2：核心阶段", limit=700)

        self.assertIn("## Phase 2", digest)
        self.assertIn("Other stages", digest)
        self.assertIn("Phase 0", digest)          # 其余阶段以目录形式保留
        self.assertLessEqual(len(digest), 700)

    def test_digest_keeps_full_text_when_short(self):
        text = "## Phase 0：基线\n\n做基线。"
        self.assertEqual(brief.plan_digest(text, stage="Phase 0", limit=500), text)


if __name__ == "__main__":
    unittest.main()
