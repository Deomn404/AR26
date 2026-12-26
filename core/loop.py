"""
AutoResearcher Core Loop

The autonomous THINK → EXECUTE → REFLECT cycle that drives experiments 24/7.
"""

import os
import sys
import time
import json
import signal
import argparse
import logging
import re
from pathlib import Path
from typing import Optional

from .memory import MemoryManager
from .monitor import ExperimentMonitor
from .agents import AgentDispatcher
from .execution import build_execution_backend
from .obsidian import ObsidianExporter
from .tools import ToolRegistry
from .ledger import ExperimentLedger, detect_stagnation, check_phase_gate, first_metric
from .journal import ResearchJournal
from .human import HumanQueue
from .queue import TrainingQueue
from .planner import TaskPlanner, self_satisfying_check
from . import alignment, brief, judge, safety, verdict, workspace_snapshot

logger = logging.getLogger("autoresearcher")

# 这些是 harness 自己生成的 workspace 文档，不能被当作 IDEA 原始文档。
_GENERATED_WORKSPACE_DOCS = {
    brief.SPEC_FILE,
    brief.PLAN_FILE,
    "MEMORY_LOG.md",
    "INSIGHTS.md",
    "DEAD_ENDS.md",
    "FINAL_REPORT.md",
    "README.md",
}


def _load_env_files(project_dir: Path):
    """把 <project>/.env 与当前目录 .env 注入环境变量（不覆盖已有值）。

    用户只需把 API key 写进 .env，进程启动时自动带上，不必在终端 export。
    """
    seen = set()
    for env_file in (Path(project_dir) / ".env", Path.cwd() / ".env"):
        try:
            if env_file in seen or not env_file.exists():
                continue
            seen.add(env_file)
            lines = env_file.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and value:
                os.environ.setdefault(key, value)


class ResearchLoop:
    """Main autonomous research loop.

    Implements the THINK → EXECUTE → REFLECT cycle:
    - THINK: Analyze state, form hypothesis, plan experiment
    - EXECUTE: Dispatch code agent to implement and run experiment
    - REFLECT: Evaluate results, update memory, decide next action
    """

    def __init__(self, config: dict, project_dir: str):
        self.config = config
        self.project_dir = Path(project_dir).resolve()
        _load_env_files(self.project_dir)
        self.workspace = self.project_dir / config.get("project", {}).get("workspace", "workspace")
        self.workspace.mkdir(exist_ok=True)
        self.state_path = self.workspace / "state.json"
        self._brief_meta_path = self.workspace / ".brief_meta.json"
        self.execution_backend = build_execution_backend(config=config, controller_workspace=self.workspace)
        self.execution_backend.validate()

        # IDEA 接口：解析 brief 的 front-matter（objective / constraints / gate）。
        # 没有 front-matter 时等价于旧行为（纯正文），不会打断已有项目。
        brief_name = config.get("project", {}).get("brief", "PROJECT_BRIEF.md")
        self.brief = brief.load_brief(self.project_dir / brief_name)

        # Core components
        self.memory = MemoryManager(
            project_dir=self.project_dir,
            brief_max=config.get("memory", {}).get("brief_max_chars", 3000),
            log_max=config.get("memory", {}).get("log_max_chars", 2000),
            milestone_max=config.get("memory", {}).get("milestone_max_chars", 1200),
            max_recent=config.get("memory", {}).get("max_recent_entries", 15),
        )
        # memory 默认读 PROJECT_BRIEF.md；配置里换了 brief 文件名时跟着换。
        self.memory.brief_path = self.brief.path or self.memory.brief_path
        self.monitor = ExperimentMonitor(
            poll_interval=config.get("monitor", {}).get("poll_interval", 900),
            zero_llm=config.get("monitor", {}).get("zero_llm", True),
            backend=self.execution_backend,
        )
        agent_config = config.get("agent", {}) or {}
        self.dispatcher = AgentDispatcher(
            model=agent_config.get("model", "claude-sonnet-4-6"),
            provider=agent_config.get("provider", "anthropic"),
            max_steps=agent_config.get("max_steps_per_cycle", 3),
            base_url=agent_config.get("base_url", ""),
            api_key_env=agent_config.get("api_key_env", ""),
            auth_token_env=agent_config.get("auth_token_env", ""),
            profiles=agent_config.get("profiles", {}) or {},
            tool_protocol=agent_config.get("tool_protocol", "auto"),
            native_coder_tools=agent_config.get("claude_code_native_tools", False),
            coder_workspace=str(self.workspace),
            queue_max_items=(config.get("queue", {}) or {}).get("max_items", 20),
            native_coder_limits=agent_config.get("claude_code_limits", {}) or {},
        )
        # 训练队列：leader 可以一次把独立实验全部挂进来，由 harness 按并发上限推进。
        self.queue = TrainingQueue(
            self.workspace,
            max_items=int((config.get("queue", {}) or {}).get("max_items", 20)),
        )
        self.tools = ToolRegistry(self.execution_backend, queue=self.queue)
        self.obsidian = ObsidianExporter(
            config=config,
            project_dir=self.project_dir,
            backend=self.execution_backend,
        )

        # v2 autonomy modules: persistent experiment ledger + research journals.
        # All are additive and advisory — they enrich the THINK context but do
        # not change control flow unless explicitly enabled in config.
        self._ledger_cfg = dict(config.get("ledger", {}) or {})
        self._stagnation_cfg = config.get("stagnation", {}) or {}
        self._journal_cfg = config.get("journal", {}) or {}
        self._experiment_cfg = config.get("experiment", {}) or {}
        self._queue_cfg = config.get("queue", {}) or {}
        self._safety_cfg = config.get("safety", {}) or {}
        self._human_cfg = config.get("human", {}) or {}
        self._gates_cfg = dict(config.get("gates", {}) or {})
        self._verdict_cfg = config.get("verdict", {}) or {}
        self._idea_cfg = config.get("idea", {}) or {}
        # 任务拆分：leader 的大任务先拆成几步，再逐步交给执行者。
        self._planner_cfg = config.get("planner", {}) or {}
        self._gate_relative = None
        self._gate_op = ""
        self._apply_brief_overrides()
        self._result_file = str(self._verdict_cfg.get("result_file", "result.json"))
        self._min_delta = float(self._verdict_cfg.get("min_delta", 0.0) or 0.0)
        self._max_consecutive_invalid = int(
            self._verdict_cfg.get("max_consecutive_invalid", 0) or 0
        )
        self._consecutive_invalid = 0
        self.ledger = (
            ExperimentLedger(self.workspace)
            if self._ledger_cfg.get("enabled", True)
            else None
        )
        self.journal = (
            ResearchJournal(self.workspace, max_chars=self._journal_cfg.get("max_chars", 4000))
            if self._journal_cfg.get("enabled", True)
            else None
        )
        # 人类待决问题队列：只记录高置信度需要人类拍板的问题，重启后读取人类回答。
        self.human = HumanQueue(self.workspace)

        # State
        self.cycle_count = self._load_cycle_counter()
        self.max_cycles = agent_config.get("max_cycles", -1)
        self.cooldown = agent_config.get("cooldown_interval", 300)
        self.no_progress_fallback_threshold = agent_config.get("no_progress_fallback_threshold", 3)
        # Proactive anti-burn: cap cycles started per rolling hour (0 = disabled).
        self.max_cycles_per_hour = agent_config.get("max_cycles_per_hour", 0)
        self._cycle_times_path = self.workspace / ".cycle_times"
        self._running = True
        self._no_progress_streak = 0
        self._last_no_progress_signature = ""

        # Graceful shutdown
        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGINT, self._handle_signal)

    def run(self):
        """Main entry point. Runs the THINK → EXECUTE → REFLECT loop."""
        logger.info(f"AutoResearcher starting | project={self.project_dir} | cycle={self.cycle_count}")
        self._announce_throttle()
        self._prepare_idea()
        self._ensure_plan()
        self._write_idea_spec()
        self._report_human_state()
        self._resume_queue()

        while self._running:
            if self.max_cycles > 0 and self.cycle_count >= self.max_cycles:
                logger.info(f"Reached max cycles ({self.max_cycles}). Stopping.")
                break

            self._throttle_if_needed()
            if not self._running:
                break

            self.cycle_count += 1
            self._save_cycle_counter()
            logger.info(f"=== Cycle {self.cycle_count} ===")

            try:
                # Keep leader context bounded to one cycle.
                self.dispatcher.reset_leader_history()

                # Check for human directive
                directive = self._consume_directive()
                self._update_state(
                    {
                        "cycle": self.cycle_count,
                        "status": "planning",
                        "updated_at": time.time(),
                        "last_directive": directive or "",
                    }
                )

                # THINK: Analyze and plan
                think_result = self._think_with_alignment(directive)
                think_result = self._apply_no_progress_fallback(think_result, directive)
                self._capture_human_request(think_result)

                if think_result.get("action") == "wait":
                    logger.info("THINK decided to wait. Entering cooldown.")
                    self._update_state(
                        {
                            "cycle": self.cycle_count,
                            "status": "waiting",
                            "updated_at": time.time(),
                            "suggested_next_step": think_result.get("reason", ""),
                        }
                    )
                    self._smart_cooldown()
                    continue

                # EXECUTE: Run the plan
                self._remember_leader_analysis(think_result)
                execute_result = self._execute(think_result)

                if execute_result.get("experiment_launched"):
                    self._update_state(
                        {
                            "cycle": self.cycle_count,
                            "status": "running",
                            "pid": execute_result.get("pid"),
                            "log_file": execute_result.get("log_file", ""),
                            "started_at": time.time(),
                            "updated_at": time.time(),
                        }
                    )
                    # Monitor experiment (zero LLM cost)
                    monitor_result = self._monitor_experiment(execute_result)
                    experiment_status = monitor_result.get("status", "completed")
                    execute_result["training_logs"] = monitor_result.get("log_tail", "")
                    execute_result["final_metrics"] = monitor_result.get("metrics", {})
                    execute_result["experiment_status"] = experiment_status
                    execute_result["terminal_state"] = monitor_result.get("terminal_state", "")
                    self._update_state(
                        {
                            "status": experiment_status,
                            "pid": execute_result.get("pid"),
                            "log_file": execute_result.get("log_file", ""),
                            "updated_at": time.time(),
                            "terminal_state": monitor_result.get("terminal_state", ""),
                            "last_training_logs": monitor_result.get("log_tail", ""),
                            "last_metrics": monitor_result.get("metrics", {}),
                            "elapsed_hours": monitor_result.get("elapsed_hours"),
                        }
                    )

                    # 裁决：这一轮算赢 / 输 / 噪声 / 无效 / 出错。
                    # 结果写回 execute_result，REFLECT 与 ledger 都看同一份：
                    # 裁决来自 LLM（core.judge），不是 leader 的自由叙事。
                    verdict_info = self._judge_experiment()
                    if verdict_info:
                        execute_result["verdict"] = verdict_info
                        metric_key = self._ledger_cfg.get("metric_key", "")
                        # 契约里的数值优先于日志正则抓到的数值；同时把 result.json
                        # 里的所有数值指标都并入，多指标实验才能完整进 ledger。
                        merged = dict(execute_result.get("final_metrics") or {})
                        merged.update(verdict_info.get("metrics") or {})
                        if metric_key and verdict_info.get("metric") is not None:
                            merged[metric_key] = verdict_info["metric"]
                        execute_result["final_metrics"] = merged
                        logger.info(
                            f"裁决 {verdict_info.get('verdict')}：{verdict_info.get('reason')}"
                        )
                        self._update_state({
                            "last_verdict": verdict_info.get("verdict", ""),
                            "last_verdict_reason": verdict_info.get("reason", ""),
                            "last_gate_met": verdict_info.get("gate_met"),
                            "last_gate_reason": verdict_info.get("gate_reason", ""),
                            "verdict_source": verdict_info.get("source", "mechanical"),
                        })
                        self._track_invalid(verdict_info)

                # REFLECT: Evaluate and update
                reflect_result = self._reflect(execute_result)
                self._update_state(
                    {
                        "cycle": self.cycle_count,
                        "updated_at": time.time(),
                        "last_milestone": reflect_result.get("milestone", ""),
                        "last_decision": reflect_result.get("decision", ""),
                        "suggested_next_step": reflect_result.get("decision")
                        or reflect_result.get("reason")
                        or reflect_result.get("task", ""),
                        "last_error": "",
                    }
                )
                self._record_cycle_outcome(think_result, execute_result, reflect_result)
                self._record_to_ledger(think_result, execute_result, reflect_result)
                self._refresh_obsidian(reflect_result=reflect_result, directive=directive)

            except Exception as e:
                logger.error(f"Cycle {self.cycle_count} failed: {e}", exc_info=True)
                self.memory.log_decision(f"Cycle {self.cycle_count} error: {str(e)[:200]}")
                self._update_state(
                    {
                        "cycle": self.cycle_count,
                        "status": "error",
                        "updated_at": time.time(),
                        "last_error": str(e)[:500],
                    }
                )
                self._cooldown_after_error()

        logger.info("AutoResearcher stopped.")

    def _think(self, directive: Optional[str] = None,
               alignment_feedback: Optional[str] = None) -> dict:
        """THINK phase: analyze current state and plan next experiment."""
        logger.info("THINK phase starting...")

        context = {
            "brief": self._brief_text(),
            "memory_log": self.memory.get_log(),
            "cycle": self.cycle_count,
            "directive": directive,
        }
        if alignment_feedback:
            context["alignment_feedback"] = alignment_feedback
        self._enrich_context(context)

        result = self.dispatcher.dispatch_leader(
            task="think",
            context=context,
        )

        logger.info(f"THINK result: action={result.get('action', 'unknown')}")
        return result

    def _think_with_alignment(self, directive: Optional[str] = None) -> dict:
        """THINK + 对齐门：决策偏离总目标时打回重想一次，仍偏离则本轮不跑实验。

        人类指令（HUMAN_DIRECTIVE.md）优先级最高，直接跳过对齐判定，否则人没法
        临时改方向。
        """
        result = self._think(directive)
        if not self._alignment_enabled() or directive:
            return result
        if result.get("action") != "experiment":
            return result

        review = self._review_alignment(result)
        if review.get("aligned", True):
            return result

        reason = review.get("reason") or "决策与总目标不一致"
        logger.warning(f"对齐门拦截本轮决策：{reason}")
        self.memory.log_decision(
            f"Cycle {self.cycle_count} 决策被对齐门拦截：{reason[:200]}"
        )
        if self.journal is not None:
            self.journal.append_dead_end(
                f"Cycle {self.cycle_count}: drifted from objective — {reason[:160]}"
            )

        retry = self._think(directive, alignment_feedback=reason)
        review = self._review_alignment(retry)
        if retry.get("action") != "experiment" or review.get("aligned", True):
            return retry

        blocked_reason = (
            f"连续两个实验决策都偏离总目标，放弃本轮实验："
            f"{review.get('reason') or reason}"
        )
        logger.error(blocked_reason)
        self.memory.log_decision(f"Cycle {self.cycle_count} {blocked_reason[:200]}")
        self._ask_human(
            "对齐门连续两次判定实验决策偏离总目标：是目标/约束需要调整，还是由你指定新路线？",
            options=[
                "保持目标不变，继续换路线（模型自行探索）",
                "修改 objective / constraints（直接在 HUMAN_QUESTIONS.md 写明）",
                "暂停该项目并人工检查",
            ],
            reason=blocked_reason,
        )
        return {"action": "wait", "reason": blocked_reason, "decision": blocked_reason}

    def _alignment_enabled(self) -> bool:
        if not self._idea_cfg.get("enabled", True):
            return False
        if not self._idea_cfg.get("alignment", True):
            return False
        return bool(self.brief.objective or self.brief.constraints)

    def _review_alignment(self, decision: dict) -> dict:
        """调用守门人判定决策是否对齐。任何异常都放行，避免守门人故障拖死研究。"""
        try:
            return alignment.review_decision(
                self.dispatcher,
                self.brief,
                decision,
                role=str(self._idea_cfg.get("alignment_role", "guard")),
            )
        except Exception as exc:
            logger.warning(f"对齐检查异常，放行本轮：{exc}")
            return {"aligned": True, "reason": str(exc)}

    def _brief_text(self) -> str:
        """给 leader 的 brief：front-matter 元数据置顶，正文按预算压缩。

        长文档（例如用户直接丢进来的完整研究计划）不再被硬截断在某个架构图中段，
        而是按 markdown 章节保留“标题 + 首块”，让 leader 至少看得到全部阶段。
        """
        limit = int(self.config.get("memory", {}).get("brief_max_chars", 3000))
        meta = self.brief.render_meta() if self._idea_cfg.get("enabled", True) else ""
        raw = self.brief.body or self.memory.get_brief()
        budget = max(limit - len(meta) - 2, 400) if meta else limit
        if len(raw) > budget:
            # 只超出一点时保持原样硬截断（避免把“What to Try”这类步骤压缩成标题）；
            # 明显超预算（>1.2 倍）才做章节感知压缩。
            body = brief.condense(raw, budget) if len(raw) > budget * 1.2 else raw[:budget]
        else:
            body = raw
        text = f"{meta}\n\n{body}".strip() if meta else body
        return text[:limit]

    def _prepare_idea(self):
        """开跑前把用户的 IDEA 文档解析成结构化元数据（用户无需手写 front-matter）。

        顺序：手写 front-matter 已有的字段不动 → 缺失字段用缓存（按文档内容哈希）
        → 缓存失效才调用一次 LLM 解析 → 合并后再应用一次覆盖规则。
        """
        if not self._idea_cfg.get("enabled", True):
            return
        self._adopt_idea_source()
        b = self.brief
        body = (b.body or "").strip()
        if not body:
            self._write_idea_spec()
            return

        if not (b.objective and b.metrics) and self._idea_cfg.get("auto_extract", True):
            try:
                source = b.path.read_text() if b.path and b.path.exists() else body
            except OSError:
                source = body
            digest = brief.extract_cache_key(source)

            meta = self._load_brief_meta(digest)
            if meta is None:
                meta = brief.extract_brief_meta(
                    self.dispatcher,
                    body,
                    role=str(self._idea_cfg.get("extract_role", "guard")),
                    max_chars=int(self._idea_cfg.get("extract_max_chars", 16000)),
                )
                if meta:
                    self._save_brief_meta(digest, meta)
                    logger.info("已通过 API 从 IDEA 自动解析出目标 / 指标 / 闸门 / 约束并缓存")
                else:
                    logger.warning("未能从 IDEA 中解析出结构化元数据，按纯正文继续")
            else:
                logger.info("复用已缓存的 IDEA 解析结果（文档未变）")

            if meta:
                brief.apply_meta(b, meta, only_missing=True)
                self._apply_brief_overrides()
                logger.info(
                    f"IDEA 解析结果：mode={b.mode} metrics={b.metrics} "
                    f"gate={b.gate if b.gate is not None else b.gate_relative} "
                    f"stage={b.current_stage or '-'}"
                )

        self._write_idea_spec()

    def _adopt_idea_source(self):
        """确定 IDEA 文档来源：idea.source_file → PROJECT_BRIEF.md → workspace 里最大的 md。

        用户把原始 IDEA 文档直接丢进 workspace 时也能被自动发现并解析。
        """
        configured = str(self._idea_cfg.get("source_file") or "").strip()
        if configured:
            path = Path(configured)
            if not path.is_absolute():
                path = self.project_dir / path
            if not path.exists():
                logger.warning(f"idea.source_file 不存在：{path}")
            else:
                try:
                    same = self.brief.path and path.resolve() == self.brief.path.resolve()
                except OSError:
                    same = False
                if not same:
                    self.brief = brief.load_brief(path)
                    self.memory.brief_path = path
                    logger.info(f"IDEA 文档来源：{path}")
                return
        elif self.brief.path and self.brief.path.exists():
            return  # 默认 PROJECT_BRIEF.md 已就绪

        # 没有配置 source_file 且 PROJECT_BRIEF.md 不存在时，扫描 workspace 的 md。
        docs = []
        for doc in self.workspace.glob("*.md"):
            if doc.name in _GENERATED_WORKSPACE_DOCS:
                continue
            try:
                docs.append((doc.stat().st_size, doc))
            except OSError:
                continue
        if docs:
            _, doc = max(docs)
            self.brief = brief.load_brief(doc)
            self.memory.brief_path = doc
            logger.info(f"IDEA 文档来源（workspace 自动发现）：{doc}")

    def _write_idea_spec(self):
        """把归一化后的 IDEA 写成 workspace/IDEA_SPEC.md，供 Astra 与 coder 共读。"""
        b = self.brief
        if not (b.objective or b.metrics or b.constraints or b.current_stage):
            return
        plan = self._plan_summary()
        source_note = str(b.path) if b.path else ""
        try:
            spec = brief.render_spec(b, plan=plan, source_note=source_note)
            (self.workspace / brief.SPEC_FILE).write_text(spec)
        except OSError as exc:
            logger.warning(f"写入 {brief.SPEC_FILE} 失败：{exc}")

    def _load_brief_meta(self, digest: str) -> Optional[dict]:
        if not self._brief_meta_path.exists():
            return None
        try:
            data = json.loads(self._brief_meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict) or data.get("source") != digest:
            return None
        meta = data.get("meta")
        return meta if isinstance(meta, dict) else None

    def _save_brief_meta(self, digest: str, meta: dict):
        try:
            self._brief_meta_path.write_text(
                json.dumps({"source": digest, "meta": meta}, ensure_ascii=False, indent=2)
            )
        except OSError as exc:
            logger.warning(f"写入 {self._brief_meta_path} 失败：{exc}")

    def _ensure_plan(self):
        """确保 PLAN.md 就绪：import_plan 机械导入，explore 让 leader 生成一次。"""
        if not self._idea_cfg.get("enabled", True):
            return
        # import_plan 不调用 LLM，是“解析用户 IDEA”的一部分，不受 auto_plan 开关限制。
        if not self.brief.is_import() and not self._idea_cfg.get("auto_plan", True):
            return
        try:
            plan = brief.ensure_plan(
                self.dispatcher,
                self.brief,
                self.workspace,
                max_chars=int(self._idea_cfg.get("plan_file_max_chars", 12000)),
            )
        except Exception as exc:
            logger.warning(f"生成总规划失败：{exc}")
            return
        if plan:
            logger.info(f"总规划已就绪（{len(plan)} 字符），按计划推进")

    def _plan_summary(self) -> str:
        if not self._idea_cfg.get("enabled", True):
            return ""
        plan_path = self.workspace / brief.PLAN_FILE
        if not plan_path.exists():
            return ""
        try:
            text = plan_path.read_text().strip()
        except OSError as exc:
            logger.warning(f"读取 {plan_path} 失败：{exc}")
            return ""
        # 文件保留完整计划；每轮只注入“当前阶段详情 + 其余阶段目录”。
        return brief.plan_digest(
            text,
            stage=self.brief.current_stage or "",
            limit=int(self._idea_cfg.get("plan_max_chars", 6000)),
        )

    def _apply_brief_overrides(self):
        """brief 的 metrics / direction / gate 优先于 config.yaml，冲突时告警。"""
        b = self.brief
        if not b.meta_declared:
            return
        if b.metrics:
            primary = b.metric
            configured = self._ledger_cfg.get("metric_key")
            if configured and configured != primary:
                logger.warning(
                    f"brief.metrics={b.metrics} 覆盖 config ledger.metric_key={configured}"
                    "（ledger 只用第一项做单指标回退，裁决走 LLM）"
                )
            self._ledger_cfg["metric_key"] = primary
            direction = b.direction_for(primary)
            configured_dir = self._ledger_cfg.get("metric_direction")
            if configured_dir and configured_dir != direction:
                logger.warning(
                    f"brief 中 {primary} 的方向={direction} 覆盖 "
                    f"config metric_direction={configured_dir}"
                )
            self._ledger_cfg["metric_direction"] = direction
            gate_key = (b.gate_relative or {}).get("metric") or primary
            self._gates_cfg["direction"] = b.direction_for(gate_key)
        if b.gate is not None:
            configured = self._gates_cfg.get("threshold")
            if configured is not None and configured != b.gate:
                logger.warning(
                    f"brief.gate={b.gate} 覆盖 config gates.threshold={configured}"
                )
            self._gates_cfg["threshold"] = b.gate
        self._gate_op = b.gate_op
        if b.gate_relative:
            self._gate_relative = dict(b.gate_relative)
            self._gates_cfg["threshold"] = None
            logger.info(
                "闸门改为相对式：%s 相对基线改善 ≥%.0f%%（阈值由 ledger 基线换算）",
                self._gate_relative.get("metric") or b.metric,
                self._gate_relative.get("improvement", 0.0) * 100,
            )

    def _gate_direction(self, metric_key: str = "") -> str:
        """显式比较符优先；其次用 brief 里该指标自己的方向；最后回落配置。"""
        if self._gate_op in ("<=", "<"):
            return "lower_better"
        if self._gate_op in (">=", ">"):
            return "higher_better"
        if metric_key and self.brief.meta_declared and self.brief.metrics:
            return self.brief.direction_for(metric_key)
        return str(
            self._gates_cfg.get(
                "direction", self._ledger_cfg.get("metric_direction", "higher_better")
            )
        )

    def _resolve_gate(self):
        """把绝对 / 相对闸门解析成 (metric_key, threshold, direction, note)。"""
        if self._gate_relative:
            key = (
                self._gate_relative.get("metric")
                or self._ledger_cfg.get("metric_key", "")
            )
            if not key or self.ledger is None:
                return None
            direction = self._gate_direction(key)
            baseline = first_metric(self.ledger.all(), key)
            if baseline is None:
                return None
            improvement = float(self._gate_relative.get("improvement", 0.0))
            threshold = (
                baseline * (1 + improvement)
                if direction == "higher_better"
                else baseline * (1 - improvement)
            )
            note = (
                f"relative gate: baseline {key}={baseline:g} -> "
                f"threshold {threshold:g} (improve >= {improvement:.0%})"
            )
            return key, threshold, direction, note

        threshold = self._gates_cfg.get("threshold")
        key = self._ledger_cfg.get("metric_key", "")
        if threshold is None or not key:
            return None
        return key, float(threshold), self._gate_direction(key), ""

    def _execute(self, plan: dict) -> dict:
        """EXECUTE phase: implement and run the planned experiment(s).

        三层分工：leader 写出大任务 → planner 拆成几步 → 执行者每步一个会话、做完即停。
        leader 直接提交的批量实验（experiments 列表）不拆分：coder 为每个实验写好脚本
        并入队，随后由队列按并发上限执行。文件快照只在本地工作区有意义，所以拆分
        执行仅用于 local 执行模式。
        """
        logger.info("EXECUTE phase starting...")

        agent_type = plan.get("agent", "code")
        batch = [item for item in (plan.get("experiments") or []) if isinstance(item, dict)]
        task_description = plan.get("task", "")
        if batch:
            task_description = self._batch_task_text(task_description, batch)
            logger.info(f"leader 提交批量实验 {len(batch)} 项，由 {agent_type} 准备并入队")
        elif (
            agent_type == "code"
            and self._planner_cfg.get("enabled", True)
            and str((self.config.get("execution", {}) or {}).get("mode", "local")) == "local"
        ):
            return self._execute_planned(plan)

        before = {item["id"] for item in self.queue.items()}
        result = self.dispatcher.dispatch_worker(
            agent_type=agent_type,
            task=task_description,
            tool_registry=self.tools,
        )
        return self._collect_after_dispatch(result, before)

    def _collect_after_dispatch(self, result: dict, before: set) -> dict:
        """执行者结束后读取队列：有新入队的实验就推进队列并逐项裁决。"""
        # 入队由 launch.py 子进程直接写 queue.json，内存里的队列需要重新读取。
        self.queue.load()
        queued = [item for item in self.queue.items() if item["id"] not in before]
        if queued:
            logger.info(f"本轮入队 {len(queued)} 个实验，按队列执行")
            result.update(self._run_queue())
        return result

    def _execute_planned(self, decision: dict) -> dict:
        """拆分并逐步执行 leader 的任务，整轮记录写入 runs/_harness/<时间戳>_plan.json。"""
        task = decision.get("task", "")
        planner = TaskPlanner(
            self.dispatcher,
            role=str(self._planner_cfg.get("role", "planner")),
            max_steps=int(self._planner_cfg.get("max_steps", 5)),
        )
        planned = planner.plan(task, decision.get("acceptance") or {})
        if planned["degraded"]:
            logger.warning("任务未能拆分，降级为单步执行")

        harness_dir = self.workspace / "runs" / "_harness"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        report = {
            "cycle": self.cycle_count,
            "timestamp": stamp,
            "task": task,
            "hypothesis": decision.get("hypothesis", ""),
            "degraded": planned["degraded"],
            "steps": [],
        }
        started_all = time.time()
        done: dict = {}
        for step in planned["steps"]:
            record = self._run_plan_step(step, planned, harness_dir, stamp, done)
            done[record["id"]] = record
            report["steps"].append(record)
            # 每步结束即落盘：中途重启也留下已经完成的部分。
            self._write_plan_report(harness_dir, stamp, report)

        counts = {status: sum(1 for r in report["steps"] if r["status"] == status)
                  for status in ("done", "failed", "skipped")}
        report["summary"] = counts
        report["seconds"] = round(time.time() - started_all, 1)
        report_path = self._write_plan_report(harness_dir, stamp, report)
        logger.info(
            f"分步执行结束：交付 {counts['done']} 步、失败 {counts['failed']} 步、"
            f"跳过 {counts['skipped']} 步，用时 {report['seconds']}s，记录 {report_path}"
        )

        result = {
            "agent": "code",
            "response": "\n\n".join(
                f"### Step {r['id']}: {r['title']} [{r['status']}]\n{r.get('reason') or ''}"
                for r in report["steps"]
            ),
            "plan_summary": {
                "path": report_path,
                "degraded": planned["degraded"],
                **counts,
                "seconds": report["seconds"],
            },
        }
        return self._collect_after_dispatch(result, {item["id"] for item in self.queue.items()})

    def _run_plan_step(self, step: dict, planned: dict, harness_dir: Path,
                       stamp: str, done: dict) -> dict:
        """执行一步：没有产物时自动重试一次；依赖的步骤失败则跳过。"""
        record = {
            "id": step["id"],
            "title": step["title"],
            "file": step.get("file", ""),
            "verify": step.get("verify", ""),
            "depends_on": list(step.get("depends_on") or []),
            "self_check": self_satisfying_check(step),
            "status": "pending",
            "reason": "",
            "attempts": [],
            "artifacts": [],
            "log": "",
            "seconds": 0.0,
        }
        if record["self_check"] == "warning":
            record["reason"] = "验收命令只检查本步新建的文件是否存在，属于自证"
            logger.warning(f"步骤 {step['id']} 自证告警：{record['reason']}（{step['verify']}）")

        blocked = [dep for dep in record["depends_on"] if done.get(dep, {}).get("status") != "done"]
        if blocked:
            record["status"] = "skipped"
            record["reason"] = f"依赖的步骤未完成：{', '.join(map(str, blocked))}"
            logger.warning(f"步骤 {step['id']} 跳过：{record['reason']}")
            return record

        started = time.time()
        total = len(planned["steps"])
        for attempt in (1, 2):
            before = workspace_snapshot.snapshot(self.workspace)
            log_path = harness_dir / f"{stamp}_step{step['id']}_try{attempt}.jsonl"
            result = self.dispatcher.dispatch_worker(
                agent_type="code",
                task=self._step_prompt(step, attempt, total),
                tool_registry=self.tools,
                stream_log=log_path,
            )
            changes = workspace_snapshot.diff(before, workspace_snapshot.snapshot(self.workspace))
            record["seconds"] = round(time.time() - started, 1)
            record["log"] = log_path.relative_to(self.workspace).as_posix()
            record["attempts"].append({
                "attempt": attempt,
                "seconds": record["seconds"],
                "changes": changes,
                "coder_stats": result.get("coder_stats", {}),
            })
            if not workspace_snapshot.has_changes(changes):
                logger.warning(
                    f"步骤 {step['id']} 第 {attempt} 次尝试没有产生任何文件改动"
                )
                continue
            record["artifacts"] = sorted(set(changes["added"]) | set(changes["modified"]))
            break
        else:
            record["status"] = "failed"
            record["reason"] = "两次尝试都没有产生文件改动"
            return record

        verify = record["verify"]
        if not verify:
            # 降级后的单步没有验收命令，交付只以文件变化为准。
            record["status"] = "done"
            return record
        try:
            self.tools._validate_command(verify)
        except ValueError as exc:
            record["status"] = "failed"
            record["reason"] = f"验收命令被拦截：{exc}"
            return record
        outcome = self.execution_backend.run_command(
            ["/bin/sh", "-c", verify],
            timeout=int(self._planner_cfg.get("verify_timeout", 300)),
        ) or {}
        record["verify_result"] = {
            "returncode": outcome.get("returncode"),
            "output": (outcome.get("stdout") or outcome.get("error") or "")[-500:],
        }
        if outcome.get("returncode") == 0:
            record["status"] = "done"
        else:
            record["status"] = "failed"
            record["reason"] = f"验收命令未通过（退出码 {outcome.get('returncode')}）"
            logger.warning(f"步骤 {step['id']} {record['reason']}")
        return record

    def _step_prompt(self, step: dict, attempt: int, total: int) -> str:
        lines = [
            f"## Step {step['id']} of {total}: {step['title']}",
            f"Main file: {step.get('file') or '(the file the task names)'}",
        ]
        if step.get("verify"):
            lines.append(f"Acceptance command (it must pass before you stop): {step['verify']}")
        lines.append("Do ONLY this step, then stop.")
        if attempt > 1:
            lines.append(
                "Your previous attempt ended without changing any file. Start by writing a "
                "skeleton of the main file right now (imports, function signatures, a runnable "
                "entry point), then fill in the details and run the acceptance command."
            )
        return "\n".join(lines)

    def _write_plan_report(self, harness_dir: Path, stamp: str, report: dict) -> str:
        try:
            harness_dir.mkdir(parents=True, exist_ok=True)
            path = harness_dir / f"{stamp}_plan.json"
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            return path.relative_to(self.workspace).as_posix()
        except OSError as exc:
            logger.warning(f"写入拆分记录失败：{exc}")
            return ""

    def _remember_leader_analysis(self, decision: dict):
        """leader 的 analysis / roadmap 进入记忆与状态，下一轮能看到自己上一版的路线图。"""
        analysis = str(decision.get("analysis") or "").strip()
        roadmap = str(decision.get("roadmap") or "").strip()
        if analysis:
            self.memory.log_decision(f"分析：{analysis[:300]}")
        self._update_state({"last_analysis": analysis, "last_roadmap": roadmap})

    def _batch_task_text(self, task: str, batch: list) -> str:
        lines = [
            task.strip() or "Execute the following independent experiments.",
            "",
            "## Experiments to enqueue (in order)",
        ]
        for index, item in enumerate(batch, 1):
            name = item.get("name") or f"run-{index}"
            lines.append(f"{index}. name: {name}")
            if item.get("task"):
                lines.append(f"   task: {item['task']}")
            if item.get("success_criteria"):
                lines.append(f"   success_criteria: {item['success_criteria']}")
        lines.extend(
            [
                "",
                "For EACH experiment: write its own script, give it a unique `log_file` and "
                "`result_file`, then call `enqueue_experiment`. Do NOT start training directly "
                "with launch_experiment or run_shell — the harness runs the queue.",
            ]
        )
        return "\n".join(lines)

    def _fill_queue_slots(self, max_parallel: int):
        """把 pending 项补到并发上限；启动失败记为 failed，不阻塞队列。"""
        while len(self.queue.running()) < max_parallel:
            pending = self.queue.pending()
            if not pending:
                return
            item = pending[0]
            env = {}
            if item.get("gpu"):
                env["CUDA_VISIBLE_DEVICES"] = str(item["gpu"])
            try:
                launched = self.execution_backend.launch_command(
                    argv=["/bin/sh", "-c", item["command"]],
                    log_file=item["log_file"],
                    env=env,
                )
            except Exception as exc:
                logger.error(f"队列项 {item['id']} 启动失败：{exc}")
                self.queue.mark_terminal(item["id"], "failed", reason=f"launch failed: {exc}")
                continue
            self.queue.mark_running(item["id"], launched["pid"])
            logger.info(f"队列启动 {item['id']} pid={launched['pid']}：{item['name']}")

    def _log_age_minutes(self, log_file: str):
        try:
            path = self.workspace / str(log_file)
            if not path.exists():
                return None
            return (time.time() - path.stat().st_mtime) / 60.0
        except OSError:
            return None

    def _check_queue_health(self, active: list, max_runtime_h: float, stale_min: float):
        """零 LLM 看门狗：退出即收尾，超时/日志停滞则强杀。"""
        for item in list(active):
            pid = item.get("pid")
            if not pid:
                self.queue.mark_terminal(item["id"], "failed", reason="no pid recorded")
                continue

            if not self.execution_backend.is_process_alive(int(pid)):
                final = {}
                try:
                    final = self.execution_backend.final_status(int(pid)) or {}
                except Exception as exc:
                    logger.warning(f"读取 {pid} 终态失败：{exc}")
                state = str(final.get("state", "unknown"))
                success = final.get("success")
                if success is False:
                    status = "failed"
                elif success is None and state == "unknown":
                    # 重启后 _procs 为空，既无退出码也无可信终态：按失败处理，
                    # 避免把“不知道结果”记成完成。
                    status = "failed"
                else:
                    status = "done"
                exit_code = None
                if state.startswith("exit_"):
                    try:
                        exit_code = int(state.split("_", 1)[1])
                    except ValueError:
                        exit_code = None
                self.queue.mark_terminal(
                    item["id"], status, exit_code=exit_code, terminal_state=state
                )
                logger.info(f"队列完成 {item['id']}：{status}（state={state}）")
                continue

            started = item.get("started_at") or time.time()
            elapsed_hours = (time.time() - started) / 3600.0
            if max_runtime_h > 0 and elapsed_hours > max_runtime_h:
                self.execution_backend.terminate(int(pid))
                self.queue.mark_terminal(
                    item["id"], "timeout",
                    reason=f"exceeded max_runtime_hours={max_runtime_h:g}",
                )
                logger.warning(f"队列项 {item['id']} 超时，已终止 pid={pid}")
                continue

            if stale_min > 0:
                age = self._log_age_minutes(item.get("log_file") or "")
                if age is not None and age > stale_min:
                    self.execution_backend.terminate(int(pid))
                    self.queue.mark_terminal(
                        item["id"], "stalled",
                        reason=f"log idle for {age:.1f} min (>{stale_min:g})",
                    )
                    logger.warning(f"队列项 {item['id']} 日志停滞，已终止 pid={pid}")

    def _run_queue(self) -> dict:
        """推进队列到全部结束，然后逐项读取契约并裁决（监控期间零 LLM）。"""
        poll = float(self.config.get("monitor", {}).get("poll_interval", 60) or 60)
        poll = max(0.2, min(poll, 60.0))
        max_parallel = max(1, int(self._experiment_cfg.get("max_parallel", 1) or 1))
        max_runtime_h = float(self._experiment_cfg.get("max_runtime_hours", 0) or 0)
        stale_min = float(self._experiment_cfg.get("log_stale_minutes", 0) or 0)

        while self._running:
            self._fill_queue_slots(max_parallel)
            active = self.queue.running()
            if not active and not self.queue.pending():
                break
            self._check_queue_health(active, max_runtime_h, stale_min)
            if not self.queue.running() and not self.queue.pending():
                break
            time.sleep(poll)

        return self._collect_queue_results()

    def _collect_queue_results(self) -> dict:
        """对每个已结束、未裁决的队列项读取它自己的 result 契约并裁决。"""
        results = []
        for item in self.queue.unjudged():
            info = self._judge_contract(
                item.get("result_file") or self._result_file,
                archive=f"results/cycle_{self.cycle_count}_{item['id']}.json",
            )
            metrics = info.get("metrics") or {}
            self.queue.mark_judged(item["id"], info.get("verdict", ""), info.get("reason", ""))
            if self.ledger is not None:
                try:
                    self.ledger.record(
                        cycle=self.cycle_count,
                        hypothesis=item.get("hypothesis", ""),
                        action="experiment",
                        status=item.get("status", ""),
                        metrics=metrics,
                        pid=item.get("pid"),
                        log_file=item.get("log_file", ""),
                        conclusion=f"{item['id']} {item.get('name', '')}: {info.get('reason', '')}",
                        verdict=info.get("verdict", ""),
                    )
                except Exception as exc:
                    logger.warning(f"写 ledger 失败：{exc}")

            if item.get("status") in ("timeout", "stalled"):
                self.journal and self.journal.append_dead_end(
                    f"{item['id']} {item.get('name', '')}: {item.get('reason', '')}"
                )
            results.append(
                {
                    "id": item["id"],
                    "name": item.get("name", ""),
                    "status": item.get("status"),
                    "verdict": info.get("verdict", ""),
                    "reason": item.get("reason") or info.get("reason", ""),
                    "metrics": metrics,
                    "elapsed_hours": item.get("elapsed_hours"),
                    "log_file": item.get("log_file", ""),
                    "result_file": item.get("result_file", ""),
                }
            )

        primary = next((r for r in results if r.get("metrics")), results[0] if results else None)
        return {
            "experiment_launched": bool(results),
            "experiment_status": (
                "batch" if len(results) > 1 else (results[0]["status"] if results else "none")
            ),
            "queue_results": results,
            "final_metrics": (primary or {}).get("metrics", {}),
            "training_logs": "\n\n".join(
                f"### {r['id']} {r['name']} [{r['status']}/{r['verdict']}]\n{r['reason']}"
                for r in results
            ),
        }

    def _resume_queue(self):
        """重启后接续未完成队列：running 项按 pid 判活，pending 项继续启动。"""
        if not self.queue.active():
            return
        logger.warning(
            f"检测到未完成队列（running={len(self.queue.running())}，"
            f"pending={len(self.queue.pending())}），继续监控"
        )
        self._run_queue()

    def _monitor_experiment(self, execute_result: dict) -> dict:
        """Monitor running experiment with ZERO LLM calls."""
        pid = execute_result.get("pid")
        log_file = execute_result.get("log_file")

        if not pid:
            return {"status": "no_pid"}

        logger.info(f"Monitoring experiment PID={pid}, log={log_file}")
        return self.monitor.wait_for_completion(
            pid=pid,
            log_file=log_file,
            notify=self.config.get("monitor", {}).get("notify_on_complete", True),
        )

    def _judge_experiment(self) -> dict:
        """读取本轮结果契约并裁决（兼容单实验路径）。"""
        return self._judge_contract(
            self._result_file, archive=f"results/cycle_{self.cycle_count}.json"
        )

    def _judge_contract(self, result_file: str, archive: str) -> dict:
        """读取任意结果契约并裁决，归档后清空。

        机械层只判硬事实（契约缺失/非法、status 非 ok）；其余（赢/输/噪声/基线、
        闸门是否达成）交给 LLM 综合 metrics 列表判断（core.judge）。LLM 不可用时
        回落到单指标机械裁决，循环不断。
        """
        if not self._verdict_cfg.get("enabled", True):
            return {}

        payload = None
        text = ""
        error = ""
        try:
            text = self.execution_backend.read_file(result_file)
            payload, error = verdict.parse_result_payload(text)
        except FileNotFoundError:
            error = f"{result_file} 不存在：训练没有跑到最后一步"
        except Exception as exc:  # 后端读取失败不该中断整轮
            error = f"读取 {result_file} 失败：{exc}"

        metric_key = self._primary_metric(payload)
        if not metric_key:
            return {
                "verdict": "",
                "reason": "既没有声明 metrics，result.json 里也没有数值指标，无法裁决",
                "metrics": {},
            }

        direction = self._metric_direction(metric_key)
        baseline = (
            self.ledger.best_metric(metric_key, direction) if self.ledger is not None else None
        )
        info = verdict.judge(
            payload=payload,
            parse_error=error,
            metric_key=metric_key,
            direction=direction,
            baseline=baseline,
            min_delta=self._min_delta,
        )

        if self._verdict_cfg.get("llm_judge", True):
            recent = ""
            if self.ledger is not None:
                try:
                    recent = self.ledger.summary(self._ledger_cfg.get("recent_in_context", 5))
                except Exception as exc:
                    logger.warning(f"读取近期实验失败（不影响裁决）：{exc}")
            info = judge.judge_result(
                self.dispatcher,
                self.brief,
                payload=payload,
                mechanical=info,
                metric_key=metric_key,
                recent=recent,
                role=str(self._verdict_cfg.get("judge_role", "leader")),
            )

        # 归档并清空契约：否则某一轮成功写下的 result.json 会被下一轮误判成
        # 本轮结果（假的 win）。清成 {} 而不是删除，让"本轮没写契约"表现为
        # invalid 而不是读取失败。
        if text:
            try:
                self.execution_backend.write_file(archive, text)
                self.execution_backend.write_file(result_file, "{}")
            except Exception as exc:
                logger.warning(f"归档 {result_file} 失败：{exc}")

        metrics = (payload or {}).get("metrics")
        info["metrics"] = metrics if isinstance(metrics, dict) else {}
        return info

    def _primary_metric(self, payload: Optional[dict] = None) -> str:
        """单指标回退用的主指标：brief 列表首项 → config → result.json 首个数值。"""
        for candidate in (self._ledger_cfg.get("metric_key", ""), self.brief.metric):
            if candidate:
                return str(candidate)
        metrics = (payload or {}).get("metrics")
        if isinstance(metrics, dict):
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return str(key)
        return ""

    def _metric_direction(self, key: str) -> str:
        if self.brief.meta_declared and key in (self.brief.metrics or []):
            return self.brief.direction_for(key)
        return str(self._ledger_cfg.get("metric_direction", "higher_better"))

    def _track_invalid(self, info: dict):
        """连续无效轮次达到上限就停机：无人值守时这是唯一能止住空烧的硬门。"""
        kind = info.get("verdict") or ""
        if kind in (verdict.INVALID, verdict.ERROR):
            self._consecutive_invalid += 1
        elif kind:
            self._consecutive_invalid = 0

        limit = self._max_consecutive_invalid
        if limit and self._consecutive_invalid >= limit:
            reason = (
                f"连续 {self._consecutive_invalid} 轮裁决为 invalid/error，"
                "已停机以免继续空烧预算。检查最近一次日志与结果契约后再重启。"
            )
            logger.error(reason)
            self.memory.log_decision(reason)
            if self.journal is not None:
                self.journal.append_dead_end(reason)
            self._ask_human(
                f"连续 {self._consecutive_invalid} 轮实验结果为 invalid/error，已停机：继续排查还是调整实验契约？",
                options=[
                    "继续排查（检查 result.json 契约与日志）",
                    "放宽/修改结果契约（在 HUMAN_QUESTIONS.md 写明）",
                    "暂停该项目",
                ],
                reason=reason,
            )
            self._update_state({
                "status": "blocked",
                "last_error": reason,
                "updated_at": time.time(),
            })
            self._running = False

    def _reflect(self, execute_result: dict) -> dict:
        """REFLECT phase: evaluate results and update memory."""
        logger.info("REFLECT phase starting...")

        context = {
            "brief": self._brief_text(),
            "memory_log": self.memory.get_log(),
            "experiment_result": execute_result,
            "cycle": self.cycle_count,
        }
        self._enrich_context(context)

        result = self.dispatcher.dispatch_leader(
            task="reflect",
            context=context,
        )

        # Update memory based on reflection
        if result.get("milestone"):
            self.memory.log_milestone(result["milestone"])
        if result.get("decision"):
            self.memory.log_decision(result["decision"])

        return result

    def _refresh_obsidian(self, reflect_result: dict, directive: Optional[str]):
        if not self.obsidian.is_enabled():
            return
        self.obsidian.refresh_dashboard(memory=self.memory, cycle_count=self.cycle_count)
        self.obsidian.append_daily_entry(
            memory=self.memory,
            cycle_count=self.cycle_count,
            event_type="cycle_complete",
            reflection=reflect_result,
            directive=directive,
        )

    def _plan_signature(self, plan: dict) -> str:
        """Build a stable signature for repeated-plan detection."""
        normalized = {
            "action": plan.get("action", ""),
            "agent": plan.get("agent", ""),
            "task": " ".join(plan.get("task", "").split())[:300],
            "hypothesis": " ".join(plan.get("hypothesis", "").split())[:200],
        }
        return json.dumps(normalized, sort_keys=True, ensure_ascii=True)

    def _apply_no_progress_fallback(self, think_result: dict, directive: Optional[str]) -> dict:
        """Back off if the same experiment plan keeps repeating without progress."""
        if directive or self.no_progress_fallback_threshold <= 0:
            return think_result

        if think_result.get("action") != "experiment":
            return think_result

        signature = self._plan_signature(think_result)
        if (
            self._no_progress_streak >= self.no_progress_fallback_threshold
            and signature == self._last_no_progress_signature
        ):
            reason = (
                f"Fallback triggered after {self._no_progress_streak} no-progress cycles on the same plan. "
                "Backing off to avoid empty loops until new signal arrives."
            )
            logger.warning(reason)
            self.memory.log_decision(reason)
            if self.journal is not None:
                task_text = " ".join(think_result.get("task", "").split())[:160]
                self.journal.append_dead_end(
                    f"Cycle {self.cycle_count}: repeated with no progress — {task_text}"
                )
            return {
                "action": "wait",
                "reason": reason,
                "decision": reason,
            }

        return think_result

    def _record_cycle_outcome(self, think_result: dict, execute_result: dict, reflect_result: dict):
        """Track whether repeated cycles are producing real progress."""
        if think_result.get("action") != "experiment":
            if think_result.get("action") != "wait":
                self._no_progress_streak = 0
                self._last_no_progress_signature = ""
            return

        signature = self._plan_signature(think_result)
        made_progress = bool(
            execute_result.get("experiment_launched")
            or execute_result.get("final_metrics")
            or reflect_result.get("milestone")
        )

        if made_progress:
            self._no_progress_streak = 0
            self._last_no_progress_signature = ""
            return

        if signature == self._last_no_progress_signature:
            self._no_progress_streak += 1
        else:
            self._last_no_progress_signature = signature
            self._no_progress_streak = 1

    def _report_human_state(self):
        """启动时醒目提示：未回答的人类问题 + 已采纳的人类决定条数。"""
        if not self._human_cfg.get("enabled", True):
            return
        self.human.refresh()
        pending = self.human.pending()
        if pending:
            titles = "; ".join(e["question"][:60] for e in pending[:3])
            logger.warning(
                f"有 {len(pending)} 个人类待决问题未回答（见 {self.human.path}）：{titles}"
            )
        answered = len(self.human.answered(limit=100))
        if answered:
            logger.info(
                f"已读取 {answered} 条人类决定，将作为高优先级依据注入 leader 上下文"
            )

    def _ask_human(self, question: str, options=None, reason: str = "",
                   cycle=None):
        """写入一条高置信度需要人类决定的问题（去重）。"""
        if not self._human_cfg.get("enabled", True):
            return None
        entry = self.human.add(
            question,
            options=options,
            reason=reason,
            cycle=self.cycle_count if cycle is None else cycle,
        )
        if entry:
            self.memory.log_decision(
                f"需要人类决定（{entry['id']}）：{entry['question'][:120]}"
            )
        return entry

    def _capture_human_request(self, think_result: dict):
        """leader 显式声明需要人类拍板时，落盘并记录。"""
        if not think_result.get("needs_human"):
            return
        self._ask_human(
            think_result.get("human_question") or think_result.get("reason") or "",
            options=think_result.get("human_options") or [],
            reason=str(think_result.get("hypothesis") or think_result.get("reason") or ""),
        )

    def _enrich_context(self, context: dict):
        """Add advisory v2 signals (ledger / stagnation / journals / violations /
        gate) to a leader context dict. All keys are optional and only added when
        the corresponding feature is enabled and has something to report."""
        # IDEA 接口：总目标 / 当前阶段 / 硬约束 / 总规划；都只在有内容时注入。
        if self._human_cfg.get("enabled", True):
            self.human.refresh()
            decisions = self.human.answered(limit=5)
            if decisions:
                context["human_decisions"] = "\n".join(
                    f"- {e['id']} {e['question']} → {e['answer']}" for e in decisions
                )
            pending = self.human.pending()
            if pending:
                context["open_human_questions"] = "\n".join(
                    f"- {e['id']} {e['question']}" for e in pending[:5]
                )
        queue_summary = self.queue.summary()
        if queue_summary:
            context["training_queue"] = queue_summary
        previous_roadmap = str(self._load_state().get("last_roadmap") or "")
        if previous_roadmap:
            context["previous_roadmap"] = previous_roadmap
        contracts = self._recent_result_contracts()
        if contracts:
            context["recent_result_contracts"] = contracts
        if self._idea_cfg.get("enabled", True):
            if self.brief.objective:
                context["objective"] = self.brief.objective
            if self.brief.current_stage:
                context["current_stage"] = self.brief.current_stage
            if self.brief.constraints:
                context["constraints"] = "\n".join(
                    f"- {c}" for c in self.brief.constraints
                )
            plan = self._plan_summary()
            if plan:
                context["plan"] = plan
            if (self.workspace / brief.SPEC_FILE).exists():
                context["idea_spec"] = (
                    f"workspace/{brief.SPEC_FILE}（归一化后的目标/指标/闸门/约束，"
                    "Astra 与 coder 都以它为准）"
                )

        if self.ledger is not None:
            try:
                summary = self.ledger.summary(self._ledger_cfg.get("recent_in_context", 5))
                if summary:
                    context["recent_experiments"] = summary
            except Exception as exc:  # never let context-building break a cycle
                logger.warning(f"ledger summary failed: {exc}")

            metric_key = self._ledger_cfg.get("metric_key", "")
            direction = self._ledger_cfg.get("metric_direction", "higher_better")

            if metric_key and self._stagnation_cfg.get("enabled", True):
                try:
                    verdict = detect_stagnation(
                        self.ledger.all(),
                        metric_key,
                        direction=direction,
                        threshold_cycles=self._stagnation_cfg.get("threshold_cycles", 3),
                        min_delta=self._stagnation_cfg.get("min_delta", 0.0),
                    )
                    context["progress_signal"] = self._format_stagnation(verdict)
                    if verdict.get("stagnating"):
                        context["route_hint"] = (
                            "Current route is stagnating. Design a route pivot: a new "
                            "mechanism / representation / training signal, or one diagnostic "
                            "that separates competing routes. The total objective, metrics "
                            "and gate must stay unchanged."
                        )
                except Exception as exc:
                    logger.warning(f"stagnation detection failed: {exc}")

            if self._gates_cfg.get("enabled", False):
                try:
                    resolved = self._resolve_gate()
                    if resolved is None:
                        # 相对式闸门在还没有基线测量时也要告诉 leader「闸门存在但
                        # 尚未可算」，否则它会以为这个项目没有验收门槛。
                        if self._gate_relative:
                            pct = self._gate_relative.get("improvement", 0.0) * 100
                            context["phase_gate"] = (
                                "Phase gate pending: no baseline measurement yet "
                                f"(relative gate: improve >= {pct:.0f}% over baseline)"
                            )
                    else:
                        gate_metric, threshold, gate_direction, note = resolved
                        gate = check_phase_gate(
                            self.ledger.all(),
                            gate_metric,
                            threshold=threshold,
                            direction=gate_direction,
                        )
                        if note:
                            gate["gate_note"] = note
                        context["phase_gate"] = self._format_gate(gate)
                except Exception as exc:
                    logger.warning(f"phase gate check failed: {exc}")

        if self.journal is not None:
            try:
                tail_chars = int(self._journal_cfg.get("tail_in_context", 1500))
                dead_ends = self.journal.dead_ends_tail(tail_chars)
                if "- [" in dead_ends:
                    context["dead_ends"] = dead_ends.strip()
                    if dead_ends.count("- [") >= 3 and "route_hint" not in context:
                        context["route_hint"] = (
                            "Several dead ends have accumulated. Do not retry them; "
                            "switch to a different route while keeping the same objective "
                            "and gate."
                        )
                insights = self.journal.insights_tail(tail_chars)
                if "- [" in insights:
                    context["insights"] = insights.strip()
            except Exception as exc:  # never let an advisory signal break a cycle
                logger.warning(f"journal tail failed: {exc}")

        if self._safety_cfg.get("enabled", True):
            try:
                violations = safety.scan_violations(
                    self._load_state(),
                    self._no_progress_streak,
                    time.time(),
                    fail_threshold=self._safety_cfg.get("fail_threshold", 3),
                    stale_state_hours=self._safety_cfg.get("stale_state_hours", 48),
                )
                if violations:
                    context["active_violations"] = "\n".join(f"- {v}" for v in violations)
            except Exception as exc:
                logger.warning(f"violation scan failed: {exc}")

    def _recent_result_contracts(self, limit: int = 3) -> str:
        """最新几份已归档结果契约里的真实指标，每轮注入 leader 上下文。

        只读 results/ 下已归档的契约（归档后工作区根目录的契约会被清空），
        没有数值指标的文件跳过。
        """
        try:
            names = self.execution_backend.list_files("results")
        except Exception:
            return ""
        entries = []
        for name in names:
            match = re.search(r"cycle_(\d+)", name)
            if match and name.endswith(".json"):
                entries.append((int(match.group(1)), name))
        lines = []
        for cycle, name in sorted(entries)[-limit:]:
            try:
                payload = json.loads(self.execution_backend.read_file(f"results/{name}"))
            except Exception:
                continue
            metrics = payload.get("metrics") if isinstance(payload, dict) else None
            if not isinstance(metrics, dict) or not metrics:
                continue
            values = ", ".join(
                f"{key}={value:.6g}" if isinstance(value, float) else f"{key}={value}"
                for key, value in metrics.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            )
            status = payload.get("status")
            note = "" if status == "ok" else f" [status={status}]"
            lines.append(f"- Cycle {cycle} ({name}): {values}{note}")
        return "\n".join(lines)

    @staticmethod
    def _format_stagnation(verdict: dict) -> str:
        if verdict.get("reason"):
            return f"{verdict['reason']} (metric={verdict.get('metric_key', '')})"
        flag = "STAGNATING" if verdict.get("stagnating") else "improving"
        return (
            f"{flag}: best {verdict.get('metric_key')}={verdict.get('best')}, "
            f"{verdict.get('cycles_since_improvement')} cycle(s) since last improvement "
            f"over {verdict.get('n_points')} measured runs."
        )

    @staticmethod
    def _format_gate(gate: dict) -> str:
        note = gate.get("gate_note") or ""
        suffix = f" [{note}]" if note else ""
        if gate.get("gate_met"):
            return (
                f"Phase gate MET (best metric={gate.get('best_metric')}). "
                f"OK to pursue innovation.{suffix}"
            )
        return (
            f"Phase gate NOT met: "
            f"{gate.get('blocker_reason', 'baseline quality not reached')}.{suffix}"
        )

    def _record_to_ledger(self, think_result: dict, execute_result: dict, reflect_result: dict):
        """Append this cycle's outcome to the experiment ledger and capture a
        durable insight when the reflection produced a milestone."""
        if self.ledger is None:
            return
        metrics = execute_result.get("final_metrics") or {}
        if not isinstance(metrics, dict):
            metrics = {}
        if execute_result.get("experiment_launched"):
            # Prefer the monitor's real outcome (completed / failed) over a
            # generic "launched" so the ledger reflects what actually happened.
            status = execute_result.get("experiment_status") or "launched"
        else:
            status = think_result.get("action", "") or "no_experiment"
        terminal_state = execute_result.get("terminal_state", "")
        verdict_kind = (execute_result.get("verdict") or {}).get("verdict", "")
        conclusion = reflect_result.get("milestone") or reflect_result.get("decision", "")
        if status == "failed" and terminal_state:
            conclusion = (f"[{terminal_state}] " + conclusion).strip()
        try:
            self.ledger.record(
                cycle=self.cycle_count,
                hypothesis=think_result.get("hypothesis") or think_result.get("task", ""),
                action=think_result.get("action", ""),
                status=status,
                metrics=metrics,
                pid=execute_result.get("pid"),
                log_file=execute_result.get("log_file", ""),
                conclusion=conclusion,
                verdict=verdict_kind,
            )
        except Exception as exc:
            logger.warning(f"ledger record failed: {exc}")

        if self.journal is not None and reflect_result.get("milestone"):
            self.journal.append_insight(reflect_result["milestone"])

    def _load_cycle_times(self) -> list:
        if self._cycle_times_path.exists():
            try:
                data = json.loads(self._cycle_times_path.read_text())
                if isinstance(data, list):
                    return [float(t) for t in data]
            except (json.JSONDecodeError, ValueError, TypeError):
                return []
        return []

    def _save_cycle_times(self, timestamps: list):
        try:
            self._cycle_times_path.write_text(json.dumps(timestamps))
        except OSError as exc:  # pragma: no cover - disk failure path
            logger.warning(f"failed to persist cycle times: {exc}")

    def _throttle_if_needed(self):
        """Proactive anti-burn: sleep so the agent never exceeds
        max_cycles_per_hour. No-op (and no state writes) when disabled."""
        if not self.max_cycles_per_hour or self.max_cycles_per_hour <= 0:
            return
        now = time.time()
        timestamps = self._load_cycle_times()
        wait = safety.seconds_until_allowed(timestamps, now, self.max_cycles_per_hour)
        if wait > 0:
            for line in self._throttle_message(wait).splitlines():
                logger.warning(line)
            elapsed = 0.0
            while elapsed < wait and self._running:
                chunk = min(30.0, wait - elapsed)
                time.sleep(chunk)
                elapsed += chunk
            now = time.time()
        timestamps = safety.prune_timestamps(timestamps, now)
        timestamps.append(now)
        self._save_cycle_times(timestamps)

    def _throttle_wait(self) -> float:
        if not self.max_cycles_per_hour or self.max_cycles_per_hour <= 0:
            return 0.0
        return safety.seconds_until_allowed(
            self._load_cycle_times(), time.time(), self.max_cycles_per_hour
        )

    def _announce_throttle(self):
        """启动时如果处于限流窗口，先说明要等多久，避免被误认为卡死。"""
        wait = self._throttle_wait()
        if wait > 0:
            for line in self._throttle_message(wait).splitlines():
                logger.warning(line)

    @staticmethod
    def _throttle_message(wait: float) -> str:
        minutes, seconds = divmod(int(wait) + 1, 60)
        bar = "=" * 20
        return "\n".join([
            f"{bar} 限流等待（进程没有卡死） {bar}",
            f"最近一小时内启动的轮数已达到 max_cycles_per_hour 上限，"
            f"下一轮将在 {minutes} 分 {seconds} 秒后开始。",
            "期间只做节流休眠，不调用模型。",
            bar,
        ])

    def _smart_cooldown(self):
        """Poll at short intervals instead of fixed long wait."""
        logger.info(f"Smart cooldown: polling every {self.cooldown}s")
        elapsed = 0
        while elapsed < self.cooldown and self._running:
            time.sleep(min(60, self.cooldown - elapsed))
            elapsed += 60

            # Check if any experiment just finished
            if self.monitor.has_completed_experiments():
                logger.info("Experiment completed during cooldown. Waking up.")
                return

    def _cooldown_after_error(self):
        """Back off after an error to prevent burn loops."""
        backoff = min(self.cooldown * 2, 1800)  # Max 30 min
        logger.warning(f"Error backoff: waiting {backoff}s")
        time.sleep(backoff)

    def _consume_directive(self) -> Optional[str]:
        """Read and consume HUMAN_DIRECTIVE.md if present."""
        directive_path = self.workspace / "HUMAN_DIRECTIVE.md"
        if directive_path.exists():
            content = directive_path.read_text().strip()
            if content:
                # Archive the directive
                archive_dir = self.workspace / "directive_archive"
                archive_dir.mkdir(exist_ok=True)
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                directive_path.rename(archive_dir / f"directive_{timestamp}.md")
                logger.info(f"Consumed directive: {content[:100]}...")
                return content
        return None

    def _load_cycle_counter(self) -> int:
        counter_file = self.workspace / ".cycle_counter"
        if counter_file.exists():
            return int(counter_file.read_text().strip())
        return 0

    def _save_cycle_counter(self):
        counter_file = self.workspace / ".cycle_counter"
        counter_file.write_text(str(self.cycle_count))

    def _load_state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def _update_state(self, updates: dict):
        state = self._load_state()
        state.update(updates)
        self.state_path.write_text(json.dumps(state, indent=2))

    def _handle_signal(self, signum, frame):
        logger.info(f"Received signal {signum}. Initiating graceful shutdown.")
        self._running = False


def main():
    parser = argparse.ArgumentParser(description="AutoResearcher - Autonomous ML Experiment Agent")
    parser.add_argument("--project", type=str, required=True, help="Path to project directory")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--max-cycles", type=int, default=None, help="Override max cycles")
    parser.add_argument("--gpu", type=str, default=None, help="GPU device(s) to use")
    parser.add_argument("--check", action="store_true", help="Verify installation and exit")

    args = parser.parse_args()

    if args.check:
        print("AutoResearcher installation check:")
        print(f"  Python: {sys.version}")
        print(f"  Project: {args.project}")
        print("  Status: OK")
        return

    # Load config
    import yaml
    config_path = Path(args.project) / args.config
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    if args.max_cycles is not None:
        config.setdefault("agent", {})["max_cycles"] = args.max_cycles

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(args.project) / "autoresearcher.log"),
        ],
    )

    # Run
    loop = ResearchLoop(config=config, project_dir=args.project)
    loop.run()


if __name__ == "__main__":
    main()
