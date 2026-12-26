"""
AutoResearcher Project Brief (IDEA interface)

用户只写一份 PROJECT_BRIEF.md，front-matter 完全可选：

- 写了 front-matter（objective / metrics / gate / constraints …）→ 直接采用，手写优先。
- 没写（或只写了一半）→ 开跑前让 LLM 读整份文档，自动解析出 mode、objective、
  指标列表及其方向、验收闸门、当前阶段、硬约束，结果缓存在 workspace，文档变了才重解析。

front-matter 格式示例：

    ---
    mode: guided            # guided | explore | import_plan
    objective: "把 score 提升到 0.995 以上"
    metrics: [score, val_mse]           # 指标列表：裁决由 LLM 综合判断
    direction: higher_better            # 也可写成每指标映射 {score: higher_better}
    gate: 0.995             # 也可写成 "<= 0.1584" 或相对式：
    # gate: {relative_to: baseline, improvement: 10%, metric: MAE@20}
    current_stage: "R02"    # 当前阶段指针，每轮注入 leader 上下文
    constraints:
      - "只用 Python 标准库"
      - "不要修改数据生成规则"
    ---

三种模式：

- guided：用户的 IDEA 就是总目标。每轮把 objective / constraints 注入 leader 上下文，
  并用对齐门（core.alignment）拦住偏离它的决策。
- explore：用户只给一个粗略方向，由 leader 一次性生成 PLAN.md（阶段拆解 + 验收标准）。
- import_plan：用户已经写好完整计划（长文档），由本模块**机械解析**成 PLAN.md，
  不调用任何 LLM。

长文档不会被硬截断：超预算时按 markdown 章节压缩（保留每个标题 + 该节首块）。

brief 里的 metric / direction / gate 优先于 config.yaml 的同名字段：用户写的总目标
比配置文件更容易被改错，冲突时以 brief 为准并告警。
"""

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .agents import _extract_json_object

logger = logging.getLogger("autoresearcher.brief")

FRONT_MATTER_FENCE = "---"
PLAN_FILE = "PLAN.md"
SPEC_FILE = "IDEA_SPEC.md"
MODES = ("guided", "explore", "import_plan")

_GATE_OPS = ("<=", ">=", "<", ">")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_PHASE_RE = re.compile(r"phase\s*\d+|阶段\s*\d+", re.IGNORECASE)


@dataclass
class ProjectBrief:
    """解析后的项目 brief（front-matter 元数据 + 正文）。"""

    path: Optional[Path] = None
    mode: str = "guided"
    objective: str = ""
    metrics: list = field(default_factory=list)
    directions: dict = field(default_factory=dict)
    direction: str = "higher_better"
    gate: Optional[float] = None
    gate_relative: Optional[dict] = None
    gate_op: str = ""
    current_stage: str = ""
    constraints: list = field(default_factory=list)
    body: str = ""
    has_front_matter: bool = False
    meta_declared: bool = False     # 有结构化元数据（手写 front-matter 或自动解析）
    mode_declared: bool = False     # mode 是显式声明的，而不是默认 guided
    direction_declared: bool = False  # 全局 direction 是显式声明的

    @property
    def metric(self) -> str:
        """指标列表的第一项：只有 ledger / 机械回退这种单指标场景需要它。"""
        return self.metrics[0] if self.metrics else ""

    def direction_for(self, name: str) -> str:
        """某指标的方向：先查每指标映射，再回落全局 direction。"""
        return self.directions.get(name, self.direction)

    def is_explore(self) -> bool:
        return self.mode == "explore"

    def is_import(self) -> bool:
        return self.mode == "import_plan"

    def render_meta(self) -> str:
        """把 front-matter 元数据渲染成给 LLM 的短块（不含正文）。"""
        parts = []
        if self.objective:
            parts.append(
                f"Total objective (never drift from this): {self.objective}"
            )
        if self.metrics:
            lines = "\n".join(
                f"- {name} ({self.direction_for(name)})" for name in self.metrics
            )
            parts.append(
                "Metrics to report in result.json (judge them together):\n" + lines
            )
        if self.current_stage:
            parts.append(f"Current stage: {self.current_stage}")
        if self.gate_relative:
            metric = self.gate_relative.get("metric") or self.metric or "metric"
            pct = self.gate_relative.get("improvement", 0.0) * 100
            base = self.gate_relative.get("relative_to") or "baseline"
            parts.append(
                f"Phase gate: {metric} must improve by at least {pct:.0f}% "
                f"over the {base} run"
            )
        elif self.gate is not None:
            op = self.gate_op or (
                ">=" if self.direction != "lower_better" else "<="
            )
            parts.append(f"Phase gate: {self.metric or 'metric'} {op} {self.gate}")
        if self.constraints:
            lines = "\n".join(f"- {c}" for c in self.constraints)
            parts.append(f"Hard constraints (violating one invalidates a run):\n{lines}")
        return "\n".join(parts)


def _normalize_mode(value) -> str:
    mode = str(value or "guided").strip().lower().replace("-", "_")
    if mode == "importplan":
        mode = "import_plan"
    if mode not in MODES:
        logger.warning(f"未知 brief.mode={mode!r}，按 guided 处理")
        return "guided"
    return mode


def _normalize_constraints(value) -> list:
    if not value:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value]
    return [str(v).strip() for v in items if str(v).strip()]


def _normalize_metric_list(value) -> list:
    if not value:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, (list, tuple, set)):
        items = list(value)
    else:
        items = [value]
    return [str(v).strip() for v in items if str(v).strip()]


def _normalize_direction(value) -> str:
    direction = str(value or "higher_better").strip().lower()
    return direction if direction in ("higher_better", "lower_better") else "higher_better"


def _normalize_gate(value) -> tuple[Optional[float], Optional[dict], str]:
    """把 gate 归一成 (绝对阈值, 相对式, 比较方向)。

    支持三种写法：
        gate: 0.995                          # 绝对阈值，方向取自 direction
        gate: "<= 0.1584"                    # 绝对阈值 + 显式比较符
        gate: {relative_to: baseline, improvement: 10%, metric: MAE@20}
    """
    if value is None or value == "":
        return None, None, ""

    if isinstance(value, dict):
        raw = value.get("improvement")
        if raw is None:
            logger.warning("brief.gate 映射缺少 improvement，已忽略")
            return None, None, ""
        text = str(raw).strip()
        percent = text.endswith("%")
        try:
            improvement = float(text.rstrip("%").strip())
        except (TypeError, ValueError):
            logger.warning(f"brief.gate.improvement={raw!r} 不是数字，已忽略")
            return None, None, ""
        # 10 / "10%" 都按 10% 理解；0.1 按 10% 理解。
        if percent or improvement > 1:
            improvement = improvement / 100.0
        return None, {
            "improvement": improvement,
            "metric": str(value.get("metric") or "").strip(),
            "relative_to": str(value.get("relative_to") or "baseline").strip(),
        }, ""

    text = str(value).strip()
    op = ""
    for candidate in _GATE_OPS:
        if text.startswith(candidate):
            op = candidate
            text = text[len(candidate):].strip()
            break
    try:
        return float(text), None, op
    except (TypeError, ValueError):
        logger.warning(f"brief.gate={value!r} 不是数字，已忽略")
        return None, None, ""


def parse_brief(text: str, path: Optional[Path] = None) -> ProjectBrief:
    """解析 brief 文本。没有 front-matter 或解析失败时按纯正文处理，不抛异常。"""
    text = text or ""
    brief = ProjectBrief(path=Path(path) if path else None, body=text.strip())
    if not text.lstrip().startswith(FRONT_MATTER_FENCE):
        return brief

    lines = text.splitlines()
    # front-matter 必须从第一行开始（允许前导空行之外不宽容）。
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1
    if start >= len(lines) or lines[start].strip() != FRONT_MATTER_FENCE:
        return brief

    end = None
    for idx in range(start + 1, len(lines)):
        if lines[idx].strip() == FRONT_MATTER_FENCE:
            end = idx
            break
    if end is None:
        logger.warning("brief front-matter 没有闭合的 '---'，按纯正文处理")
        return brief

    header = "\n".join(lines[start + 1:end])
    body = "\n".join(lines[end + 1:]).strip()
    try:
        import yaml

        meta = yaml.safe_load(header) or {}
    except Exception as exc:  # YAML 语法错误不该让整个 harness 起不来
        logger.warning(f"brief front-matter 解析失败，按纯正文处理：{exc}")
        return brief
    if not isinstance(meta, dict):
        logger.warning("brief front-matter 不是映射（mapping），按纯正文处理")
        return brief

    brief.has_front_matter = True
    brief.body = body
    apply_meta(brief, meta)
    return brief


def _split_metric_entries(value) -> tuple[list, dict]:
    """指标可以写成 ["score"] 或 [{name, direction}]，统一成 (names, directions)。"""
    names: list = []
    directions: dict = {}
    if not value:
        return names, directions
    items = value if isinstance(value, (list, tuple, set)) else [value]
    for item in items:
        direction = None
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("metric") or "").strip()
            direction = item.get("direction")
        else:
            name = str(item).strip()
        if not name:
            continue
        if name not in names:
            names.append(name)
        if direction:
            directions[name] = _normalize_direction(direction)
    return names, directions


def _normalize_gate_meta(gate_raw):
    """把 LLM 给的 gate（{type, metric, op, value} / {improvement} / 数字）转成 _normalize_gate 的输入。"""
    if isinstance(gate_raw, dict):
        kind = str(gate_raw.get("type") or "").strip().lower()
        if kind == "relative" or gate_raw.get("improvement") is not None:
            return {
                "relative_to": gate_raw.get("relative_to") or "baseline",
                "improvement": gate_raw.get("improvement"),
                "metric": gate_raw.get("metric") or "",
            }
        if "value" in gate_raw:
            op = str(gate_raw.get("op") or "").strip()
            return f"{op} {gate_raw['value']}".strip() if op else gate_raw["value"]
    return gate_raw


def apply_meta(brief: ProjectBrief, meta: dict, only_missing: bool = False) -> ProjectBrief:
    """把结构化元数据（front-matter 或 LLM 解析结果）合入 brief。

    only_missing=True 时只填空字段：手写 front-matter 永远优先于自动解析。
    """
    if not isinstance(meta, dict) or not meta:
        return brief

    if not only_missing or not brief.mode_declared:
        mode = _normalize_mode(meta.get("mode")) if meta.get("mode") else ""
        if mode:
            brief.mode = mode
            brief.mode_declared = True

    if not only_missing or not brief.objective:
        objective = str(meta.get("objective") or "").strip()
        if objective:
            brief.objective = objective

    raw_metrics = meta.get("metrics")
    if raw_metrics is None:
        raw_metrics = meta.get("metric")
    names, dirs = _split_metric_entries(raw_metrics)
    for extra in _normalize_metric_list(meta.get("extra_metrics") or meta.get("metrics_extra")):
        if extra not in names:
            names.append(extra)
    if names:
        if only_missing and brief.metrics:
            merged = list(brief.metrics)
            for name in names:
                if name not in merged:
                    merged.append(name)
            brief.metrics = merged
        else:
            brief.metrics = names

    raw_direction = meta.get("direction")
    if isinstance(raw_direction, dict):
        for key, value in raw_direction.items():
            if str(key).strip():
                dirs[str(key).strip()] = _normalize_direction(value)
    if dirs:
        # 手写方向优先于自动推断
        brief.directions = {**dirs, **brief.directions}
    if not only_missing or not brief.direction_declared:
        if isinstance(raw_direction, str) and raw_direction.strip():
            brief.direction = _normalize_direction(raw_direction)
            brief.direction_declared = True
        elif brief.directions:
            brief.direction = brief.directions.get(brief.metric, brief.direction)

    if not only_missing or (brief.gate is None and brief.gate_relative is None):
        if meta.get("gate") is not None:
            brief.gate, brief.gate_relative, brief.gate_op = _normalize_gate(
                _normalize_gate_meta(meta.get("gate"))
            )

    if not only_missing or not brief.current_stage:
        stage = str(meta.get("current_stage") or meta.get("stage") or "").strip()
        if stage:
            brief.current_stage = stage

    if not only_missing or not brief.constraints:
        constraints = _normalize_constraints(meta.get("constraints"))
        if constraints:
            brief.constraints = constraints

    brief.meta_declared = True
    return brief


def load_brief(path: Path) -> ProjectBrief:
    """读取 brief 文件；不存在时返回空 brief（不报错，便于测试与旧项目兼容）。"""
    path = Path(path)
    if not path.exists():
        return ProjectBrief(path=path)
    try:
        return parse_brief(path.read_text(), path=path)
    except OSError as exc:
        logger.warning(f"读取 {path} 失败：{exc}")
        return ProjectBrief(path=path)


def _split_sections(text: str) -> list[tuple[str, str]]:
    """按 markdown 标题切分，返回 [(heading_line, body)]；第一个元素可以是前言。"""
    text = (text or "").strip()
    if not text:
        return []
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("", preamble))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((match.group(0).strip(), text[match.end():end].strip()))
    return sections


def _strip_fences(text: str) -> str:
    """去掉 ``` 代码块：架构图、示例代码对每轮决策没有价值。"""
    return _FENCE_RE.sub("", text or "")


def _first_block(body: str, limit: int) -> str:
    """取一节的首个段落，按行截断，避免把表格行切一半。"""
    body = _strip_fences(body).strip()
    if not body:
        return ""
    block = re.split(r"\n\s*\n", body)[0].strip()
    # 公式块压成一行，避免 bullet 里出现多行 LaTeX。
    if block.startswith("\\[") or block.startswith("$$"):
        compact = re.sub(r"\s+", " ", block)
        return compact[:limit].rstrip() + (" …" if len(compact) > limit else "")
    # 表格开头：保留表头 + 前两行数据，实验矩阵的行本身就是可执行信息。
    if block.startswith("|"):
        rows = [row.strip() for row in block.splitlines() if row.strip().startswith("|")]
        kept = " / ".join(rows[:3])
        if len(rows) > 3:
            kept += f" / …（余下 {len(rows) - 3} 行见原文档）"
        return kept[:limit].rstrip() + (" …" if len(kept) > limit else "")
    if len(block) <= limit:
        return block
    cut = block[:limit]
    newline = cut.rfind("\n")
    if newline > limit * 0.5:
        cut = cut[:newline]
    return cut.rstrip() + " …"


_CONDENSE_LIMITS = (240, 160, 100, 60, 40, 20, 0)


def condense(text: str, max_chars: int = 3000, per_section: int = 240) -> str:
    """长 brief 的章节感知压缩：保留每个标题 + 该节首块，去掉代码块与细节。

    超预算时逐级缩短“每节首块”的长度，而不是丢掉尾部章节——覆盖所有阶段比
    保留某一节的细节更重要；最后一级只剩标题，仍超预算才硬截断。
    """
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    sections = _split_sections(text)
    header = "(brief condensed: section headings + first block of each section)\n\n"
    budget = max(max_chars - len(header), 200)

    out = ""
    for limit in sorted({per_section, *_CONDENSE_LIMITS}, reverse=True):
        if limit > per_section:
            continue
        chunks = []
        for heading, body in sections:
            block = _first_block(body, limit) if limit > 0 else ""
            part = "\n".join(part for part in (heading, block) if part)
            if part:
                chunks.append(part)
        out = "\n".join(chunks).strip()
        if len(out) <= budget:
            return (header + out).strip()
    return (header + out).strip()[:max_chars]


_PLAN_SYSTEM = """You are the planning lead of an autonomous research system.
The user gave only a rough idea. Turn it into a concrete research plan that a
code agent can execute unattended, one experiment per cycle.

Rules:
- 3 to 6 stages, ordered. Each stage states the goal, the single variable to change,
  and an acceptance criterion that can be checked from the metric.
- Respect every hard constraint given by the user. Never plan work that violates one.
- Never plan to fabricate metrics or edit the project brief.
- Keep each stage small enough to finish in one short run.
- Output ONLY the plan as markdown (headings + bullet lists). No code, no preamble.
"""


def _plan_prompt(brief: ProjectBrief) -> str:
    parts = ["## User idea (raw)", brief.body or "(empty)"]
    meta = brief.render_meta()
    if meta:
        parts.append("## Declared objective and constraints\n" + meta)
    parts.append(
        "Write the plan as `# Plan` with one `## Stage N: <name>` per stage, and a "
        "final `## Completion Criteria` section that restates when the objective is met."
    )
    return "\n\n".join(parts)


def _phase_outline(text: str, per_phase: int = 300,
                   per_sub: int = 160) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """抽取 Phase 级小节：[(heading, 阶段首段, [(子标题, 子节首段)])]。

    每个直接子标题都带上它自己的首段，避免计划里只剩一串空目录。
    """
    matches = list(_HEADING_RE.finditer(text))
    out: list[tuple[str, str, list[tuple[str, str]]]] = []
    for i, match in enumerate(matches):
        level = len(match.group(1))
        if not _PHASE_RE.search(match.group(2)):
            continue

        def _prose(body_text: str) -> str:
            return "\n".join(
                line for line in _strip_fences(body_text).splitlines()
                if not line.lstrip().startswith("#")
            ).strip()

        subs: list[tuple[str, str]] = []
        end = len(text)
        idx = i + 1
        while idx < len(matches):
            nxt = matches[idx]
            next_level = len(nxt.group(1))
            if next_level <= level:
                end = nxt.start()
                break
            if next_level == level + 1:
                sub_end = len(text)
                k = idx + 1
                while k < len(matches):
                    if len(matches[k].group(1)) <= next_level:
                        sub_end = matches[k].start()
                        break
                    k += 1
                subs.append(
                    (
                        nxt.group(2).strip(),
                        _first_block(_prose(text[nxt.end():sub_end]), per_sub),
                    )
                )
            idx += 1

        out.append(
            (
                match.group(0).strip(),
                _first_block(_prose(text[match.end():end]), per_phase),
                subs,
            )
        )
    return out


def _render_phases(phases: list[tuple[str, str, list[tuple[str, str]]]]) -> list[str]:
    blocks = []
    for heading, first, subs in phases:
        entry = [f"## {heading.lstrip('#').strip()}"]
        if first:
            entry.append(first)
        for title, block in subs[:6]:
            if block and block == first:
                continue  # 与阶段首段重复（如“研究目标”复述阶段说明）
            entry.append(f"- **{title}**" + (f"：{block}" if block else ""))
        blocks.append("\n".join(entry))
    return blocks


def plan_digest(text: str, stage: str = "", limit: int = 6000) -> str:
    """完整计划 → 每轮注入用的摘要：当前阶段详情 + 其余阶段目录。

    PLAN.md 文件本身保留全量内容；这里只控制进上下文的量，避免用“截掉尾部”
    的方式把后面的阶段整段丢掉。
    """
    text = (text or "").strip()
    if not text or len(text) <= limit:
        return text

    header: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    current = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = (line.strip(), [])
            sections.append(current)
        elif current is None:
            header.append(line)
        else:
            current[1].append(line)

    if not sections:
        return text[:limit].rstrip() + "\n…"

    def _matches(heading: str, wanted: str) -> bool:
        if not wanted:
            return False
        plain = heading.lstrip("# ").strip().lower()
        goal = wanted.strip().lower()
        if plain in goal or goal in plain:
            return True
        phase = re.search(r"phase\s*(\d+)", plain)
        if phase and re.search(rf"phase\s*{phase.group(1)}\b", goal):
            return True
        return False

    focus_idx = next(
        (i for i, (h, _) in enumerate(sections) if _matches(h, stage)), 0
    )
    head_txt = "\n".join(header).strip()
    focus_heading, focus_body = sections[focus_idx]
    focus_txt = (focus_heading + "\n" + "\n".join(focus_body)).strip()

    others = [h.lstrip("# ").strip() for i, (h, _) in enumerate(sections) if i != focus_idx]
    others_txt = ""
    if others:
        others_txt = (
            "Other stages: " + "; ".join(others)
            + "\n（每轮只展开当前阶段；需要时用 read_file 读 workspace/PLAN.md 全文）"
        )

    reserve_others = min(len(others_txt), max(120, limit // 5)) if others_txt else 0
    budget_focus = max(400, limit - len(head_txt) - reserve_others - 4)
    if len(focus_txt) > budget_focus:
        focus_txt = focus_txt[:budget_focus].rstrip() + "\n…（完整内容见 workspace/PLAN.md）"

    if others_txt:
        room = limit - len(head_txt) - len(focus_txt) - 4
        if room > 40:
            others_txt = others_txt[:room].rstrip()
        else:
            others_txt = ""

    return "\n\n".join(part for part in (head_txt, focus_txt, others_txt) if part)


def import_plan(brief: ProjectBrief, workspace: Path, max_chars: int = 12000) -> Optional[str]:
    """import_plan 模式：把用户写好的长计划机械解析成 PLAN.md，不调用 LLM。

    优先抽取标题里带 Phase/阶段 编号的小节：阶段标题 + 阶段首段 + 每个直接子标题
    及其首段；预算不够时逐级缩短子节摘录，而不是丢掉后面的阶段。
    抽不到 Phase 时退化为“所有标题 + 首块”的目录式计划。
    """
    plan_path = Path(workspace) / PLAN_FILE
    if plan_path.exists():
        try:
            existing = plan_path.read_text().strip()
        except OSError as exc:
            logger.warning(f"读取 {plan_path} 失败：{exc}")
            existing = ""
        if existing:
            return existing[:max_chars]

    header = ["# Plan (imported from the IDEA document)"]
    if brief.objective:
        header.append(f"Objective: {brief.objective}")
    if brief.current_stage:
        header.append(f"Current stage: {brief.current_stage}")

    blocks = ["\n".join(header)]
    text = ""
    for cap in (240, 160, 120, 80, 40, 0):
        phases = _phase_outline(brief.body, per_phase=400, per_sub=cap)
        if phases:
            text = "\n\n".join(blocks + _render_phases(phases)).strip()
            if len(text) <= max_chars:
                break
    if not text:
        sections = [(h, b) for h, b in _split_sections(brief.body) if h]
        if not sections:
            logger.warning("brief 正文没有可解析的标题，无法导入计划")
            return None
        parts = [blocks[0], "(no Phase/阶段 headings found; using section outline)"]
        for heading, body in sections:
            block = _first_block(body, 300)
            parts.append(
                f"## {heading.lstrip('#').strip()}" + (f"\n{block}" if block else "")
            )
        text = "\n\n".join(parts).strip()

    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n…"

    try:
        plan_path.write_text(text + "\n")
        logger.info(f"已从 brief 导入计划 {plan_path}（{len(text)} 字符）")
    except OSError as exc:
        logger.warning(f"写入 {plan_path} 失败：{exc}")
    return text


_EXTRACT_SYSTEM = """You read a user's research IDEA document and extract machine-readable
metadata for an autonomous research harness. Return ONLY a JSON object:

{
  "mode": "guided|explore|import_plan",
  "objective": "<one sentence: the overall goal that must not be drifted from>",
  "metrics": [{"name": "<metric id>", "direction": "higher_better|lower_better"}],
  "gate": null
        | {"type": "absolute", "metric": "<id>", "op": ">=" or "<=", "value": 0.0}
        | {"type": "relative", "metric": "<id>", "improvement": 0.10},
  "current_stage": "<which stage/batch the document says to run next; '' if unclear>",
  "constraints": ["<hard rule that must never be broken>"]
}

Rules:
- metrics: list the metrics the final evaluation reports and that the document
  treats as results (e.g. score, MAE@50, accuracy, EAH). EXCLUDE intermediate
  training logs such as per-step loss or optimizer internals, unless the document
  explicitly uses them as acceptance metrics. Direction comes from how the
  document describes it (error/loss/MAE on the reported metric = lower_better;
  accuracy/score/EAH = higher_better). Keep the document's exact metric names.
- mode: "import_plan" ONLY if the document already contains an explicit staged
  plan with per-stage goals or acceptance (phases, batches, milestone tables).
  A short "what to try / steps" list is NOT a plan → use "guided".
  "explore" only for a rough idea without concrete metrics or steps.
- gate: only when the document states an explicit acceptance threshold. Use
  "relative" when it says things like "improve by 10% over baseline".
- constraints: explicit prohibitions and non-negotiable rules only, at most 8,
  each under 120 characters. Do not invent constraints.
- current_stage: respect the document's own "current priority / next steps".
- If a field cannot be determined, use "" / [] / null. No prose outside JSON.
"""


EXTRACT_VERSION = "2"   # 改动解析 prompt / 输出格式时递增，让旧缓存自动失效


def extract_cache_key(source: str) -> str:
    """解析缓存的键：文档内容 + 解析器版本。"""
    return hashlib.sha1(f"{EXTRACT_VERSION}\n{source or ''}".encode("utf-8")).hexdigest()


def extract_brief_meta(dispatcher, text: str, role: str = "leader",
                       max_chars: int = 16000) -> Optional[dict]:
    """让 LLM 从自由文本 IDEA 中解析出结构化元数据（用户不需要手写 front-matter）。

    失败（调用异常 / 无 JSON / 非法 JSON）返回 None，调用方按纯正文继续。
    """
    text = (text or "").strip()
    if not text or dispatcher is None:
        return None

    body = text[:max_chars]
    if len(text) > max_chars:
        body += "\n\n(document truncated for metadata extraction)"

    try:
        raw = dispatcher.complete(
            system=_EXTRACT_SYSTEM, user=f"## IDEA document\n\n{body}", role=role
        )
    except Exception as exc:
        logger.warning(f"IDEA 自动解析调用失败：{exc}")
        return None

    payload_text = _extract_json_object(raw or "")
    if payload_text is None:
        logger.warning(f"IDEA 自动解析没有返回 JSON：{(raw or '')[:120]}")
        return None
    try:
        meta = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        logger.warning(f"IDEA 自动解析 JSON 非法：{exc}")
        return None
    if not isinstance(meta, dict):
        return None
    return meta


def render_spec(brief: ProjectBrief, plan: str = "", source_note: str = "") -> str:
    """生成给 Astra（leader）与 coder 共用的归一化 IDEA 说明书。"""
    parts = [
        "# IDEA Spec",
        "",
        "> 由 harness 自动生成，请勿手工修改。Astra 与 coder 都以本文件为准；"
        "它把用户的 IDEA 文档归一化成了目标 / 指标 / 闸门 / 约束。",
        "",
    ]
    meta = brief.render_meta()
    parts.append(meta or "(未能从文档中解析出结构化元数据，请以原始文档为准)")
    parts.append(
        "## Evaluation contract\n"
        "Only after a run actually finishes, write `result.json` to the workspace root:\n"
        "```json\n"
        '{"status": "ok", "metrics": {"<metric>": <number>}}\n'
        "```\n"
        "Include every metric listed above, with real measured values. "
        "Never fabricate numbers; a missing file counts as an invalid run."
    )
    if plan:
        parts.append("## Plan\n" + plan)
    if source_note:
        parts.append(f"_Source document: {source_note}_")
    return "\n\n".join(part.strip() for part in parts if part.strip()) + "\n"


def ensure_plan(dispatcher, brief: ProjectBrief, workspace: Path,
                max_chars: int = 2500) -> Optional[str]:
    """确保 PLAN.md 存在（只生成一次），返回计划摘要。

    - import_plan：机械解析 brief 正文，不调用 LLM。
    - explore：让 leader 生成一次总规划。
    - guided：不生成，用户的 IDEA 就是计划（但已有的 PLAN.md 会被复用）。
    """
    plan_path = Path(workspace) / PLAN_FILE
    if plan_path.exists():
        try:
            existing = plan_path.read_text().strip()
        except OSError as exc:
            logger.warning(f"读取 {plan_path} 失败：{exc}")
            existing = ""
        if existing:
            return existing[:max_chars]

    if brief.is_import():
        return import_plan(brief, workspace, max_chars=max_chars)
    if not brief.is_explore():
        return None

    try:
        text = dispatcher.complete(
            system=_PLAN_SYSTEM, user=_plan_prompt(brief), role="leader"
        )
    except Exception as exc:
        logger.warning(f"自动生成 PLAN.md 失败：{exc}")
        return None

    text = (text or "").strip()
    if not text:
        logger.warning("PLAN.md 生成为空，跳过本轮规划")
        return None

    try:
        plan_path.write_text(text + "\n")
        logger.info(f"已生成总规划 {plan_path}（{len(text)} 字符）")
    except OSError as exc:
        logger.warning(f"写入 {plan_path} 失败：{exc}")
    return text[:max_chars]
