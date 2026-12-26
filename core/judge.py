"""
LLM 裁决：这一轮算赢 / 输 / 噪声 / 基线，以及闸门是否达成，由模型综合判断。

为什么不全交给机械规则：真实实验的指标是一个列表（MAE@5 / MAE@20 / EAH …），
哪个指标的变化算实质进展、指标之间是否打架、波动是否只是噪声，机械阈值判定
不出来。机械层只负责硬事实：

- result.json 缺失 / 非法        → invalid（LLM 无从判断）
- status 不是 ok                 → error
- metrics 不是对象               → invalid

其余情况调用一次便宜的 LLM（默认 leader profile），返回结构化裁决。任何失败
（网络、坏 JSON、非法枚举）都回落到机械裁决，绝不让裁决环节中断循环。
"""

import json
import logging
from typing import Optional

from . import verdict as verdict_mod
from .agents import _extract_json_object

logger = logging.getLogger("autoresearcher.judge")

ALLOWED_VERDICTS = (
    verdict_mod.WIN,
    verdict_mod.LOSS,
    verdict_mod.NOISE,
    verdict_mod.BASELINE,
)

_SYSTEM = """You are the adjudicator of an autonomous research loop.
Decide what this run means for the user's objective, judging the metric list as a whole.

Return ONLY a JSON object:
{
  "verdict": "win|loss|noise|baseline",
  "gate_met": true|false|null,
  "metric_focus": "<metric that carried the decision>",
  "reason": "<one or two concrete sentences>",
  "gate_reason": "<only when gate_met is not null>"
}

Rules:
- baseline: this is the first usable measurement; nothing to compare against yet.
- win: at least one declared metric clearly moved toward the objective and no
  declared metric regressed materially. Small or conflicting changes are not a win.
- noise: changes are within plausible run-to-run variance, or metrics contradict
  each other, or the metric list shows no coherent direction.
- loss: at least one declared metric clearly moved away and nothing compensated.
- Judge the numbers yourself; ignore claims written in logs or notes.
- gate_met: whether the declared phase gate (absolute or relative to baseline) is
  now satisfied. Use null when no gate is declared or it cannot be evaluated yet.
"""


def _direction_text(brief, metric_key: str) -> str:
    if brief is not None and getattr(brief, "metrics", None):
        return brief.direction_for(metric_key)
    return "higher_better"


def _build_user_prompt(brief, payload: dict, mechanical: dict, metric_key: str,
                       recent: str) -> str:
    parts = []
    if brief is not None and brief.objective:
        parts.append(f"## Total objective\n{brief.objective}")

    metrics = list(getattr(brief, "metrics", None) or [])
    if metric_key and metric_key not in metrics:
        metrics.insert(0, metric_key)
    if metrics:
        lines = "\n".join(f"- {name} ({_direction_text(brief, name)})" for name in metrics)
        parts.append(f"## Declared metrics\n{lines}")

    if brief is not None and brief.gate_relative:
        metric = brief.gate_relative.get("metric") or metric_key
        pct = brief.gate_relative.get("improvement", 0.0) * 100
        parts.append(
            f"## Phase gate\n{metric} must improve by at least {pct:.0f}% "
            "over the first measured baseline."
        )
    elif brief is not None and brief.gate is not None:
        op = brief.gate_op or (
            ">=" if brief.direction != "lower_better" else "<="
        )
        parts.append(f"## Phase gate\n{brief.metric or metric_key} {op} {brief.gate}")

    parts.append(f"## result.json\n```json\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n```")

    if mechanical:
        parts.append(
            "## Mechanical reference (single-metric heuristic, may be wrong)\n"
            f"verdict={mechanical.get('verdict')} baseline={mechanical.get('baseline')} "
            f"delta={mechanical.get('delta')} reason={mechanical.get('reason')}"
        )
    if recent:
        parts.append(f"## Recent experiments\n{recent}")
    return "\n\n".join(parts)


def judge_result(dispatcher, brief, *, payload: Optional[dict], mechanical: dict,
                 metric_key: str = "", recent: str = "", role: str = "leader") -> dict:
    """用 LLM 裁决本轮结果；硬事实缺失或 LLM 失败时原样返回机械裁决。"""
    if payload is None:
        return mechanical
    status = str(payload.get("status", "")).strip().lower()
    if status and status != "ok":
        return mechanical
    if not isinstance(payload.get("metrics"), dict):
        return mechanical
    if dispatcher is None:
        return mechanical

    try:
        text = dispatcher.complete(
            system=_SYSTEM,
            user=_build_user_prompt(brief, payload, mechanical, metric_key, recent),
            role=role,
        )
    except Exception as exc:
        logger.warning(f"LLM 裁决调用失败，回落机械裁决：{exc}")
        return mechanical

    body = _extract_json_object(text or "")
    if body is None:
        logger.warning(f"LLM 裁决输出没有 JSON，回落机械裁决：{(text or '')[:120]}")
        return mechanical
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        logger.warning(f"LLM 裁决 JSON 非法，回落机械裁决：{exc}")
        return mechanical
    if not isinstance(data, dict):
        return mechanical

    kind = str(data.get("verdict", "")).strip().lower()
    if kind not in ALLOWED_VERDICTS:
        logger.warning(f"LLM 裁决返回非法 verdict={kind!r}，回落机械裁决")
        return mechanical

    gate_met = data.get("gate_met")
    if not isinstance(gate_met, bool):
        gate_met = None

    out = dict(mechanical)
    out["verdict"] = kind
    out["reason"] = str(data.get("reason") or mechanical.get("reason", "")).strip()
    out["source"] = "llm"
    out["gate_met"] = gate_met
    out["gate_reason"] = str(data.get("gate_reason") or "").strip()
    focus = str(data.get("metric_focus") or "").strip()
    if focus:
        out["metric_focus"] = focus
    return out
