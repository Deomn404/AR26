"""
Alignment Gate — 防止 leader 在长跑中悄悄偏离用户的总目标。

每轮 THINK 产出一个 experiment 决策后，用便宜模型做一次单向判定：

- 这个决策是否服务于 brief.objective？
- 是否违反 brief.constraints？

判定不通过就把原因原样回灌给 leader 重想一次；仍不通过则放弃本轮实验（wait），
绝不把预算花在一个跑偏的实验上。

判定失败（LLM 报错 / 输出无法解析）时 fail-open：返回 aligned=True，只记日志。
守门人本身坏掉不应让研究停摆。
"""

import json
import logging

from .agents import _extract_json_object

logger = logging.getLogger("autoresearcher.alignment")

_SYSTEM = """You are the objective guard of an autonomous research system.
Your ONLY job: decide whether the proposed next experiment serves the user's
total objective and obeys every hard constraint.

Route pivots are ALLOWED and often desirable: switching the method, model,
representation, training signal, data view, or experiment design is aligned as
long as the objective, metrics and gate stay untouched. Do not reject a proposal
merely because it differs from the previous route.

Judge literally:
- aligned=true if the experiment plausibly moves one of the declared metrics
  toward the objective, violates no hard constraint, and does not redefine success.
- aligned=false if it optimizes a side metric, rewrites the evaluation, fabricates
  results, changes the data/benchmark, relaxes the gate, or drifts into a different
  research question.

Output ONLY a JSON object:
{"aligned": true|false, "reason": "<one sentence, concrete>"}
"""


def _decision_text(decision: dict) -> str:
    fields = (
        ("action", "action"),
        ("agent", "agent"),
        ("task", "task"),
        ("hypothesis", "hypothesis"),
        ("success_criteria", "success_criteria"),
        ("reason", "reason"),
    )
    lines = []
    for key, label in fields:
        value = decision.get(key)
        if value:
            lines.append(f"- {label}: {str(value).strip()}")
    return "\n".join(lines) or "(empty decision)"


def _build_user_prompt(brief, decision: dict) -> str:
    parts = []
    if brief.objective:
        parts.append(f"## Total objective\n{brief.objective}")
    metrics = getattr(brief, "metrics", None) or []
    if metrics:
        lines = "\n".join(
            f"- {m} ({brief.direction_for(m)})" for m in metrics
        )
        parts.append(f"## Declared metrics\n{lines}")
    elif brief.metric:
        parts.append(f"## Primary metric\n{brief.metric} ({brief.direction})")
    if brief.constraints:
        lines = "\n".join(f"- {c}" for c in brief.constraints)
        parts.append(f"## Hard constraints\n{lines}")
    parts.append(f"## Proposed next experiment\n{_decision_text(decision)}")
    return "\n\n".join(parts)


def _coerce_flag(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no", "aligned")
    return bool(value)


def review_decision(dispatcher, brief, decision: dict, role: str = "guard") -> dict:
    """判定一条实验决策是否对齐总目标。

    Returns:
        {"aligned": bool, "reason": str}。缺少 objective/constraints 时直接放行。
    """
    if not getattr(brief, "objective", "") and not getattr(brief, "constraints", None):
        return {"aligned": True, "reason": ""}

    try:
        text = dispatcher.complete(
            system=_SYSTEM, user=_build_user_prompt(brief, decision), role=role
        )
    except Exception as exc:
        logger.warning(f"对齐检查调用失败，放行本轮：{exc}")
        return {"aligned": True, "reason": f"alignment check unavailable: {exc}"}

    payload_text = _extract_json_object(text or "")
    if payload_text is None:
        logger.warning(f"对齐检查输出不含 JSON，放行本轮：{(text or '')[:120]}")
        return {"aligned": True, "reason": "alignment check returned no JSON"}

    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        logger.warning(f"对齐检查输出 JSON 语法错误，放行本轮：{exc}")
        return {"aligned": True, "reason": f"alignment JSON error: {exc}"}

    if not isinstance(payload, dict) or "aligned" not in payload:
        logger.warning(f"对齐检查输出缺少 aligned 字段，放行本轮：{str(payload)[:120]}")
        return {"aligned": True, "reason": "alignment output missing 'aligned'"}

    return {
        "aligned": _coerce_flag(payload.get("aligned")),
        "reason": str(payload.get("reason") or "").strip(),
    }
