"""裁决层：把「这一轮算不算成功」从模型叙事变成可复算的判定。

设计前提是一个契约：训练脚本跑完最后一步必须写 `result.json`，例如

    {"status": "ok", "metrics": {"accuracy": 0.8123}, "note": "可选说明"}

没有这个文件，就说明训练没跑到最后（崩溃、超时、被抢占、脚本写错），
无论日志里出现过多少次 `acc=0.7xx` 都不算数。这比正则扫日志可靠，也
不依赖退出码——本地、SSH、Slurm 三种后端都只需要读一个文件。

判定顺序（先失败后比较，任一前置条件不满足就直接判 invalid/error）：
    1. 契约缺失或不可解析        → invalid
    2. status 不是 ok           → error
    3. 指标缺失或不是数值        → invalid
    4. 没有历史基线              → baseline（本轮只用来建立基线）
    5. |提升| < min_delta        → noise
    6. 提升为正/为负              → win / loss
"""

from __future__ import annotations

import json
from typing import Optional

WIN = "win"
LOSS = "loss"
NOISE = "noise"
BASELINE = "baseline"
INVALID = "invalid"
ERROR = "error"

# 这些裁决代表"这一轮确实产出了可比较的测量值"
MEASURED = (WIN, LOSS, NOISE, BASELINE)


def parse_result_payload(text: Optional[str]) -> tuple[Optional[dict], str]:
    """解析 result.json 内容。返回 (payload, error)。"""
    if not text or not text.strip():
        return None, "result.json 缺失或为空：训练没有跑到最后一步"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"result.json 不是合法 JSON：{exc}"
    if not isinstance(payload, dict):
        return None, "result.json 顶层必须是对象"
    return payload, ""


def _as_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def judge(
    *,
    payload: Optional[dict],
    parse_error: str = "",
    metric_key: str,
    direction: str = "higher_better",
    baseline: Optional[float] = None,
    min_delta: float = 0.0,
) -> dict:
    """对一次实验给出结构化裁决。

    Args:
        payload: result.json 解析结果；None 表示契约缺失。
        parse_error: 契约缺失/非法时的原因。
        baseline: 历史最佳指标（由 ledger 提供），None 表示此前没有可用测量。
        min_delta: 小于该幅度的变化视为噪声（按 direction 归一后比较）。

    Returns:
        {"verdict", "reason", "metric", "baseline", "delta", "normalized", "metrics"}
        其中 normalized > 0 表示变好，已经按 direction 折算过符号；
        metrics 是 result.json 里所有可解析为数值的指标（多指标实验靠它入库）。
    """
    out = {
        "verdict": INVALID,
        "reason": "",
        "metric": None,
        "baseline": baseline,
        "delta": None,
        "normalized": None,
        "metrics": {},
    }

    if payload is None:
        out["reason"] = parse_error or "缺少 result.json"
        return out

    status = str(payload.get("status", "")).strip().lower()
    if status and status != "ok":
        out["verdict"] = ERROR
        out["reason"] = f"训练自报状态为 {status}：{payload.get('note', '')}".strip()
        return out

    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        out["reason"] = "result.json 里没有 metrics 对象"
        return out
    # 多指标：把契约里所有数值型指标都带上，ledger 才能同时记录 MAE@5/20/50 等。
    out["metrics"] = {
        str(k): value
        for k, value in ((k, _as_float(v)) for k, v in metrics.items())
        if value is not None
    }
    if metric_key not in metrics:
        out["reason"] = f"result.json 缺少指标 {metric_key}"
        return out

    metric = _as_float(metrics[metric_key])
    if metric is None:
        out["reason"] = f"指标 {metric_key}={metrics[metric_key]!r} 不是数值"
        return out
    out["metric"] = metric

    if baseline is None:
        out["verdict"] = BASELINE
        out["reason"] = f"首个可用测量，记为基线 {metric_key}={metric}"
        return out

    delta = metric - baseline
    normalized = delta if direction == "higher_better" else -delta
    out["delta"] = delta
    out["normalized"] = normalized

    if abs(normalized) < min_delta:
        out["verdict"] = NOISE
        out["reason"] = (
            f"{metric_key} {baseline}→{metric}（{normalized:+.4f}）"
            f"小于噪声阈值 {min_delta}"
        )
    elif normalized > 0:
        out["verdict"] = WIN
        out["reason"] = f"{metric_key} {baseline}→{metric}（{normalized:+.4f}）超过阈值"
    else:
        out["verdict"] = LOSS
        out["reason"] = f"{metric_key} {baseline}→{metric}（{normalized:+.4f}）低于基线"
    return out
