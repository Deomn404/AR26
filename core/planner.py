"""任务拆分：把 leader 的大任务拆成几步、每步一个主文件、一条验收命令。

三层分工：
- leader 定方向，写出一个大任务；
- planner（便宜模型）把大任务拆成不超过 max_steps 步；
- 执行者（Claude Code）每步一个会话，做完立刻停。

拆分结果由代码校验，不依赖模型自觉：步数上限、路径必须相对且不能逃出工作区、
每步必须有验收命令。不合格时重新拆分一次，仍不合格就降级成单步执行。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

from .agents import _extract_json_object

logger = logging.getLogger("autoresearcher.planner")

MAX_STEPS = 5

PLANNER_SYSTEM = """You are the Planner in a three-layer research harness:
- the Leader sets the direction and writes one large task;
- you split that task into a few small steps;
- an executor agent carries out ONE step per session and stops as soon as it is done.

Split the task into at most {max_steps} steps. Each step must be small enough to finish in
one short session and must have exactly one main file.

Return ONLY a JSON object:

{{
  "steps": [
    {{
      "id": 1,
      "title": "what this step delivers",
      "file": "relative/path/to/the/main/file.py",
      "verify": "one shell command that passes when this step is done",
      "depends_on": []
    }}
  ]
}}

Rules (these are checked by code):
- 1 to {max_steps} steps, ids 1..N in execution order.
- `file` is a relative path inside the workspace. Absolute paths and `..` are rejected.
- `verify` is required: one copy-pasteable command (a test, a dry run, a check).
- `depends_on` lists the ids of the steps whose output this step needs; empty if none.
- A check that only asks whether the file this step creates exists proves nothing.
  Prefer a check that exercises the change: run it, import it, test it.
- When the task names input files, functions or an acceptance command, use them verbatim.
  Do not invent paths and do not rewrite the acceptance command.
"""

# 只在确认「自己造的对象在不在」的验收命令：算自证，记 warning。
_EXISTENCE_CHECK_RE = re.compile(
    r"(test\s+-[a-zA-Z]*[efs]\b|\[\s+-[a-zA-Z]*[efs]\b|^\s*ls\s|os\.path\.exists|\.exists\(\)|Test-Path\b)"
)


def is_safe_path(path: str) -> bool:
    """相对路径，且不含 `..`。"""
    text = str(path or "").strip().replace("\\", "/")
    if not text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        return False
    return ".." not in text.split("/")


def validate_plan(plan, max_steps: int = MAX_STEPS) -> list:
    """返回不合格原因列表；空列表表示合格。"""
    if not isinstance(plan, dict):
        return ["拆分结果不是 JSON 对象"]
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        return ["缺少非空的 steps 列表"]
    errors = []
    if len(steps) > max_steps:
        errors.append(f"步数 {len(steps)} 超过上限 {max_steps}")
    ids = set()
    for index, step in enumerate(steps, 1):
        label = f"第 {index} 步"
        if not isinstance(step, dict):
            errors.append(f"{label}不是对象")
            continue
        step_id = index if step.get("id") is None else step.get("id")
        if not isinstance(step_id, int) or isinstance(step_id, bool):
            errors.append(f"{label}的 id 不是整数")
        elif step_id in ids:
            errors.append(f"{label}的 id 重复：{step_id}")
        else:
            ids.add(step_id)
        if not str(step.get("title") or "").strip():
            errors.append(f"{label}缺少 title")
        if not is_safe_path(step.get("file")):
            errors.append(f"{label}的 file 必须是工作区内的相对路径（禁止绝对路径和 ..）")
        if not str(step.get("verify") or "").strip():
            errors.append(f"{label}缺少 verify 验收命令")
    for step in steps:
        if isinstance(step, dict):
            depends = step.get("depends_on") or []
            if not isinstance(depends, list):
                errors.append("depends_on 必须是 id 列表")
            else:
                for dep in depends:
                    if dep not in ids:
                        errors.append(f"depends_on 引用了不存在的步骤：{dep}")
    return errors


def normalize_plan(plan: dict, max_steps: int = MAX_STEPS) -> Optional[dict]:
    """校验并整理成统一结构；不合格返回 None。"""
    if validate_plan(plan, max_steps):
        return None
    steps = []
    for index, step in enumerate(plan["steps"], 1):
        steps.append({
            "id": step.get("id", index),
            "title": str(step["title"]).strip(),
            "file": str(step["file"]).strip().replace("\\", "/"),
            "verify": str(step["verify"]).strip(),
            "depends_on": list(step.get("depends_on") or []),
        })
    return {"steps": steps, "degraded": False}


def parse_plan(text: str, max_steps: int = MAX_STEPS):
    """从模型回复里解析拆分结果，返回 (plan, error)。"""
    payload = _extract_json_object(text or "")
    if payload is None:
        return None, "未找到 JSON 对象"
    try:
        parsed = json.loads(payload)
    except ValueError as exc:
        return None, f"JSON 语法错误：{exc}"
    if isinstance(parsed, dict) and not isinstance(parsed.get("steps"), list) \
            and isinstance(parsed.get("plan"), dict):
        parsed = parsed["plan"]
    plan = normalize_plan(parsed, max_steps)
    if plan is None:
        return None, "；".join(validate_plan(parsed, max_steps)) or "拆分结果不合法"
    return plan, ""


def single_step_plan(task: str) -> dict:
    """降级用：整份任务原样作为一步执行，不拆分。"""
    return {"steps": [{"id": 1, "title": " ".join(task.split())[:120], "file": "",
                       "verify": "", "depends_on": []}], "degraded": True}


def self_satisfying_check(step: dict) -> str:
    """验收命令引用了本步主文件时记自证。

    返回 warning（只检查该文件是否存在）/ info（只是读取产物）/ ""（未引用）。
    """
    verify = str(step.get("verify") or "")
    name = str(step.get("file") or "").strip().split("/")[-1]
    if not name or not verify or name not in verify:
        return ""
    if _EXISTENCE_CHECK_RE.search(verify):
        return "warning"
    return "info"


class TaskPlanner:
    """调用便宜模型把任务拆成步骤；拆不好就降级成单步。"""

    def __init__(self, dispatcher, role: str = "planner", max_steps: int = MAX_STEPS):
        self.dispatcher = dispatcher
        self.role = role
        self.max_steps = max(1, int(max_steps or MAX_STEPS))

    def _prompt(self, task: str, acceptance: dict) -> str:
        parts = [f"## Task to split\n\n{task.strip()}\n"]
        if acceptance:
            parts.append("## Acceptance given by the Leader (use verbatim)\n")
            for key in ("inputs", "files", "verify", "outputs"):
                value = acceptance.get(key)
                if isinstance(value, list):
                    value = ", ".join(str(v) for v in value)
                if value:
                    parts.append(f"- {key}: {value}")
            parts.append("")
        parts.append(
            f"Return the JSON object with at most {self.max_steps} steps and nothing else."
        )
        return "\n".join(parts)

    def plan(self, task: str, acceptance: Optional[dict] = None) -> dict:
        system = PLANNER_SYSTEM.format(max_steps=self.max_steps)
        prompt = self._prompt(task, acceptance or {})
        for attempt in (1, 2):
            try:
                text = self.dispatcher.complete(system, prompt, role=self.role)
            except Exception as exc:
                logger.warning(f"任务拆分调用失败，降级为单步执行：{exc}")
                break
            plan, error = parse_plan(text, self.max_steps)
            if plan is not None:
                logger.info(f"任务已拆成 {len(plan['steps'])} 步")
                return plan
            if attempt == 1:
                logger.warning(f"拆分结果不合格（{error}），重新拆分一次")
        return single_step_plan(task)
