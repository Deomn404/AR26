"""任务拆分：把 leader 的大任务拆成可并行的几步。

三层分工：
- leader 定方向，写出一个大任务；
- planner（便宜模型）把大任务拆成不超过 max_steps 步，标注每步碰哪些文件、产物、
  依赖和是否需要 GPU；
- 执行者（Claude Code）每步一个会话，做完立刻停；互不冲突的步可以并发。

拆分结果由代码校验，不依赖模型自觉：步数上限、每步文件数上限、路径必须相对且不能
逃出工作区、每步必须有验收命令。不合格时重新拆分一次，仍不合格就降级成单步执行。
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

from .agents import _extract_json_object

logger = logging.getLogger("autoresearcher.planner")

MAX_STEPS = 5
MAX_FILES_PER_STEP = 2
REPO_VIEW_BUDGET = 6000

PLANNER_SYSTEM = """You are the Planner in a three-layer research harness:
- the Leader sets the direction and writes one large task;
- you split that task into a few small steps that can partly run in parallel;
- an executor agent carries out ONE step per session and stops as soon as it is done.

Split the task into at most {max_steps} steps. Each step must be small enough to finish in
one short session and must touch at most {max_files} files.

Return ONLY a JSON object:

{{
  "steps": [
    {{
      "id": 1,
      "title": "what this step delivers",
      "action": "one short sentence: what the executor must do",
      "files": ["relative/path/to/main.py"],
      "verify": "one shell command that passes when this step is done",
      "artifact": "relative/path/to/the/file this step produces",
      "gpu": false,
      "depends_on": []
    }}
  ]
}}

Rules (these are checked by code):
- 1 to {max_steps} steps, ids 1..N in execution order.
- `files` lists 1 to {max_files} relative paths inside the workspace. Absolute paths and
  `..` are rejected.
- `verify` is required: one copy-pasteable command (a test, a dry run, a check).
- `artifact` is the file the step produces; the harness reports it back with the metrics.
- Set `gpu` to true only for a step that starts a training run on the GPU. Such a step is
  scheduled on its own and deferred while the GPU is busy.
- `depends_on` lists the ids of the steps whose output this step needs; empty if none.
  Steps without dependencies between them may run in parallel, so do not invent ordering.
- Two steps that touch the same file are forced to run one after another. When splitting
  is not needed, return a single step.
- A check that only asks whether the file this step creates exists proves nothing.
  Prefer a check that exercises the change: run it, import it, test it.
- When the task names input files, functions or an acceptance command, use them verbatim.
  Do not invent paths and do not rewrite the acceptance command.
"""

# 只在确认「自己造的对象在不在」的验收命令：算自证，记 warning。
_EXISTENCE_CHECK_RE = re.compile(
    r"(test\s+-[a-zA-Z]*[efs]\b|\[\s+-[a-zA-Z]*[efs]\b|^\s*ls\s|os\.path\.exists|\.exists\(\)|Test-Path\b)"
)

# 代码文件后缀：只有改了这些文件才要求留下结构文档。
CODE_SUFFIXES = (".py", ".ipynb", ".cu", ".cpp", ".cc", ".h", ".hpp", ".rs", ".go", ".jl")

# REPO_MAP 内容 + 顶层目录 → 渲染好的视图，避免每轮重读。
_VIEW_CACHE: dict = {}


def is_safe_path(path: str) -> bool:
    """相对路径，且不含 `..`。"""
    text = str(path or "").strip().replace("\\", "/")
    if not text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        return False
    return ".." not in text.split("/")


def _step_files(step: dict) -> list:
    raw = step.get("files")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item).strip()]
    # 兼容只有单个 file 字段的旧格式。
    single = str(step.get("file") or "").strip()
    return [single] if single else []


def validate_plan(plan, max_steps: int = MAX_STEPS,
                  max_files: int = MAX_FILES_PER_STEP) -> list:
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
        files = _step_files(step)
        if not files:
            errors.append(f"{label}缺少 files")
        elif len(files) > max_files:
            errors.append(f"{label}声明了 {len(files)} 个文件，超过上限 {max_files}")
        for path in files:
            if not is_safe_path(path):
                errors.append(
                    f"{label}的 files 必须是工作区内的相对路径（禁止绝对路径和 ..）：{path}"
                )
        artifact = str(step.get("artifact") or "").strip()
        if artifact and not is_safe_path(artifact):
            errors.append(f"{label}的 artifact 必须是工作区内的相对路径：{artifact}")
        if not str(step.get("verify") or "").strip():
            errors.append(f"{label}缺少 verify 验收命令")
        if step.get("gpu") is not None and not isinstance(step.get("gpu"), bool):
            errors.append(f"{label}的 gpu 必须是布尔值")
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


def normalize_plan(plan: dict, max_steps: int = MAX_STEPS,
                   max_files: int = MAX_FILES_PER_STEP) -> Optional[dict]:
    """校验并整理成统一结构；不合格返回 None。"""
    if validate_plan(plan, max_steps, max_files):
        return None
    steps = []
    for index, step in enumerate(plan["steps"], 1):
        steps.append({
            "id": step.get("id", index),
            "title": str(step["title"]).strip(),
            "action": str(step.get("action") or step["title"]).strip(),
            "files": [path.strip().replace("\\", "/") for path in _step_files(step)],
            "verify": str(step["verify"]).strip(),
            "artifact": str(step.get("artifact") or "").strip().replace("\\", "/"),
            "gpu": bool(step.get("gpu")),
            "depends_on": list(step.get("depends_on") or []),
        })
    return {"steps": steps, "degraded": False}


def parse_plan(text: str, max_steps: int = MAX_STEPS,
               max_files: int = MAX_FILES_PER_STEP):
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
    plan = normalize_plan(parsed, max_steps, max_files)
    if plan is None:
        return None, "；".join(validate_plan(parsed, max_steps, max_files)) or "拆分结果不合法"
    return plan, ""


def single_step_plan(task: str) -> dict:
    """降级用：整份任务原样作为一步执行，不拆分。"""
    title = " ".join(task.split())[:120]
    return {
        "steps": [{
            "id": 1,
            "title": title,
            "action": title,
            "files": [],
            "verify": "",
            "artifact": "",
            "gpu": False,
            "depends_on": [],
        }],
        "degraded": True,
    }


def self_satisfying_check(step: dict) -> str:
    """验收命令引用了本步自己的产物时记自证。

    返回 warning（只检查该文件是否存在）/ info（只是读取产物）/ ""（未引用）。
    """
    verify = str(step.get("verify") or "")
    names = {path.split("/")[-1] for path in _step_files(step) if path}
    artifact = str(step.get("artifact") or "").strip()
    if artifact:
        names.add(artifact.split("/")[-1])
    names.discard("")
    if not verify or not any(name and name in verify for name in names):
        return ""
    if _EXISTENCE_CHECK_RE.search(verify):
        return "warning"
    return "info"


def repo_view(workspace, budget: int = REPO_VIEW_BUDGET) -> str:
    """给 planner 的仓库视图：REPO_MAP.md（若有）+ 顶层目录，按预算截断。

    同一份内容只渲染一次；REPO_MAP.md 变了或顶层目录变了才重算。
    """
    if workspace is None:
        return ""
    root = Path(workspace)
    try:
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in root.iterdir())
    except OSError:
        return ""
    map_path = root / "REPO_MAP.md"
    try:
        stat = map_path.stat()
        fingerprint = (stat.st_mtime_ns, stat.st_size, tuple(entries))
    except OSError:
        fingerprint = (0, 0, tuple(entries))

    cache_key = str(root.resolve())
    cached = _VIEW_CACHE.get(cache_key)
    if cached and cached[0] == fingerprint:
        return cached[1]

    parts = []
    if map_path.exists():
        try:
            parts.append("### REPO_MAP.md\n" + map_path.read_text()[: budget // 2])
        except OSError:
            pass
    parts.append("### Top level\n" + "\n".join(f"- {name}" for name in entries[:80]))
    text = "\n\n".join(parts)[:budget]
    _VIEW_CACHE[cache_key] = (fingerprint, text)
    return text


class TaskPlanner:
    """调用便宜模型把任务拆成步骤；拆不好就降级成单步。"""

    def __init__(self, dispatcher, role: str = "planner", max_steps: int = MAX_STEPS,
                 max_files: int = MAX_FILES_PER_STEP, workspace=None,
                 repo_budget: int = REPO_VIEW_BUDGET):
        self.dispatcher = dispatcher
        self.role = role
        self.max_steps = max(1, int(max_steps or MAX_STEPS))
        self.max_files = max(1, int(max_files or MAX_FILES_PER_STEP))
        self.workspace = workspace
        self.repo_budget = int(repo_budget or REPO_VIEW_BUDGET)

    def _prompt(self, task: str, acceptance: dict) -> str:
        parts = [f"## Task to split\n\n{task.strip()}\n"]
        if acceptance:
            parts.append("## Acceptance given by the Leader (use verbatim)\n")
            for key in ("inputs", "files", "verify", "outputs", "expected_artifacts"):
                value = acceptance.get(key)
                if isinstance(value, list):
                    value = ", ".join(str(v) for v in value)
                if value:
                    parts.append(f"- {key}: {value}")
            parts.append("")
        view = repo_view(self.workspace, self.repo_budget)
        if view:
            parts.append(f"## Repository view\n{view}\n")
        parts.append(
            f"Return the JSON object with at most {self.max_steps} steps and nothing else."
        )
        return "\n".join(parts)

    def plan(self, task: str, acceptance: Optional[dict] = None) -> dict:
        system = PLANNER_SYSTEM.format(
            max_steps=self.max_steps, max_files=self.max_files
        )
        prompt = self._prompt(task, acceptance or {})
        for attempt in (1, 2):
            try:
                text = self.dispatcher.complete(system, prompt, role=self.role)
            except Exception as exc:
                logger.warning(f"任务拆分调用失败，降级为单步执行：{exc}")
                break
            plan, error = parse_plan(text, self.max_steps, self.max_files)
            if plan is not None:
                logger.info(f"任务已拆成 {len(plan['steps'])} 步")
                return plan
            if attempt == 1:
                logger.warning(f"拆分结果不合格（{error}），重新拆分一次")
        return single_step_plan(task)
