"""
Human Decision Queue — 把真正需要人类拍板的方向性问题落成一份文档。

设计原则：
- 只记录高置信度需要人类参与的问题：leader 显式声明，或 harness 命中硬停条件
  （对齐门连续拦截、连续无效轮次停机）。常规参数选择不往这里写。
- 文件 append-only：问题 + 原因 + 选项 + `Answer` 占位。人类直接编辑 Answer 行。
- 重启后，已回答条目注入 leader 上下文（Human Decisions），人类方向优先于模型判断；
  未回答条目只作为提醒，不阻塞自治循环。
"""

import logging
import re
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("autoresearcher.human")

FILE_NAME = "HUMAN_QUESTIONS.md"
PLACEHOLDER = "_（待填写）_"

_HEADER = """# ⚠️ 需要人类决定的问题

> 本文件由 harness 自动维护。只有**高置信度需要人类拍板**的方向性问题才会被追加到这里。
> 回答方式：把对应条目的 `**Answer:**` 从占位符改成你的决定（可多行），保存后重启进程。
> 重启后，已回答的条目会作为 "Human Decisions" 注入 leader 上下文，作为最高优先级依据；
> 已回答的条目不要删除——它会持续影响后续决策。
"""


def _parse(text: str) -> list:
    entries = []
    for block in re.split(r"\n(?=## Q\d+)", text or ""):
        match = re.match(r"## Q(\d+)", block.strip())
        if not match:
            continue

        def field(name: str) -> str:
            found = re.search(rf"\*\*{name}:\*\*\s*(.*)", block)
            return found.group(1).strip() if found else ""

        answer_match = re.search(
            r"\*\*Answer:\*\*\s*(.*?)(?=\n\*\*|\n## |\Z)", block, re.DOTALL
        )
        answer = (answer_match.group(1).strip() if answer_match else "")
        options_match = re.search(r"\*\*Options:\*\*\n((?:- .*\n?)+)", block)
        options = []
        if options_match:
            options = [
                line.strip()[2:].strip()
                for line in options_match.group(1).splitlines()
                if line.strip().startswith("- ")
            ]
        entries.append(
            {
                "id": f"Q{match.group(1)}",
                "question": field("Question"),
                "reason": field("Why this needs a human"),
                "options": options,
                "raised": field("Raised"),
                "cycle": field("Raised at cycle"),
                "answer": "" if answer in ("", PLACEHOLDER) else answer,
            }
        )
    return entries


class HumanQueue:
    """维护 workspace/HUMAN_QUESTIONS.md。"""

    def __init__(self, workspace: Path):
        self.path = Path(workspace) / FILE_NAME
        self._entries: list = []
        self.refresh()

    def refresh(self):
        if not self.path.exists():
            self._entries = []
            return
        try:
            self._entries = _parse(self.path.read_text())
        except OSError as exc:
            logger.warning(f"读取 {self.path} 失败：{exc}")
            self._entries = []

    def entries(self) -> list:
        return list(self._entries)

    def pending(self) -> list:
        return [e for e in self._entries if not e.get("answer")]

    def answered(self, limit: int = 5) -> list:
        answered = [e for e in self._entries if e.get("answer")]
        return answered[-limit:]

    def add(self, question: str, options=None, reason: str = "",
            cycle=None, dedupe: bool = True) -> Optional[dict]:
        question = " ".join((question or "").split())
        if not question:
            return None
        if dedupe and any(e.get("question") == question for e in self._entries):
            return None
        entry = {
            "id": f"Q{len(self._entries) + 1}",
            "question": question,
            "reason": " ".join((reason or "").split()),
            "options": [str(o).strip() for o in (options or []) if str(o).strip()][:4],
            "raised": time.strftime("%Y-%m-%d %H:%M"),
            "cycle": "" if cycle is None else str(cycle),
            "answer": "",
        }
        self._entries.append(entry)
        self._save()
        logger.warning(f"需要人类决定（{entry['id']}）：{question} —— 见 {self.path}")
        return entry

    def _save(self):
        try:
            self.path.write_text(self.render())
        except OSError as exc:
            logger.warning(f"写入 {self.path} 失败：{exc}")

    def render(self) -> str:
        parts = [_HEADER]
        for entry in self._entries:
            lines = [f"## {entry['id']}", "", f"**Question:** {entry['question']}"]
            if entry.get("reason"):
                lines.append(f"**Why this needs a human:** {entry['reason']}")
            if entry.get("options"):
                lines.append("**Options:**")
                lines.extend(f"- {option}" for option in entry["options"])
            raised = entry.get("raised") or ""
            lines.append(f"**Raised:** {raised}")
            lines.append(f"**Raised at cycle:** {entry.get('cycle') or '-'}")
            lines.append(f"**Answer:** {entry.get('answer') or PLACEHOLDER}")
            parts.append("\n".join(lines))
        return "\n\n".join(parts).rstrip() + "\n"
