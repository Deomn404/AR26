"""
Training Queue — 让 leader 一次把「不需要等结果就能决定」的独立实验全部挂进队列。

设计：
- 队列持久化在 workspace/queue.json，进程重启后仍可恢复（running 项按 pid 判活）。
- 并发由 experiment.max_parallel 控制，其余 pending 排队，不再靠“阻塞等待”隐式串行。
- 每项自带 log_file / result_file，裁决按项读取契约，互不覆盖。
- 超时（max_runtime_hours）与日志停滞（log_stale_minutes）由 loop 的看门狗处理。
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger("autoresearcher.queue")

FILE_NAME = "queue.json"
TERMINAL = {"done", "failed", "timeout", "stalled", "cancelled", "skipped"}


class TrainingQueue:
    def __init__(self, workspace: Path, max_items: int = 20):
        self.path = Path(workspace) / FILE_NAME
        self.max_items = max(1, int(max_items))
        self._items: list = []
        self.load()

    # --- 持久化 ---------------------------------------------------------
    def load(self):
        if not self.path.exists():
            self._items = []
            return
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(f"读取 {self.path} 失败，按空队列处理：{exc}")
            self._items = []
            return
        items = data.get("items") if isinstance(data, dict) else data
        self._items = [item for item in (items or []) if isinstance(item, dict)]

    def save(self):
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"items": self._items}, ensure_ascii=False, indent=2)
            )
            tmp.replace(self.path)
        except OSError as exc:
            logger.warning(f"写入 {self.path} 失败：{exc}")

    # --- 查询 -----------------------------------------------------------
    def items(self) -> list:
        return list(self._items)

    def get(self, item_id: str) -> Optional[dict]:
        for item in self._items:
            if item.get("id") == item_id:
                return item
        return None

    def pending(self) -> list:
        return [item for item in self._items if item.get("status") == "pending"]

    def running(self) -> list:
        return [item for item in self._items if item.get("status") == "running"]

    def active(self) -> list:
        return [item for item in self._items if item.get("status") not in TERMINAL]

    def terminal(self) -> list:
        return [item for item in self._items if item.get("status") in TERMINAL]

    def unjudged(self) -> list:
        return [
            item
            for item in self._items
            if item.get("status") in TERMINAL and not item.get("judged")
        ]

    # --- 变更 -----------------------------------------------------------
    def add(
        self,
        name: str,
        command: str,
        log_file: str,
        result_file: str = "result.json",
        hypothesis: str = "",
        success_criteria: str = "",
        gpu: Optional[str] = None,
        cycle: Optional[int] = None,
    ) -> Optional[dict]:
        command = " ".join((command or "").split())
        if not command:
            return None
        for item in self.active():
            if item.get("command") == command:
                logger.info(f"队列已有相同命令，忽略重复入队：{command[:80]}")
                return None
        if len(self.pending()) >= self.max_items:
            logger.warning(f"队列 pending 已达上限 {self.max_items}，拒绝入队")
            return None

        item_id = f"T{len(self._items) + 1}"
        item = {
            "id": item_id,
            "name": (name or "").strip() or command[:40],
            "command": command,
            "log_file": log_file or f"logs/{item_id}.log",
            "result_file": result_file or "result.json",
            "hypothesis": (hypothesis or "").strip(),
            "success_criteria": (success_criteria or "").strip(),
            "gpu": gpu,
            "status": "pending",
            "pid": None,
            "cycle": cycle,
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "elapsed_hours": None,
            "exit_code": None,
            "terminal_state": "",
            "verdict": "",
            "reason": "",
            "judged": False,
        }
        self._items.append(item)
        self.save()
        logger.info(f"实验入队 {item_id}：{item['name']}（{command[:70]}）")
        return item

    def mark_running(self, item_id: str, pid: int):
        item = self.get(item_id)
        if not item:
            return
        item.update(
            {"status": "running", "pid": int(pid), "started_at": time.time(), "reason": ""}
        )
        self.save()

    def mark_terminal(
        self,
        item_id: str,
        status: str,
        *,
        exit_code: Optional[int] = None,
        terminal_state: str = "",
        reason: str = "",
    ):
        item = self.get(item_id)
        if not item:
            return
        started = item.get("started_at") or time.time()
        item.update(
            {
                "status": status,
                "exit_code": exit_code,
                "terminal_state": terminal_state,
                "finished_at": time.time(),
                "elapsed_hours": (time.time() - started) / 3600.0,
                "reason": reason,
            }
        )
        self.save()

    def mark_judged(self, item_id: str, verdict: str, reason: str = ""):
        item = self.get(item_id)
        if not item:
            return
        item["judged"] = True
        item["verdict"] = verdict or ""
        if reason and not item.get("reason"):
            item["reason"] = reason[:300]
        self.save()

    def skip_unfinished(self, reason: str):
        for item in self.active():
            self.mark_terminal(item["id"], "skipped", reason=reason)

    def summary(self, limit: int = 6) -> str:
        """供 leader 上下文使用：正在跑 / 排队中 / 最近结束的几项。"""
        lines = []
        running = self.running()
        pending = self.pending()
        if running:
            lines.append("Running:")
            lines.extend(
                f"- {i['id']} {i['name']} (pid={i.get('pid')}, log={i['log_file']})"
                for i in running[:limit]
            )
        if pending:
            lines.append("Pending:")
            lines.extend(f"- {i['id']} {i['name']}" for i in pending[:limit])
        recent = [i for i in self._items if i.get("status") in TERMINAL][-limit:]
        if recent:
            lines.append("Recent:")
            lines.extend(
                f"- {i['id']} {i['name']}: {i['status']}"
                + (f" ({i['verdict']})" if i.get("verdict") else "")
                for i in recent
            )
        return "\n".join(lines)
