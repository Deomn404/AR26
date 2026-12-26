"""工作区快照：用真实文件变化判断交付，而不是看模型自己的说法。

快照只记录「相对路径 → (大小, 修改时间)」，成本低，可以在一次会话里反复调用。
框架自己维护的文件（队列、状态、计数器、拆分记录）不算作交付物。
"""

from __future__ import annotations

import os
from pathlib import Path

# 框架维护 / 纯缓存的路径，模型会话期间它们的变化不代表交付。
IGNORED_DIRS = {"__pycache__", ".pytest_cache", ".git", "node_modules"}
IGNORED_FILES = {
    "queue.json", "state.json", ".cycle_counter", ".cycle_times",
    ".brief_meta.json", "autoresearcher.log",
}
IGNORED_PREFIXES = ("runs/_harness/",)


def _is_ignored(relative: str) -> bool:
    if any(part in IGNORED_DIRS for part in relative.split("/")[:-1]):
        return True
    if relative in IGNORED_FILES or relative.endswith((".pyc", ".pyo")):
        return True
    return any(relative.startswith(prefix) for prefix in IGNORED_PREFIXES)


def snapshot(root) -> dict:
    """返回 {相对路径: (大小, 修改时间)}；读不到的文件跳过。"""
    root = Path(root)
    result = {}
    if not root.exists():
        return result
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]
        for name in files:
            path = Path(current) / name
            relative = path.relative_to(root).as_posix()
            if _is_ignored(relative):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            result[relative] = (stat.st_size, stat.st_mtime_ns)
    return result


def diff(before: dict, after: dict) -> dict:
    """对比两份快照，得到新增 / 修改 / 删除的文件。"""
    return {
        "added": sorted(set(after) - set(before)),
        "modified": sorted(k for k in set(before) & set(after) if before[k] != after[k]),
        "removed": sorted(set(before) - set(after)),
    }


def has_changes(changes: dict) -> bool:
    return any(changes.get(key) for key in ("added", "modified", "removed"))
