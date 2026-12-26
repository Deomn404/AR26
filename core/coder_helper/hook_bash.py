"""Claude Code 的 Bash 工具前置钩子：沿用框架自己的命令校验。

Claude Code 在每次执行 Bash 之前，把工具调用以 JSON 形式写到本脚本的 stdin。
放行返回 0；拦截返回 2，stderr 的内容会原样回给模型。

读不懂输入时放行，避免钩子格式随版本变化后把 Bash 整个锁死。
"""

import json
import shlex
import sys
from pathlib import Path

# 这些文件由框架维护，模型通过命令行读写会破坏队列和状态。
HARNESS_FILES = ("queue.json", "state.json", ".cycle_counter")

# 超过这么多行的文件不允许用 cat 整份读，必须改用 Read 工具带行数范围。
CAT_LINE_LIMIT = 300


def _segments(command: str):
    """按 shell 控制符切开，逐段检查。"""
    for raw in command.replace("\n", ";").split(";"):
        try:
            tokens = shlex.split(raw)
        except ValueError:
            tokens = raw.split()
        while tokens:
            if "|" in tokens:
                split = tokens.index("|")
                yield tokens[:split]
                tokens = tokens[split + 1:]
            elif "&&" in tokens:
                split = tokens.index("&&")
                yield tokens[:split]
                tokens = tokens[split + 1:]
            elif "||" in tokens:
                split = tokens.index("||")
                yield tokens[:split]
                tokens = tokens[split + 1:]
            else:
                yield tokens
                return


def _recursive(tokens: list) -> bool:
    return any(
        token.startswith("-") and not token.startswith("--") and "r" in token[1:].lower()
        for token in tokens[1:]
    )


def discipline_error(command: str) -> str:
    """工作纪律的代码级拦截，返回拦截原因；空字符串表示放行。

    - 禁止从根目录做全仓递归搜索（`grep -rn ... .`）：先缩小到具体目录或文件。
    - 禁止用 `cat` 整份读取长文件：改用 Read 工具并带行数范围。
    """
    for tokens in _segments(command):
        if not tokens:
            continue
        name = Path(tokens[0]).name
        args = tokens[1:]
        if name in ("grep", "egrep", "fgrep"):
            targets = [a for a in args if not a.startswith("-")]
            if _recursive(tokens) and targets and targets[-1] in (".", "./"):
                return (
                    "this searches the whole workspace. Narrow it down: "
                    "`grep -rn \"<pattern>\" <specific directory or file>`"
                )
        if name == "rg":
            targets = [a for a in args if not a.startswith("-")]
            if targets and targets[-1] in (".", "./"):
                return (
                    "this searches the whole workspace. Narrow it down: "
                    "`rg \"<pattern>\" <specific directory or file>`"
                )
        if name == "cat":
            for arg in args:
                if arg.startswith("-"):
                    continue
                try:
                    path = Path(arg)
                    if not path.is_file() or path.stat().st_size == 0:
                        continue
                    with open(path, "r", errors="ignore") as handle:
                        lines = sum(1 for _ in handle)
                except OSError:
                    continue
                if lines > CAT_LINE_LIMIT:
                    return (
                        f"`{arg}` has {lines} lines; do not cat the whole file. "
                        "Use the Read tool with a line range (offset / limit)."
                    )
    return ""


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        return 0
    if not isinstance(payload, dict) or payload.get("tool_name", "Bash") != "Bash":
        return 0
    tool_input = payload.get("tool_input")
    command = str(tool_input.get("command") or "") if isinstance(tool_input, dict) else ""
    if not command.strip():
        return 0

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from core.tools import ToolRegistry

        ToolRegistry(None)._validate_command(command)
    except ValueError as exc:
        print(f"Blocked by AutoResearcher: {exc}", file=sys.stderr)
        return 2

    reason = discipline_error(command)
    if reason:
        print(f"Blocked by AutoResearcher: {reason}", file=sys.stderr)
        return 2

    touched = [name for name in HARNESS_FILES if name in command]
    if touched:
        print(
            "Blocked by AutoResearcher: "
            f"{', '.join(touched)} is managed by the harness. "
            "Start training runs with the launcher command instead.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
