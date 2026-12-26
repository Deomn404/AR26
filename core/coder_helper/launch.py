"""把一项训练挂进持久队列 —— 供 Claude Code 的 Bash 工具调用。

用法（`--` 之后是训练命令本身）：

    python3 <repo>/core/coder_helper/launch.py --workspace <workspace> \
        --name "lr sweep" --log logs/T1.log --result result_T1.json \
        -- python train.py --lr 0.1

只负责入队，不启动进程；框架随后按并发上限启动、监控并裁决。
输出一行 JSON：入队成功 {"status": "queued", "id": ...}，被拒绝 {"error": ...}。
"""

import argparse
import json
import sys
from pathlib import Path


def inside_workspace(workspace: Path, relative: str) -> str:
    """日志 / 结果文件只能落在工作区内。"""
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"path must be relative to the workspace: {relative}")
    return path.as_posix()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own, rest = [], []
    if "--" in argv:
        split = argv.index("--")
        own, rest = argv[:split], argv[split + 1:]
    else:
        own, rest = argv, []

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--name", default="")
    parser.add_argument("--log", default="")
    parser.add_argument("--result", default="result.json")
    parser.add_argument("--hypothesis", default="")
    parser.add_argument("--criteria", default="")
    parser.add_argument("--gpu", default="")
    parser.add_argument("--max-items", type=int, default=20)
    args = parser.parse_args(own)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from core.queue import TrainingQueue
        from core.tools import ToolRegistry

        if not rest:
            raise ValueError("missing training command after `--`")
        command = " ".join(rest)
        ToolRegistry(None)._validate_command(command)
        workspace = Path(args.workspace).resolve()
        log_file = inside_workspace(workspace, args.log or "logs/run.log")
        result_file = inside_workspace(workspace, args.result or "result.json")
        item = TrainingQueue(workspace, max_items=args.max_items).add(
            name=args.name,
            command=command,
            log_file=log_file,
            result_file=result_file,
            hypothesis=args.hypothesis,
            success_criteria=args.criteria,
            gpu=args.gpu or None,
        )
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 1
    if item is None:
        print(json.dumps({"status": "ignored", "reason": "duplicate command or queue is full"}))
        return 1
    print(json.dumps({"status": "queued", "id": item["id"], "name": item["name"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
