"""按角色做一次真实 API 连通性验证。

用法（在仓库根目录）：
    .venv/bin/python scripts/smoke_llm.py --role leader
    .venv/bin/python scripts/smoke_llm.py --role code

它只做一件事：用 config.yaml 里解析出的该角色 profile 发一次真实请求，
打印延迟、回复开头，以及 leader 角色的决策是否能通过结构校验。
不启动训练、不需要 GPU。
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.agents import AgentDispatcher  # noqa: E402


def build_dispatcher(config: dict) -> AgentDispatcher:
    agent = (config or {}).get("agent", {}) or {}
    return AgentDispatcher(
        model=agent.get("model", "claude-sonnet-4-6"),
        provider=agent.get("provider", "anthropic"),
        max_steps=agent.get("max_steps_per_cycle", 3),
        base_url=agent.get("base_url", ""),
        api_key_env=agent.get("api_key_env", ""),
        auth_token_env=agent.get("auth_token_env", ""),
        profiles=agent.get("profiles", {}) or {},
        tool_protocol=agent.get("tool_protocol", "auto"),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", default="leader", help="leader / code / idea / writing")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = yaml.safe_load(open(args.config))
    try:
        dispatcher = build_dispatcher(config)
    except ValueError as exc:
        print(f"\n配置不完整：{exc}")
        print("把 config.yaml 里对应 profile 的 model / base_url 填好再跑。")
        return 2

    profile = dispatcher._profile_for(args.role)
    print(f"\n角色 {args.role} → {profile['provider_label']}/{profile['model']}")
    print(f"  base_url={profile['base_url']}")
    print(f"  key_env={profile['api_key_env']} key={'SET' if profile['api_key'] else 'MISSING'}")
    if not profile["api_key"]:
        print(f"\n缺少密钥，先 export {profile['api_key_env']}=...")
        return 2

    started = time.time()
    reply = dispatcher._call_llm(
        system="你是一个连通性测试助手。用一句中文回答。",
        messages=[{"role": "user", "content": "回复：链路正常"}],
        role=args.role,
    )
    elapsed = time.time() - started
    print(f"\n延迟 {elapsed:.2f}s")
    print(f"回复：{(reply or '').strip()[:300]}")

    if args.role == "leader":
        decision, error = dispatcher._validate_decision(reply)
        print(f"决策校验：{'通过 → ' + str(decision) if not error else '未通过（' + error + '）'}")
        print("注：这条只是连通性探针，回复未必是合法决策，失败不代表配置有问题。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
