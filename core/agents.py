"""
AutoResearcher Agent Dispatcher

Leader-Worker architecture for efficient token usage:
- Leader: Central decision-maker, persistent conversation within a cycle
- Workers: Specialized agents (idea/code/writing), spawned on demand

Only ONE worker runs at a time. Others idle at zero token cost.

Tool use is implemented via a provider-agnostic text protocol. The LLM
emits <tool_call>{...}</tool_call> blocks, the dispatcher executes each
call through the ToolRegistry, and results are fed back as
<tool_result name="...">...</tool_result> blocks in the next user turn.
The loop runs until the worker produces a response with no tool calls
(the final answer) or max_turns is exceeded. This works uniformly
across all four providers — the API SDKs don't use their native
tool-use protocol, and the CLI providers are simply text oracles.
"""

import json
import logging
import os
import re
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError, model_validator

logger = logging.getLogger("autoresearcher.agents")


# Agent definitions directory
AGENTS_DIR = Path(__file__).parent.parent / "agents"


# Tool-use text protocol
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
# Triple-backtick fenced blocks are stripped before parsing so that LLMs can
# illustrate the protocol inside code fences without triggering real tool
# execution. Matches ``` with an optional language tag through the next ```.
_FENCED_BLOCK_RE = re.compile(r"```[^\n]*\n.*?```", re.DOTALL)


class LeaderDecision(BaseModel):
    """Leader 的决策结构。字段校验失败即视为本轮决策不合法，不再降级成
    “看起来像要跑实验”的猜测。"""

    action: Literal["experiment", "wait", "report"]
    agent: Literal["code", "idea", "writing"] = "code"
    task: str = ""
    hypothesis: str = ""
    success_criteria: str = ""
    reason: str = ""
    decision: str = ""
    milestone: str = ""
    pivot_reason: str = ""
    needs_human: bool = False
    human_question: str = ""
    human_options: list = Field(default_factory=list)
    experiments: list = Field(default_factory=list)

    @model_validator(mode="after")
    def _require_human_question(self):
        if self.needs_human and not self.human_question.strip():
            raise ValueError("needs_human=true 时必须给出 human_question")
        return self

    @model_validator(mode="after")
    def _require_task_for_experiment(self):
        if self.action != "experiment":
            return self
        if self.experiments:
            for item in self.experiments:
                if not isinstance(item, dict) or not str(item.get("task") or "").strip():
                    raise ValueError("experiments 每项必须是含非空 task 的对象")
            return self
        if not self.task.strip():
            raise ValueError("action=experiment 时必须给出非空 task 或 experiments")
        return self


def _extract_json_object(text: str) -> Optional[str]:
    """从任意文本里取出第一个括号配平的 JSON 对象。

    贪心正则在嵌套对象上会多吞或少吞，这里按深度扫描，避免 `{"a": {"b": 1}}`
    被截断。
    """
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start:idx + 1]
        start = text.find("{", start + 1)
    return None


class AgentDispatcher:
    """Dispatches tasks to specialized agents.

    The Leader agent decides what to do, then dispatches to workers:
    - idea_agent: Literature search, hypothesis formation
    - code_agent: Experiment implementation and execution
    - writing_agent: Report generation and paper writing

    Each worker has a minimal tool set (3-5 tools) to reduce token overhead.
    """

    WORKER_CONFIGS = {
        "idea": {
            "prompt_file": "idea_agent.md",
            "max_turns": 12,
            "tools": ["search_papers", "search_arxiv", "get_paper", "write_file", "read_file"],
        },
        "code": {
            "prompt_file": "code_agent.md",
            "max_turns": 40,
            "tools": [
                "run_shell", "launch_experiment", "write_file",
                "read_file", "list_files", "list_tree", "search_code",
            ],
        },
        "writing": {
            "prompt_file": "writing_agent.md",
            "max_turns": 30,
            "tools": ["write_file", "read_file", "list_files", "search_code"],
        },
    }

    # Model mapping between providers
    MODEL_MAP = {
        # Anthropic ↔ OpenAI equivalents
        "claude-sonnet-4-6": "codex-5.3",     # Fast tier
        "claude-opus-4-6": "gpt-5.4",          # Strongest tier
        "codex-5.3": "claude-sonnet-4-6",
        "gpt-5.4": "claude-opus-4-6",
    }

    # Supported providers:
    #   "anthropic"  — Anthropic-compatible SDK endpoint (default auth env: ANTHROPIC_API_KEY)
    #   "openai"     — OpenAI-compatible SDK endpoint (default auth env: OPENAI_API_KEY)
    #   "claude_cli" — `claude -p` subprocess, uses Claude Code / Pro / Max subscription
    #   "codex_cli"  — `codex exec` subprocess, uses ChatGPT Plus / Pro subscription
    SUPPORTED_PROVIDERS = ("anthropic", "openai", "claude_cli", "codex_cli")

    # Domestic / OpenAI-compatible API presets. Set `provider` to one of these
    # to run on a Chinese LLM API instead of a Claude/Codex subscription — the
    # preset just fills in the OpenAI-compatible base_url and default key env
    # (both still overridable in config) and routes via the "openai" path.
    #   name -> (base_url, default api-key env var)
    PROVIDER_PRESETS = {
        "deepseek":  ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
        "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
        "qwen":      ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
        "moonshot":  ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
        "kimi":      ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
        "zhipu":     ("https://open.bigmodel.cn/api/paas/v4", "ZHIPUAI_API_KEY"),
        "glm":       ("https://open.bigmodel.cn/api/paas/v4", "ZHIPUAI_API_KEY"),
    }

    # 角色 → LLM 配置的解析顺序：先找角色专属 profile，再找通配 profile，最后回落全局。
    # guard 是对齐门与自检用的角色，默认回落到 default（便宜模型）即可。
    ROLE_FALLBACKS = {
        "leader": ("leader", "default"),
        "worker": ("worker", "default"),
        "guard": ("guard", "default"),
    }

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        provider: str = "anthropic",
        max_steps: int = 3,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_key_env: str = "",
        auth_token: Optional[str] = None,
        auth_token_env: str = "",
        profiles: Optional[dict] = None,
        tool_protocol: str = "auto",
    ):
        # "auto"：SDK 型 provider 用原生 function calling，CLI 型 provider 只能用
        # 文本协议；"text"：强制文本协议（保留给 CLI provider 与回归测试）。
        if tool_protocol not in ("auto", "text"):
            raise ValueError("tool_protocol 只能是 'auto' 或 'text'")
        self.tool_protocol = tool_protocol
        self.max_steps = max_steps
        self.llm_profiles = {
            "default": self._build_profile(
                {
                    "provider": provider,
                    "model": model,
                    "base_url": base_url,
                    "api_key": api_key,
                    "api_key_env": api_key_env,
                    "auth_token": auth_token,
                    "auth_token_env": auth_token_env,
                },
                role="default",
            )
        }
        # 按角色覆盖（如 leader 用前沿模型、code 用便宜模型）。
        # 同一服务商下未显式给出的字段自动继承全局配置；换服务商时不继承
        # base_url / 密钥来源，避免把 A 家的 key 发到 B 家的端点。
        for role, spec in (profiles or {}).items():
            if not isinstance(spec, dict):
                raise ValueError(f"agent.profiles.{role} 必须是映射（mapping）")
            base = self.llm_profiles["default"]
            provider = str(spec.get("provider") or base["provider_label"]).strip()
            same_vendor = provider == base["provider_label"]
            merged = {
                "provider": provider,
                "model": spec.get("model") or base["model"],
                "base_url": spec.get("base_url") or (base["base_url"] if same_vendor else ""),
                "api_key_env": spec.get("api_key_env")
                or (base["api_key_env"] if same_vendor else ""),
                "auth_token_env": spec.get("auth_token_env")
                or (base["auth_token_env"] if same_vendor else ""),
                "api_key": spec.get("api_key"),
                "auth_token": spec.get("auth_token"),
            }
            # 换服务商却没给 base_url 时会静默打到 SDK 默认端点（拿着 B 家的 key
            # 去请求 A 家），启动时就报错，比训练前才 401 更容易定位。
            if not same_vendor and not merged["base_url"]:
                raise ValueError(
                    f"agent.profiles.{role} 更换了服务商（{provider}）但没填 base_url"
                )
            self.llm_profiles[role] = self._build_profile(merged, role=role)

        # 兼容旧字段：默认 profile 仍然暴露为 self.provider / self.model 等。
        default = self.llm_profiles["default"]
        self.provider_label = default["provider_label"]
        self.provider = default["provider"]
        self.model = default["model"]
        self.base_url = default["base_url"]
        self.api_key = default["api_key"]
        self.auth_token = default["auth_token"]
        self._leader_history = []
        # 启动时把每个角色最终解析到的模型打出来，避免 profile 写错却静默回落。
        for name, prof in self.llm_profiles.items():
            logger.info(
                f"LLM profile '{name}': {prof['provider_label']}/{prof['model']} "
                f"base_url={prof['base_url']} key_env={prof['api_key_env'] or '-'}"
            )

    def _build_profile(self, spec: dict, role: str = "default") -> dict:
        """把一份配置展开成可直接调用的 profile（含国产预设展开与密钥解析）。"""
        provider = str(spec.get("provider") or "anthropic").strip()
        provider_label = provider
        base_url = str(spec.get("base_url") or "").strip()
        api_key_env = str(spec.get("api_key_env") or "").strip()
        # 把国产预设（deepseek / qwen / kimi / glm ...）展开成 OpenAI 兼容路径；
        # 显式填写的 base_url / api_key_env 优先于预设默认值。
        preset = self.PROVIDER_PRESETS.get(provider)
        if preset:
            preset_base_url, preset_key_env = preset
            base_url = base_url or preset_base_url
            api_key_env = api_key_env or preset_key_env
            provider = "openai"
        if provider not in self.SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unknown provider '{provider}'. Supported: {self.SUPPORTED_PROVIDERS} "
                f"or a domestic preset {tuple(self.PROVIDER_PRESETS)}"
            )
        model = str(spec.get("model") or "").strip()
        if not model:
            raise ValueError(f"agent profile '{role}' 缺少 model")
        return {
            "role": role,
            "provider": provider,
            "provider_label": provider_label,
            "model": model,
            "base_url": base_url or None,
            "api_key_env": api_key_env,
            "auth_token_env": str(spec.get("auth_token_env") or "").strip(),
            "api_key": spec.get("api_key") or self._resolve_secret(api_key_env),
            "auth_token": spec.get("auth_token") or self._resolve_secret(
                str(spec.get("auth_token_env") or "")
            ),
        }

    def _profile_for(self, role: str) -> dict:
        """解析某个角色该用哪份 profile。"""
        for key in self.ROLE_FALLBACKS.get(role, (role, "worker", "default")):
            if key in self.llm_profiles:
                return self.llm_profiles[key]
        return self.llm_profiles["default"]

    @staticmethod
    def _resolve_secret(env_name: str) -> Optional[str]:
        env_name = (env_name or "").strip()
        if not env_name:
            return None
        return os.environ.get(env_name)

    def dispatch_leader(self, task: str, context: dict) -> dict:
        """Send a task to the Leader agent.

        The Leader maintains conversation history within a cycle for
        coherent multi-step reasoning. History is cleared between cycles.

        Args:
            task: "think" or "reflect"
            context: Current state (brief, memory, results, etc.)

        Returns:
            Leader's decision as a dict
        """
        system_prompt = self._load_prompt("leader.md")

        messages = list(self._leader_history)
        messages.append({
            "role": "user",
            "content": self._format_leader_input(task, context),
        })

        response = self._call_llm(system=system_prompt, messages=messages, role="leader")

        decision, error = self._validate_decision(response)
        if error:
            # 一次修复重试：把校验错误原样回灌，要求只输出合法 JSON。
            # 只重试一次，避免模型反复输出坏格式时无限耗时。
            logger.warning(f"Leader 决策不合法（{error}），发起一次修复重试")
            repair_messages = messages + [
                {"role": "assistant", "content": response},
                {
                    "role": "user",
                    "content": (
                        f"你上一条回复不合法：{error}\n"
                        "请只输出一个符合要求的 JSON 对象，不要任何解释文字。"
                    ),
                },
            ]
            response = self._call_llm(
                system=system_prompt, messages=repair_messages, role="leader"
            )
            messages = repair_messages
            decision, error = self._validate_decision(response)

        # Persist conversation for within-cycle coherence
        self._leader_history = messages + [{"role": "assistant", "content": response}]

        if error:
            # 显式失败，绝不降级成“看起来要跑实验”的猜测。
            logger.error(f"Leader 决策在修复重试后仍不合法：{error}")
            return {"action": "wait", "reason": f"决策解析失败：{error}"}

        return decision

    def complete(self, system: str, user: str, role: str = "guard") -> str:
        """单轮文本调用（无工具、无历史），给规划 / 对齐检查这类一次性任务用。

        `role` 决定用哪个 profile：默认 guard → 回落 default，也就是最便宜的那档模型。
        """
        return self._call_llm(
            system=system, messages=[{"role": "user", "content": user}], role=role
        )

    def _validate_decision(self, response: str) -> tuple[Optional[dict], str]:
        """把 leader 的自由文本校验成结构化决策。

        Returns:
            (decision, error)。decision 为 None 时 error 说明失败原因。
        """
        payload = _extract_json_object(response or "")
        if payload is None:
            return None, "未找到 JSON 对象"
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            return None, f"JSON 语法错误：{exc}"
        try:
            decision = LeaderDecision.model_validate(parsed)
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first.get("loc", ())) or "根字段"
            return None, f"{loc}: {first.get('msg', '校验失败')}"
        return decision.model_dump(), ""

    def dispatch_worker(self, agent_type: str, task: str, tool_registry) -> dict:
        """Dispatch a task to a worker agent and run its tool-use loop.

        Workers are stateless across dispatches — each call starts with a
        fresh conversation. Within a single dispatch the conversation is
        multi-turn: the worker may emit tool calls, receive results, and
        continue reasoning until it produces a final answer (a response
        containing no <tool_call> blocks).

        Args:
            agent_type: "idea", "code", or "writing".
            task: Task description from the Leader.
            tool_registry: ToolRegistry that provides `get_tools_for` and
                `execute_tool`. The registry itself is passed in so this
                module does not have a hard import dependency on tools.py.

        Returns:
            Dict with at minimum `agent` and `response`. If the worker
            called `launch_experiment`, the PID and log_file from that
            tool result are also surfaced at the top level so the loop's
            EXECUTE → MONITOR handoff keeps working.
        """
        if agent_type not in self.WORKER_CONFIGS:
            raise ValueError(f"Unknown agent type: {agent_type}")
        if tool_registry is None:
            raise TypeError(
                "dispatch_worker requires a tool_registry with "
                "`get_tools_for(agent_type)` and `execute_tool(name, args)` "
                "methods. Pass a ToolRegistry configured with an empty tool "
                "list if you want a tool-less worker."
            )

        config = self.WORKER_CONFIGS[agent_type]
        base_prompt = self._load_prompt(config["prompt_file"])
        tool_defs = tool_registry.get_tools_for(agent_type)
        system_prompt = base_prompt + "\n\n" + self._render_tools_section(tool_defs)
        max_turns = config["max_turns"]
        worker_profile = self._profile_for(agent_type)

        # codex_cli hard-codes its own agentic tool loop; it will ignore the
        # <tool_call> protocol and silently act on its own. That breaks the
        # EXECUTE → MONITOR handoff (no PID, no log_file from ToolRegistry).
        # Leader/think dispatches are fine (they do not use tools) but worker
        # dispatches will likely return a non-authoritative summary. Warn once
        # per dispatch so users see it in the log without it becoming noise.
        if worker_profile["provider"] == "codex_cli" and tool_defs:
            logger.warning(
                "codex_cli is being used as a worker provider; its CLI does "
                "not support disabling built-in tools, so it may bypass the "
                "ToolRegistry and the resulting PID/log_file cannot be "
                "recovered. For worker dispatches prefer claude_cli, "
                "anthropic, or openai."
            )

        logger.info(
            f"Dispatching {agent_type} agent [{worker_profile['provider_label']}/"
            f"{worker_profile['model']}]: {task[:100]}..."
        )

        # SDK 型 provider 走原生 function calling：格式由厂商保证，模型要么返回
        # 合法调用结构，要么就不调用工具，不存在“把调用写进代码块”的漂移。
        if self._use_native_tools(worker_profile, tool_defs):
            logger.info(f"Worker {agent_type}: native tool calling")
            last_response, tool_results_log = self._run_native_worker(
                task=task,
                system=system_prompt,
                tool_registry=tool_registry,
                profile=worker_profile,
                tool_defs=tool_defs,
                max_turns=max_turns,
            )
            result = self._parse_worker_response(last_response, agent_type, tool_results_log)
            logger.info(f"Worker {agent_type} completed: {str(result)[:200]}")
            return result

        messages = [{"role": "user", "content": task}]
        last_response = ""
        tool_results_log: list[dict] = []

        for turn in range(1, max_turns + 1):
            last_response = self._call_llm(
                system=system_prompt, messages=messages, role=agent_type
            )

            tool_calls = self._parse_tool_calls(last_response)
            if not tool_calls:
                # No tool calls → worker has produced its final answer.
                break

            # Echo the assistant turn so the next LLM call sees the history.
            messages.append({"role": "assistant", "content": last_response})

            # Execute each call and build a single user turn with all results.
            result_blocks = []
            for call in tool_calls:
                name = call.get("name", "")
                args = call.get("args", {}) or {}
                if not isinstance(args, dict):
                    tool_output = json.dumps({"error": "`args` must be a JSON object"})
                else:
                    tool_output = tool_registry.execute_tool(name, args)
                tool_results_log.append({"name": name, "args": args, "output": tool_output})
                result_blocks.append(
                    f'<tool_result name="{name}">\n{tool_output}\n</tool_result>'
                )

            messages.append({
                "role": "user",
                "content": "\n\n".join(result_blocks),
            })
        else:
            # for/else: executed only when the loop exhausts max_turns without break.
            logger.warning(
                f"Worker {agent_type} hit max_turns={max_turns} "
                f"with tool calls still pending; returning last response."
            )

        result = self._parse_worker_response(last_response, agent_type, tool_results_log)
        logger.info(f"Worker {agent_type} completed: {str(result)[:200]}")
        return result

    def _use_native_tools(self, profile: dict, tool_defs: list) -> bool:
        """只有 SDK 型 provider 支持原生 function calling；CLI 型只能走文本协议。"""
        if not tool_defs or self.tool_protocol == "text":
            return False
        return profile["provider"] in ("openai", "anthropic")

    def _run_native_worker(self, task: str, system: str, tool_registry,
                           profile: dict, tool_defs: list, max_turns: int):
        """原生 function calling 的 worker 循环，返回 (最终文本, 工具调用记录)。"""
        if profile["provider"] == "openai":
            return self._run_native_openai(task, system, tool_registry, profile, tool_defs, max_turns)
        return self._run_native_anthropic(task, system, tool_registry, profile, tool_defs, max_turns)

    def _run_native_openai(self, task: str, system: str, tool_registry,
                           profile: dict, tool_defs: list, max_turns: int):
        import openai

        if not profile["api_key"]:
            raise RuntimeError(
                f"agent profile '{profile['role']}' 缺少 API key："
                f"请设置环境变量 {profile['api_key_env'] or '(未配置 api_key_env)'}"
            )
        client_kwargs = {"api_key": profile["api_key"]}
        if profile["base_url"]:
            client_kwargs["base_url"] = profile["base_url"]
        client = openai.OpenAI(**client_kwargs)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
            for tool in tool_defs
        ]
        messages = [{"role": "user", "content": task}]
        text = ""
        tool_log: list[dict] = []

        for _ in range(max_turns):
            response = client.chat.completions.create(
                model=profile["model"],
                max_tokens=4096,
                messages=[{"role": "system", "content": system}] + messages,
                tools=tools,
            )
            message = response.choices[0].message
            # 只在有文本时覆盖：最后一轮若只返回 tool_calls、content 为空，
            # 直接覆盖会把前面已经写好的答复抹成空字符串。
            content = (message.content or "").strip()
            if content:
                text = content
            raw_calls = list(getattr(message, "tool_calls", None) or [])
            if not raw_calls:
                break

            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments or "{}",
                        },
                    }
                    for call in raw_calls
                ],
            })
            for call in raw_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                if not isinstance(args, dict):
                    # 参数坏了不静默重试：把错误回灌，让模型下一轮自己修正。
                    args = {}
                    output = json.dumps(
                        {"error": "`arguments` 不是合法的 JSON 对象"}, ensure_ascii=False
                    )
                else:
                    output = tool_registry.execute_tool(name, args)
                tool_log.append({"name": name, "args": args, "output": output})
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
        else:
            logger.warning(f"Native worker hit max_turns={max_turns} with tool calls pending")

        return text, tool_log

    def _run_native_anthropic(self, task: str, system: str, tool_registry,
                              profile: dict, tool_defs: list, max_turns: int):
        import anthropic

        client_kwargs = {}
        if profile["base_url"]:
            client_kwargs["base_url"] = profile["base_url"]
        if profile["api_key"]:
            client_kwargs["api_key"] = profile["api_key"]
        if profile["auth_token"]:
            client_kwargs["auth_token"] = profile["auth_token"]
        client = anthropic.Anthropic(**client_kwargs)

        tools = [
            {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "input_schema": tool.get("input_schema", {"type": "object", "properties": {}}),
            }
            for tool in tool_defs
        ]
        messages = [{"role": "user", "content": task}]
        text = ""
        tool_log: list[dict] = []

        for _ in range(max_turns):
            response = client.messages.create(
                model=profile["model"],
                max_tokens=4096,
                system=[{"type": "text", "text": system}],
                messages=messages,
                tools=tools,
            )
            blocks = list(response.content or [])
            content = "".join(
                getattr(block, "text", "") for block in blocks
                if getattr(block, "type", None) == "text"
            ).strip()
            if content:
                text = content
            tool_uses = [b for b in blocks if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                break

            messages.append({
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
                    for b in tool_uses
                ],
            })
            results = []
            for block in tool_uses:
                args = block.input if isinstance(block.input, dict) else {}
                output = tool_registry.execute_tool(block.name, args)
                tool_log.append({"name": block.name, "args": args, "output": output})
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output,
                })
            messages.append({"role": "user", "content": results})
        else:
            logger.warning(f"Native worker hit max_turns={max_turns} with tool calls pending")

        return text, tool_log

    def reset_leader_history(self):
        """Clear leader conversation history between cycles."""
        self._leader_history = []

    @staticmethod
    def _parse_tool_calls(text: str) -> list[dict]:
        """Extract <tool_call>{...}</tool_call> blocks from an LLM response.

        Silently skips blocks whose JSON body is malformed. An empty list
        means the response is a final answer (no tool calls requested).

        Tool-call blocks inside triple-backtick code fences are deliberately
        ignored: LLMs routinely illustrate the protocol inside fenced blocks
        when explaining what they are about to do, and executing those
        illustrations as real side-effectful calls has caused accidental
        writes in practice.
        """
        stripped = _FENCED_BLOCK_RE.sub("", text or "")
        calls: list[dict] = []
        for match in _TOOL_CALL_RE.finditer(stripped):
            body = match.group(1)
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError as exc:
                logger.warning(f"Skipping malformed tool_call block: {exc}")
                continue
            if isinstance(parsed, dict) and parsed.get("name"):
                calls.append(parsed)
            else:
                logger.warning(
                    "Skipping tool_call without a string `name` field: "
                    f"{str(parsed)[:120]}"
                )
        return calls

    @staticmethod
    def _render_tools_section(tool_defs: list[dict]) -> str:
        """Render tool schemas as a plain-text block appended to the system prompt.

        The worker's own prompt already has a short 'Tools Available' list;
        this auto-generated section provides the exact machine-readable
        schemas and protocol instructions so the LLM emits calls in the
        format the dispatcher can parse.
        """
        if not tool_defs:
            return ""

        lines = [
            "## Tool-Use Protocol",
            "",
            "You have NO direct access to the filesystem, shell, or network.",
            "To act on the environment you MUST emit `<tool_call>` blocks and",
            "wait for the framework to return `<tool_result>` blocks in the",
            "next user turn. Example:",
            "",
            "    <tool_call>",
            '    {"name": "read_file", "args": {"path": "config.yaml"}}',
            "    </tool_call>",
            "",
            "You may emit multiple `<tool_call>` blocks in one message; each",
            "will be executed and its result returned. When you are finished,",
            "produce a plain-text message with NO `<tool_call>` blocks — that",
            "is how the framework knows you are done.",
            "",
            "Emit `<tool_call>` blocks at the top level of the message. Do NOT",
            "wrap them in triple-backtick code fences — fenced blocks are",
            "treated as illustration, not as real calls.",
            "",
            "### Available tools",
            "",
        ]
        for tool in tool_defs:
            name = tool.get("name", "<unnamed>")
            desc = tool.get("description", "")
            schema = tool.get("input_schema", {})
            lines.append(f"- `{name}` — {desc}")
            props = schema.get("properties", {}) or {}
            required = set(schema.get("required", []) or [])
            for pname, pspec in props.items():
                ptype = pspec.get("type", "any")
                pdesc = pspec.get("description", "")
                flag = "required" if pname in required else "optional"
                lines.append(f"    - `{pname}` ({ptype}, {flag}): {pdesc}")
        return "\n".join(lines)

    def _call_llm(self, system: str, messages: list, role: str = "default") -> str:
        """Call the LLM bound to `role`. Four providers are supported.

        - "anthropic":  Anthropic-compatible SDK endpoint, per-token API billing
        - "openai":     OpenAI-compatible SDK endpoint, per-token API billing
        - "claude_cli": `claude -p` subprocess, uses Claude Code / Pro / Max subscription
        - "codex_cli":  `codex exec` subprocess, uses ChatGPT Plus / Pro subscription

        CLI providers let you reuse existing subscriptions instead of paying per-token,
        which is much cheaper when running many agents in parallel or doing heavy
        Think/Reflect cycles. Trade-off: no native prompt caching, no native tool-use
        protocol — the LLM is driven purely as a text-in / text-out oracle, and tool
        use is layered on top via the <tool_call> text protocol (see dispatch_worker).

        `role` selects which profile to use, so the leader can run on a frontier
        model while workers run on a cheaper one.
        """
        profile = self._profile_for(role)
        if profile["provider"] == "claude_cli":
            return self._call_claude_cli(system, messages, profile)
        if profile["provider"] == "codex_cli":
            return self._call_codex_cli(system, messages, profile)
        if profile["provider"] == "openai":
            return self._call_openai(system, messages, profile)
        return self._call_anthropic(system, messages, profile)

    def _call_anthropic(self, system: str, messages: list, profile: Optional[dict] = None) -> str:
        """Call an Anthropic-compatible Messages API."""
        profile = profile or self._profile_for("default")
        try:
            import anthropic

            client_kwargs = {}
            if profile["base_url"]:
                client_kwargs["base_url"] = profile["base_url"]
            if profile["api_key"]:
                client_kwargs["api_key"] = profile["api_key"]
            if profile["auth_token"]:
                client_kwargs["auth_token"] = profile["auth_token"]
            client = anthropic.Anthropic(**client_kwargs)

            api_messages = []
            for msg in messages:
                api_messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })

            kwargs = {
                "model": profile["model"],
                "max_tokens": 4096,
                "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                "messages": api_messages,
            }

            response = client.messages.create(**kwargs)
            return response.content[0].text

        except ImportError:
            logger.warning("anthropic package not installed. Trying openai fallback.")
            return self._call_openai(system, messages, profile)

    def _call_openai(self, system: str, messages: list, profile: Optional[dict] = None) -> str:
        """Call an OpenAI-compatible chat completions API."""
        profile = profile or self._profile_for("default")
        if not profile["api_key"]:
            raise RuntimeError(
                f"agent profile '{profile['role']}' 缺少 API key："
                f"请设置环境变量 {profile['api_key_env'] or '(未配置 api_key_env)'}"
            )
        try:
            import openai

            client_kwargs = {"api_key": profile["api_key"]}
            if profile["base_url"]:
                client_kwargs["base_url"] = profile["base_url"]
            client = openai.OpenAI(**client_kwargs)

            # Map model name if it's an Anthropic model name
            model = (
                self.MODEL_MAP.get(profile["model"], profile["model"])
                if profile["provider"] != "openai"
                else profile["model"]
            )

            api_messages = [{"role": "system", "content": system}]
            for msg in messages:
                api_messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })

            response = client.chat.completions.create(
                model=model,
                max_tokens=4096,
                messages=api_messages,
            )

            return response.choices[0].message.content

        except ImportError:
            logger.warning("openai package not installed. Using mock response.")
            return json.dumps({"action": "wait", "reason": "LLM not available"})

    @staticmethod
    def _flatten_for_cli(system: str, messages: list) -> str:
        """Serialize (system + chat history) into a single prompt for CLI subprocess.

        The headless CLI tools (claude -p / codex exec) take one blob of text and
        return the assistant reply. We rebuild the conversation using simple
        section markers rather than a structured role schema — good enough for
        single-turn dispatches, which is how the loop already uses the LLM.
        """
        parts = [f"===== SYSTEM =====\n{system.strip()}\n"]
        for msg in messages:
            role = str(msg.get("role", "user")).upper()
            content = str(msg.get("content", "")).strip()
            parts.append(f"===== {role} =====\n{content}\n")
        parts.append("===== ASSISTANT =====\n")
        return "\n".join(parts)

    def _run_cli(self, argv: list, prompt: str, tool_label: str, install_hint: str,
                 use_stdin: bool = False) -> str:
        """Invoke a headless CLI tool and return its stdout as the assistant reply."""
        import subprocess

        try:
            if use_stdin:
                result = subprocess.run(
                    argv,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
            else:
                result = subprocess.run(
                    argv + [prompt],
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
        except FileNotFoundError:
            logger.warning(
                f"{tool_label} CLI not found on PATH. "
                f"Install: {install_hint}. Falling back to mock response."
            )
            return json.dumps({"action": "wait", "reason": f"{tool_label} CLI missing"})
        except subprocess.TimeoutExpired:
            logger.error(f"{tool_label} CLI timed out after 600s")
            return json.dumps({"action": "wait", "reason": f"{tool_label} CLI timeout"})
        except OSError as e:
            # argv too large (E2BIG) — retry via stdin
            if not use_stdin and getattr(e, "errno", None) == 7:
                logger.info(f"{tool_label} argv exceeded OS limit; retrying via stdin.")
                return self._run_cli(argv, prompt, tool_label, install_hint, use_stdin=True)
            raise

        if result.returncode != 0:
            stderr_tail = (result.stderr or "").strip().splitlines()[-5:]
            logger.error(
                f"{tool_label} CLI exited {result.returncode}. "
                f"Stderr tail: {' | '.join(stderr_tail)}"
            )
            return json.dumps({"action": "wait", "reason": f"{tool_label} CLI error"})

        return (result.stdout or "").strip()

    def _call_claude_cli(self, system: str, messages: list, profile: Optional[dict] = None) -> str:
        """Headless dispatch via the `claude` CLI, billed against a Pro / Max subscription.

        `--tools ""` disables every built-in tool so the CLI degrades to a
        pure text oracle. This is required for our <tool_call> protocol
        to work: the CLI must be unable to act on its own, otherwise it
        will bypass our ToolRegistry (and the loop loses visibility over
        what actually happened, especially for launch_experiment PIDs).

        The prompt is piped via stdin to sidestep argv-size limits on
        large conversation histories.
        """
        prompt = self._flatten_for_cli(system, messages)
        return self._run_cli(
            argv=["claude", "-p", "--output-format", "text", "--tools", ""],
            prompt=prompt,
            tool_label="claude",
            install_hint="npm i -g @anthropic-ai/claude-code && run `claude` once to sign in",
            use_stdin=True,
        )

    def _call_codex_cli(self, system: str, messages: list, profile: Optional[dict] = None) -> str:
        """Headless dispatch via the `codex` CLI, billed against a ChatGPT subscription.

        Unlike `claude -p`, `codex exec` is fully agentic by default — it runs
        its own internal tool-use loop and there is no CLI flag to disable
        the built-in tools. That means the framework's <tool_call> protocol
        is unreliable under this provider: codex will often act on its own
        and return a final summary. Workers that need to launch experiments
        (and recover a PID from the ToolRegistry) should therefore prefer
        claude_cli / anthropic / openai; codex_cli is best kept for the
        leader/think path where we only need free-text output.

        Flags:
          - `-o <tempfile>`       captures only the final assistant message
                                  instead of the full agentic trace,
          - `--skip-git-repo-check` allows codex to run in arbitrary dirs
                                    (the workspace is typically not a repo).
        """
        import subprocess
        import tempfile

        prompt = self._flatten_for_cli(system, messages)

        try:
            with tempfile.NamedTemporaryFile("w+", suffix=".txt", delete=False) as out:
                out_path = out.name
            try:
                result = subprocess.run(
                    [
                        "codex", "exec",
                        "--skip-git-repo-check",
                        "-o", out_path,
                        prompt,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
            except FileNotFoundError:
                logger.warning(
                    "codex CLI not found on PATH. "
                    "Install: brew install codex (or see upstream) then `codex login`. "
                    "Falling back to mock response."
                )
                return json.dumps({"action": "wait", "reason": "codex CLI missing"})
            except subprocess.TimeoutExpired:
                logger.error("codex CLI timed out after 600s")
                return json.dumps({"action": "wait", "reason": "codex CLI timeout"})

            if result.returncode != 0:
                stderr_tail = (result.stderr or "").strip().splitlines()[-5:]
                logger.error(
                    f"codex CLI exited {result.returncode}. "
                    f"Stderr tail: {' | '.join(stderr_tail)}"
                )
                return json.dumps({"action": "wait", "reason": "codex CLI error"})

            try:
                with open(out_path, "r") as f:
                    return f.read().strip()
            except OSError:
                # Fall back to stdout if --output-last-message didn't produce a file.
                return (result.stdout or "").strip()
        finally:
            try:
                Path(out_path).unlink(missing_ok=True)
            except OSError:
                pass

    def _load_prompt(self, filename: str) -> str:
        """Load agent prompt from agents/ directory."""
        prompt_path = AGENTS_DIR / filename
        if prompt_path.exists():
            return prompt_path.read_text()
        logger.warning(f"Prompt file not found: {prompt_path}")
        return f"You are the {filename.replace('.md', '')} agent."

    def _format_leader_input(self, task: str, context: dict) -> str:
        """Format context into a structured input for the Leader."""
        parts = [f"## Task: {task.upper()}\n"]

        if context.get("directive"):
            parts.append(f"## Human Directive (HIGHEST PRIORITY)\n{context['directive']}\n")

        parts.append(f"## Project Brief\n{context.get('brief', 'N/A')}\n")
        parts.append(f"## Memory Log\n{context.get('memory_log', 'N/A')}\n")

        # IDEA 接口注入：总目标 / 硬约束 / 总规划。放在 memory 之后、趋势信号之前，
        # 保证 leader 先看到“不能偏离什么”，再看到“最近发生了什么”。
        for label, key in (
            ("Human Decisions (apply these)", "human_decisions"),
            ("Total Objective (must not drift)", "objective"),
            ("Current Stage", "current_stage"),
            ("Hard Constraints", "constraints"),
            ("Research Plan", "plan"),
            ("IDEA Spec (workspace file)", "idea_spec"),
            ("Route Pivot Guidance", "route_hint"),
            ("Open Questions Awaiting Human", "open_human_questions"),
            ("Training Queue", "training_queue"),
        ):
            if context.get(key):
                parts.append(f"## {label}\n{context[key]}\n")

        if context.get("alignment_feedback"):
            parts.append(
                "## Alignment Rejection (your previous decision drifted)\n"
                f"{context['alignment_feedback']}\n"
            )

        # Optional v2 advisory signals injected by the loop's _enrich_context.
        # Rendered only when present so older call sites are unaffected.
        for label, key in (
            ("Active Violations", "active_violations"),
            ("Phase Gate", "phase_gate"),
            ("Progress Signal", "progress_signal"),
            ("Recent Experiments", "recent_experiments"),
            ("Dead Ends (do NOT retry these)", "dead_ends"),
            ("Durable Insights", "insights"),
        ):
            if context.get(key):
                parts.append(f"## {label}\n{context[key]}\n")

        parts.append(f"## Cycle: {context.get('cycle', 'N/A')}\n")

        if context.get("experiment_result"):
            parts.append(f"## Experiment Result\n{json.dumps(context['experiment_result'], indent=2)}\n")

        return "\n".join(parts)

    def _parse_worker_response(self, response: str, agent_type: str,
                               tool_results: Optional[list] = None) -> dict:
        """Parse worker response into a structured result dict.

        When the worker used the `launch_experiment` tool, the PID and
        log_file come directly from that tool's JSON result — this is
        authoritative. The regex-on-free-text path is retained as a
        fallback for responses that report an experiment launch purely
        in prose (or for older prompts that predate the tool-use loop).
        """
        result = {"agent": agent_type, "response": response}
        if tool_results:
            result["tool_calls"] = len(tool_results)

        if agent_type == "code":
            # Prefer authoritative tool-result data over text parsing.
            launch_result = None
            if tool_results:
                for entry in reversed(tool_results):
                    if entry.get("name") == "launch_experiment":
                        launch_result = entry
                        break
            if launch_result is not None:
                try:
                    payload = json.loads(launch_result.get("output", "{}"))
                except (json.JSONDecodeError, TypeError):
                    payload = {}
                if isinstance(payload, dict) and payload.get("pid") is not None:
                    result["experiment_launched"] = True
                    result["pid"] = int(payload["pid"])
                    if payload.get("log_file"):
                        result["log_file"] = payload["log_file"]

            # Fallback: scrape PID from free-text response.
            if "pid" not in result and ("PID" in response or "launched" in response.lower()):
                result["experiment_launched"] = True
                pid_match = re.search(r"PID[=:\s]+(\d+)", response)
                if pid_match:
                    result["pid"] = int(pid_match.group(1))

        return result
