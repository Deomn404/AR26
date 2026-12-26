# Auto Deep Researcher（IDEA → 全自动实验）

给一份 **IDEA 文档**，系统自己解析目标与指标、制定计划、写代码、跑实验、判定结果，
并在真正需要人拍板时把问题留给你。长期运行，不偏离总目标。

本项目基于 [Xiangyue-Zhang/auto-deep-researcher-24x7](https://github.com/Xiangyue-Zhang/auto-deep-researcher-24x7)
修改而来，沿用其 Apache-2.0 许可证；相对上游的主要改动见下方
[与上游的差异](#与上游的差异)。

## 核心能力

| 能力 | 说明 |
|---|---|
| IDEA 接口 | 直接把自然语言 IDEA 丢进项目目录（`PROJECT_BRIEF.md` 或 `idea.source_file`），启动时调用你配置的 API 自动解析出 objective、指标列表与方向、验收闸门、当前阶段、硬约束 |
| 计划生成 | `import_plan` 从文档已有阶段结构机械导入 `PLAN.md`（不花 LLM）；`explore` 由 leader 生成一次计划；每轮只注入当前阶段 + 其余阶段目录 |
| 多模型分工 | `leader / code / writing / idea` 可各自指定模型；未配置的角色自动回落到默认模型 |
| 裁决层 | 机械层只判硬事实（缺少 `result.json`、状态非 ok 等），赢/输/噪声/闸门由 LLM 综合多个指标判定 |
| 对齐门 | 每轮实验决策前判定“是否仍服务总目标、是否违反硬约束”，偏离则打回重想，两次偏离则本轮不跑实验 |
| 路线切换 | 停滞或 dead end 累积时，leader 必须换路线（机制/表征/训练信号），但目标、指标与闸门锁死 |
| 人类决策队列 | 高置信度需要人拍板的问题写入 `workspace/HUMAN_QUESTIONS.md`；你填好答案重启后，回答作为最高优先级依据注入 leader |
| 零成本盯训练 | 训练由本地进程执行，监控只轮询进程与日志，不消耗 LLM |
| 训练队列 | leader 可一次把互不依赖的实验全部挂进 `queue.json`，按 `max_parallel` 排队执行；每项独立结果契约、超时强杀、日志停滞判定、重启续跑 |

## 快速开始

```bash
git clone <your-repo-url> auto-deep-researcher
cd auto-deep-researcher

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 新建一个研究项目：IDEA 文档 + config + 空 workspace
mkdir -p my-project/workspace
cp config.yaml my-project/config.yaml
cp .env.example my-project/.env        # 填入你自己的 API key
cat > my-project/PROJECT_BRIEF.md <<'EOF'
# Goal
把你的 IDEA 写在这里：想解决什么问题、用什么数据、衡量什么指标（越高/越低越好）、
以及绝对不能违反的约束。系统启动时会自动解析出目标、指标方向与验收闸门。
EOF

python -m core.loop --project my-project --config config.yaml
```

`python -m core.loop --project my-project --check` 可先做一次安装自检。

所有配置都在**项目目录**里，`--project` 指向项目根：
该目录下需要有 IDEA 文档、`config.yaml` 和 `workspace/`（可为空，由模型自己写）。

## 一个项目长什么样

```
my-project/
├── PROJECT_BRIEF.md          # IDEA 文档（也可用 idea.source_file 指向别处）
├── config.yaml               # 模型 / 指标 / 闸门 / 开关
└── workspace/                # 模型的工作区（初始可为空）
    ├── PLAN.md               # 总规划（导入或生成）
    ├── IDEA_SPEC.md          # 归一化后的目标/指标/方向/闸门/约束（Astra 与 coder 共读）
    ├── HUMAN_QUESTIONS.md    # 需要人类决定的问题 + 你的回答
    ├── MEMORY_LOG.md         # 决策与里程碑
    ├── INSIGHTS.md           # 沉淀结论
    ├── DEAD_ENDS.md          # 已失败方向（禁止重试）
    ├── experiments.jsonl     # 实验台账
    ├── queue.json            # 训练队列（pending / running / terminal）
    ├── state.json            # 当前状态 / 最近裁决
    ├── result.json           # 单轮实验契约（跑完才写）
    ├── results/cycle_N.json  # 裁决后归档
    └── FINAL_REPORT.md       # report 阶段的总结
```

### 单轮实验契约

训练脚本跑完后在工作区根写：

```json
{"status": "ok", "metrics": {"MAE@50": 0.1612, "MAE@20": 0.1203}}
```

指标名必须与 IDEA 解析结果一致；没有这个文件或 `status` 不是 `ok` 会被判为无效轮次，
连续无效达到上限会自动停机并写入人类待决问题。

## 配置要点

```yaml
agent:
  provider: "anthropic"              # anthropic / openai / claude_cli / codex_cli
  model: "claude-sonnet-4-6"
  base_url: ""                       # 用中转网关时填 OpenAI 兼容端点
  api_key_env: "ANTHROPIC_API_KEY"   # 也可用 OPENAI_API_KEY / 自定义网关的 key 变量
  profiles:
    leader: { provider: "anthropic", model: "claude-opus-4-6" }
    code:   { provider: "anthropic", model: "claude-sonnet-4-6" }
    # writing / idea 不写则回落到 model
    # 某个角色也可以走 Claude Code 命令行并接第三方模型（如 deepseek）。
    # base_url 填 Anthropic 格式端点的根地址（不含 /v1），需先 npm i -g @anthropic-ai/claude-code
    # code:
    #   provider: "claude_cli"
    #   model: "deepseek-v4.1-flash"
    #   base_url: "https://your-gateway"
    #   api_key_env: "YOUR_GATEWAY_API_KEY"
  # claude_code_native_tools: true  # code 走 claude_cli 时，开放 Claude Code 自带的
  #                                # 读写文件和命令行工具。训练仍须经队列启动
  #                                # （coder_helper/launch.py），命令行工具带危险命令拦截
  # claude_code_limits: { idle_tool_calls: 40, first_artifact_minutes: 8, max_session_minutes: 30 }
  #                                # 单会话强制停止条件，见下文「三层分工」

planner:                  # code 任务先拆成几步再执行
  enabled: true
  max_steps: 5            # 每步一个主文件 + 一条验收命令；拆不好则降级为单步
  max_files_per_step: 2   # 每步最多声明几个文件；碰同一个文件的两步强制串行
  max_parallel: 4         # 一批内最多同时跑几个执行会话
  role: "planner"         # 用 agent.profiles.planner 指定便宜模型；不配则用全局模型

structure_doc:            # 改了代码就要求留下结构文档（缺失只告警，不阻断）
  enabled: true
  pattern: "docs/structure/{module}.md"

gpu:
  auto_detect: true
  available: null         # null = 自动探测；false = 无 GPU 环境，GPU 步骤永不推迟

idea:
  source_file: ""          # IDEA 文档路径（相对项目）；空 = PROJECT_BRIEF.md
  auto_extract: true       # 启动时用 API 解析 IDEA（按内容哈希缓存）
  auto_plan: true          # explore 模式且无 PLAN.md 时生成一次
  plan_file_max_chars: 12000
  plan_max_chars: 6000     # 每轮注入 leader 的计划量
  alignment: true          # 每轮实验决策的对齐判定
  alignment_role: "guard"  # 判定用哪个 profile

verdict:
  llm_judge: true          # 由 LLM 综合多指标裁决
  judge_role: "leader"
  max_consecutive_invalid: 3

human:
  enabled: true            # 人类待决问题队列

experiment:
  max_parallel: 1          # 队列并发上限，超出留在 pending
  max_runtime_hours: 0     # 单项训练超时（0 = 不限）
  log_stale_minutes: 0     # 日志停更判定挂死（0 = 不检测）

safety:
  stale_state_hours: 48    # state 长时间停在 running 只告警，不终止训练

queue:
  max_items: 20            # pending 上限
```

IDEA 文档可选写 front-matter（`objective / metrics / direction / gate / current_stage /
constraints / mode`），手写字段永远优先于自动解析：

```markdown
---
mode: guided
objective: "把 MAE@50 相对基线降低 10%"
metrics: [MAE@50, MAE@20]
direction: lower_better
gate: {relative_to: baseline, improvement: 10%, metric: MAE@50}
constraints:
  - "不允许使用未来真值作为输入"
---
```

## 三层分工：leader 定方向，planner 拆步骤，执行者逐步交付

把 `agent.profiles.code` 配成 `claude_cli` 并打开 `agent.claude_code_native_tools` 后，
code 任务不再交给执行者一口气做完，而是：

| 层 | 用谁 | 做什么 |
|---|---|---|
| 方向 | leader | 给出 `analysis`（带指标名 + 数值 + Δ）、`roadmap`（标出【本轮】）和一个带验收四要素的任务 |
| 拆分 | planner（便宜模型） | 把任务拆成不超过 `planner.max_steps` 步，每步最多两个文件、一条验收命令，标注依赖、产物和是否需要 GPU |
| 执行 | Claude Code | 每步一个会话，做完立刻停；互不冲突的步并发 |

拆分结果由代码校验，不依赖模型自觉：步数上限、每步文件数上限、路径禁止绝对路径和
`..`、每步必须有验收命令；不合格时重新拆分一次，仍不合格降级为单步执行。喂给
planner 的仓库视图是 `REPO_MAP.md` 加顶层目录（`planner.repo_view_budget` 字符预算，
内容不变时复用缓存）。leader 直接提交的批量实验（`experiments`）不拆分。

排期与并发（`core/loop.py`）：

- 先按 `depends_on` 分层，层内再按「声明文件 + 产物」切批：两步碰同一个文件就串行，
  依赖成环时退化为顺序执行；
- 每批用线程池并发，上限 `planner.max_parallel`，日志会打印
  `planner 排期：第1批[1,2] | 第2批[3]，并发上限 4`；
- 某步没有产生本步声明的文件改动时自动重试一次，重试提示「先写骨架」；
- 依赖的步骤失败则跳过；整轮写入 `workspace/runs/_harness/<时间戳>_plan.json`，
  记录每批排期、每步状态、耗时、日志、产物、验收输出和自证告警；
- 不起训练的轮次也会读各步产出的结果契约，把数值指标写进台账。

**GPU 步骤的三种状态**（跑 / 等 / 推迟）。某步启动训练时，planner 会标记它需要 GPU：

- GPU 忙（队列有训练在跑，或本轮已拉起过训练）时，同批内的非 GPU 步骤先跑，GPU 步骤
  各自单独成批，绝不同批混跑；
- 起不来的 GPU 步骤记为 `deferred_gpu_busy`，不算失败；依赖它的步骤一起推迟；
- 本轮若 GPU 空出，按原序补跑一次；仍未跑的在 `deferred_steps` 里交还 leader。

**无 GPU 的机器不需要改配置**：框架探测不到 GPU 时（或显式设置 `gpu.available: false`），
GPU 步骤按普通步骤执行，永不推迟，也不会因为等不到 GPU 而空转。有 GPU 的机器沿用上面
的三态逻辑，二者共用同一份代码。

**同一轮多个训练**：`merged["experiments"]` 累积本轮拉起的每个
`{pid, log_file, result_file}`，主循环逐个监控、逐个裁决，结果契约归档为
`results/cycle_<n>_<pid>.json`，指标合并进 `final_metrics` 再进台账。

**结构文档**：某步改了代码文件却没有同时留下 `docs/structure/<模块>.md`，框架会在执行
记录里标记并写进 state，下一轮以「Structure Docs Pending」注入 leader 上下文要求先补。
命中不阻断该步，只影响交付质量评价。模板在 `structure_doc.pattern` 配置。

Claude Code 会话（`core/agents.py`）以事件流读取，框架按**工作区真实文件变化**判断
交付，不看模型自述，并强制停止三种空转：

| 条件 | 默认值 | 配置项 |
|---|---|---|
| 连续多次工具调用零改动 | 40 次 | `agent.claude_code_limits.idle_tool_calls` |
| 开始后一直没有首个产物 | 8 分钟 | `agent.claude_code_limits.first_artifact_minutes` |
| 单个会话时长上限 | 30 分钟 | `agent.claude_code_limits.max_session_minutes` |

会话日志在锁内用 `touch(exist_ok=False)` 原子占位，同名时自动加序号，并发会话不会
共用同一个日志文件。

工具纪律写进了会话规则，并由 Bash 前置钩子在代码层拦截：禁止从根目录做全仓递归搜索
（`grep -rn .`），禁止用 `cat` 整份读取长文件（超过 300 行须改用 Read 带行数范围）。
验收命令只读取本步产物记为 `info`；只检查本步新建的文件是否存在属于自证，记为
`warning` 并写入执行记录。

**长训练**：`experiment.max_runtime_hours` 与 `log_stale_minutes` 默认都是 0（不限），
`safety.stale_state_hours` 默认 48 小时且只告警。训练跑数小时属正常，只有「进程退出」
或「写出结果契约」才算结束；想恢复超时强杀时再自行调小。

**限流**：设置了 `agent.max_cycles_per_hour` 时，启动日志会明确写出还要等多久；这段
等待是节流，不是进程卡死。

说明：分步执行靠本地工作区快照判断交付，目前只在 `execution.mode: local` 下启用。
Claude Code 事件流的字段以本仓库测试里的样例为准，接入真实 CLI 前请先用一个小任务
试跑一次。

## 人类如何介入

- **需要拍板时**：`workspace/HUMAN_QUESTIONS.md` 会追加问题（原因、2–4 个选项）。
  你只需把 `**Answer:** _（待填写）_` 改成决定，重启进程即可；回答会以
  `Human Decisions` 注入 leader 上下文，并持续生效。
- **临时改方向**：在项目目录写 `HUMAN_DIRECTIVE.md`，优先级最高，且跳过对齐判定。
- 启动日志会醒目提示还有多少问题未回答。

## 与上游的差异

- 新增 IDEA 接口：自然语言解析、`guided / explore / import_plan` 三种模式、长文档压缩注入；
- 新增 `IDEA_SPEC.md`、`PLAN.md` 作为 leader 与 coder 的共同依据；
- 新增对齐门与路线切换机制，防止长跑偏离总目标；
- 新增 LLM 裁决层与 `result.json` 契约、连续无效硬停；
- 新增人类决策队列；
- Agent 工具调用改为 SDK 原生 function calling（CLI provider 保留文本协议）；
- 新增三层分工（leader / planner / Claude Code 逐步执行）：按依赖与文件占用排期、
  批内并发、GPU 步骤「跑 / 等 / 推迟」三态、无 GPU 机器自动降级；
- 同一轮多个训练逐个监控、逐个裁决，结果契约按 pid 归档；
- 工作区快照交付判定、会话强制停止、结构文档缺失回写 leader。

## 测试

```bash
.venv/bin/python -m pytest tests -q
```

## License

Apache License 2.0，见 [LICENSE](LICENSE)。

上游项目：[Xiangyue-Zhang/auto-deep-researcher-24x7](https://github.com/Xiangyue-Zhang/auto-deep-researcher-24x7)（Apache-2.0）。
本仓库对其进行了修改，原始 README 保留在 [docs/README.upstream.md](docs/README.upstream.md)。
