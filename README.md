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
  max_runtime_hours: 6     # 单项超时强杀（0 = 不限）
  log_stale_minutes: 30    # 日志停更判定挂死（0 = 不检测）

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
- Agent 工具调用改为 SDK 原生 function calling（CLI provider 保留文本协议）。

## 测试

```bash
.venv/bin/python -m pytest tests -q
```

## License

Apache License 2.0，见 [LICENSE](LICENSE)。

上游项目：[Xiangyue-Zhang/auto-deep-researcher-24x7](https://github.com/Xiangyue-Zhang/auto-deep-researcher-24x7)（Apache-2.0）。
本仓库对其进行了修改，原始 README 保留在 [docs/README.upstream.md](docs/README.upstream.md)。
