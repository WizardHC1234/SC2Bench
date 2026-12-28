# ReAct agent

独立的零样本 ReAct 入口，支持 Terran、Protoss、Zerg。参考作者 ALFWorld 的推理、动作、观测循环，使用原生工具调用；不加示例轨迹、独立规划器或反思阶段，不限制分析篇幅，不要求输出阶段标签。

`agent.py` 实现单会话循环，复用 `llm_agent` 的客户端、API 重试和记录。默认 Full Session、不加载策略 Skill，使用平台提供的原生工具。

系统提示词要求模型在每个决策步首次调用工具前简述决策及依据。会话、控制台和日志保留模型实际返回的正文。模型可以直接调用工具。纯文本回复后，平台提示本次没有调用工具，游戏时间和指令保持不变。若连续两轮回复都只重复查询且结果未变，平台提醒模型使用已有结果。模型仍可继续查询、下达指令或自行决定推进游戏。

查询与动作可交错，同一条回复可包含多个查询和动作。模型检查工具反馈并按需修正计划后，单独调用 `advance` 提交。没有新动作时可以直接单独调用 `advance`。如果模型在一组工具调用末尾附带一次 `advance`，前面的调用照常返回结果，已暂存的动作保留，游戏时间不变。模型须重新单独调用 `advance`。若 `advance` 出现在其他调用之前或重复出现，整条回复的工具调用均不执行。每个决策步仍最多允许 24 轮交互。

连续对局的交互历史按原样追加，保留被拦截的 `advance` 及其回执。达到压缩阈值后，早期完整决策步按原有规则进入摘要，最近的决策步保持原样。`session.json` 保存完整记录。

## 完整提示词与方法来源

ReAct 默认关闭 `Strategic guidance`。需要时用 `--strategic-guidance` 同时启用赛前和局内引导。局内引导涵盖发展与作战的权衡、侦察信息的时效和覆盖范围，以及交战与增援判断。三个种族、无 Skill 和有策略的对局共用同一版本。工人、收入、产能与人口之间的关系在 `Game basics` 中说明，关闭引导后仍然保留。批量实验在 `protocol.json` 中分别记录两个阶段的引导摘要值。

模型还会收到当前观测、此前的交互历史和工具反馈。工具定义通过 API 的 tools 字段另行发送，完整会话保存在 `session.json`。

作者 [ALFWorld 代码](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/alfworld.ipynb) 的 `alfworld_run` 保留推理、动作和观测历史，`think:` 步得到 `OK.`，其他动作得到环境结果。此处将文本 `think:` 映射为正文分析，将文本环境动作映射为原生工具调用。工具可以批量发送，时间仅由 SC2 的 `advance` 推进，这两点属于平台接口适配。

原始提示词加入两条 [示例轨迹](https://github.com/ysymyth/ReAct/blob/6bdb3a1fd38b8188fc7ba4102969fe483df8fdc9/prompts/alfworld_3prompts.json)。按本项目的零样本设置，此处不加示例，也不复制作者的换行停止符、100 token 输出上限或 49 步限制。初始任务说明针对 SC2 编写，因此是参考作者机制的零样本适配，不是原始 few-shot 实验复现。

## 运行

从仓库根目录运行：

```powershell
.\venv\Scripts\python.exe -m agents.react_agent --help
.\venv\Scripts\python.exe -m agents.react_agent --model-key deepseek-v4.1-flash --opponent hard --enemy-style rush --dry-run
.\venv\Scripts\python.exe -m agents.react_agent --model-key deepseek-v4.1-flash --opponent hard --enemy-style rush
```

`--model-key` 复用 `agents/config.json` 中的模型配置；不传时使用现有 `llm_agent` 的模型环境变量及默认配置。ReAct 的单局、Suite 和 benchmark 入口默认使用统一温度 `0.0`，不读取模型条目中可能不同的温度；其他温度须通过 `--temperature` 显式指定。`--thinking` / `--no-thinking` 可以覆盖所选配置的 Thinking 设置。

未显式选择模型时，地址、密钥和模型名按 `LLM_*` 环境变量 → 本地 `agents/config.json` 的 `default_model_key` 所选条目 → 公共默认值的顺序解析。该回退不改变温度和 Thinking 的原有规则。本地配置不提交，公开格式参考 `agents/config.example.json`。

记录默认写入 `records/react_agent/` 下每局独立目录，可用 `--record-dir` 更改。平台保存 `session.json` 和 `metrics.json`，正常启动时 `log.txt` 记录模型正文和工具结果；`--quiet` 关闭正文打印。API 单独返回的 reasoning 字段也保存在会话中并打印到日志，供开启 Thinking 时使用。默认游戏上限 30 分钟、500 次环境决策、每次决策最多 24 轮模型回复。不额外设置输出 token 上限。

单局和 Suite 的 `full_session` 模式默认启用 48K（49,152 tokens）历史压缩。用 `--trigger-tokens` 调整阈值，传入 `0` 关闭压缩。单局记录保留完整的 `session.json`，不生成批量调度文件和单独的压缩审计日志。需要统计每次 API 调用和压缩开销时，请使用 benchmark 入口。

## Suite 批量入口

`scripts/run_react_suite.py` 复用现有 Runner 的并发、完成局数和续跑逻辑。默认使用公开的 `benchmarks/react_example.json`：KairosJunctionLE、人族镜像、MediumHard / Macro、1 局、30 分钟游戏时间。

```powershell
# 使用公开配置格式验证默认 Suite，不调用模型或启动游戏
.\venv\Scripts\python.exe scripts/run_react_suite.py --config agents/config.example.json --dry-run

# 本地 agents/config.json 配好后运行；其他评测设置通过 --suite 指定
.\venv\Scripts\python.exe scripts/run_react_suite.py --quiet
```

Suite 入口默认读取配置中的 `default_model_key`；公开示例未设置该字段时使用 `deepseek-v4.1-flash` 条目。默认温度为 `0.0`，可通过 `--temperature` 显式指定。`--max-tool-rounds` 默认 24，实际取值会写入 dry-run 输出和 Agent metadata。默认记录目录为 `records/react_agent/example/`；更换模型或实验配置时使用新的 `--record-dir`。

## 模块职责与可选接口

| 文件 | 职责 |
| --- | --- |
| `agent.py`、`prompts.py` | 默认原生 ReAct 循环及提示词适配 |
| `cli.py`、`__main__.py` | 单局命令行入口 |
| `compacting_agent.py` | 显式接入的会话压缩子类；默认 Agent 不启用 |
| `phased_agent.py` | 显式接入的分阶段子类；同一回复分组查询或动作，查看回执后单独 `advance` |
| `benchmark.py` | 压缩实验的配置、全局并发队列、有效局配额和重试 |
| `benchmark_runtime.py` | 模型接入、跨平台启动锁、每局用量与压缩审计 |
| `token_counting.py` | 用 `tiktoken` 的 `o200k_base` 统一计算上下文长度 |
| `benchmark_report.py` | 离线汇总结果、token、缓存命中与压缩次数 |

`CompactingReActAgent` 保留完整原始会话用于记录，只压缩实际发送给模型的历史。摘要请求沿用本局系统提示词，保留历史工具调用和执行结果，不注册可调用工具。恢复对局时继续使用原有系统提示词和工具。压缩时保留最近四个已完成的决策步和当前观测。摘要按需使用 1000–1400 tokens，信息较少时可以更短。单局的输出上限为 1600 tokens。

跨局的对局、分析和策略更新原型位于 [`agents/evolution_agent`](../evolution_agent/README.md)，文本回放导出位于 `sc2bench_env.recording.text_replay`。它们通过独立入口运行。

## 压缩评测入口与记录布局

`scripts/run_react_benchmark.py` 复用平台的 `run_parallel`，按全局队列补充空闲槽位。中断局按相同配置和种子重试，不计入有效局配额。`report.json` 中的 `failed_attempts_by_end_reason` 单独统计失败和中断原因，便于区分工具轮次耗尽与模型调用失败。

安装 `pip install -e ".[compaction]"`。所有模型统一使用 `tiktoken` 的 `o200k_base` 编码。首次加载时，`tiktoken` 下载并校验词表，默认缓存到 `cache/tiktoken/`，可用 `TIKTOKEN_CACHE_DIR` 指定共享缓存。旧脚本中的 `--tokenizer-dir` 参数仅为兼容保留。

```bash
python scripts/run_react_benchmark.py --model-key deepseek-v4.1-flash \
  --suite benchmarks/react_example.json --record-dir records/my_run \
  --temperature 0.0 --max-parallel 10 --direct-http

python scripts/analyze_react_benchmark.py --record-dir records/my_run
```

默认非 Thinking，压缩阈值 49,152，保留最近 4 个完整决策，摘要上限 1600 token，每个决策最多 200 次模型回复。温度沿用选中模型配置，可显式覆盖。公共 Suite 示例仅一局，实际组数、风格、种子、游戏时限和重复次数由 `--suite` 决定。

使用接受 OpenAI 风格 `reasoning_effort` 的模型时，在私有模型配置中设置
`"reasoning_effort": "medium"`（支持 low、medium、high、xhigh、max）。入口会记录
Thinking 和强度，并使用该参数代替 DeepSeek 的思考开关；普通非 Thinking 配置保持原有请求格式。
此模式的摘要上限通过 `max_completion_tokens` 传递，包含供应商计入输出的思考 token。
每个决策步开始时，将当前 `messages` 和 `tools` 序列化为紧凑 JSON（键排序，保留 Unicode），统一计算参考 token 数。达到阈值且有可压缩的历史时才进行摘要。实验记录包含编码名称、库版本和计数格式。实际用量以 API 返回的 `usage` 为准。

```text
agents/react_agent/                 公共代码
cache/tiktoken/                    共享 o200k_base 词表，不提交 Git
temp/                              SC2 运行临时文件，不提交 Git
records/my_run/
  suite.json                       本次配置快照
  protocol.json                    参数、版本指纹及 参考编码信息，无密钥
  progress.json                    唯一实时进度
  process.json                     本次协调进程信息
  report.json                      唯一默认统计汇总
  audits/<instance>.jsonl           每局 API 用量及压缩事件，合并保存
  matches/batch_*/episodes/*/       对局事实、会话、指标及原生回放
```

每局默认保留可读的 `log.txt`，包含观测、模型返回的文本／思考、工具调用和回执；完整结构化会话保存在 `session.json`。`--debug-logs` 保留为兼容参数，无需显式传入。工人跟踪、完整进程树及每次请求的上下文哈希默认关闭；请求哈希可通过 `--debug-requests` 启用。详细 `analysis.json` 与 CSV 可通过离线分析的 `--debug-report`、`--csv` 按需导出。

### 可选赛前策略生成

启用 `--pregame-strategy` 后，模型在游戏开始前用一个独立会话完成规划和策略编写。模型自行划分发展阶段，按[规划模板](initialization/planning.md) 在 `planning.md` 中列出累计目标和产能可用时间。模型根据相邻两行计算新增任务，核对哪些建造、训练和研究可以同时进行，以及哪项任务决定成军时间，再按[三节策略模板](initialization/policy.md) 编写并提交 `policy.md`。对局会话只接收最终策略。规划、初始化对话和工具回执保存在赛前记录中。

`submit_strategy` 按当前游戏版本逐行核算 `planning.md` 阶段表中的军队人口和总人口，检查各阶段是否超过 200，并核对最后一行与 `policy.md` 中的 `At 200 supply —` 是否列出相同的工人和各兵种数量。该行用逗号分隔数量和兵种，包含支援单位。模型可根据反馈在同一会话修正。资源收支、科技前置和各阶段能否按时完成仍由模型判断。直接加载已有 `--skill` 时不经过赛前提交检查。

对于支持 thinking 开关的服务，可在 `--pregame-strategy` 基础上加 `--pregame-thinking` 单独请求赛前推理。对局和上下文压缩沿用原模型配置。两个阶段共用 `--temperature`。赛前记录中的 `thinking_requested` 表示请求参数，实际推理用量以服务返回的 token 统计为准。

```bash
python scripts/run_react_benchmark.py --model-key deepseek-v4.1-flash \
  --suite benchmarks/react_example.json --record-dir records/pregame_run \
  --temperature 0.0 --max-parallel 10 --direct-http --pregame-strategy
```

初始化开放五个知识工具、`calculate_production`、`read_file`、`write_file`、`edit_file`、`submit_strategy`。每个独立会话最多 200 轮模型回复、200 次工具执行。每次请求的尝试次数由 `--api-attempts` 指定，默认五次。初始化无法执行游戏动作或推进时间。公开开局资产及知识版本取自当前环境，难度、对手风格和实验种子不会进入初始化输入。仅当整个 Suite 使用同一地图时提供该地图名称。

策略文件、完整初始化会话、各次 API 返回、工具回执与用量保存在 `initialization/<instance>/`，与 `audits/<instance>.jsonl` 使用相同标识。API 用量使用单独的 `initialization` 角色，包含重试；提示词和模板哈希写入实验参数。初始化未成功提交时，本次尝试终止，交由现有有效局配额机制重试。默认不加此开关，保持无赛前策略的基线流程。

默认原生单局/Suite 入口的日志行为保持兼容；`Environment` 和 `BenchmarkRunner` 也可显式设置 `record_console=False`，关闭 `log.txt` 而保留结构化记录。新入口没有修改游戏观测、原生 ReAct 循环或模型决策提示词，沿用已有评测运行时的清图工具说明补充。

## 接入评测

```python
from agents.react_agent import create_agent

# 每局调用一次工厂，创建独立会话。
agent = create_agent(call_llm=your_model_callback, verbose=True)
```

`BenchmarkRunner` 可直接使用工厂。将 agent metadata 的 `name` 设为 `react_agent`，`implementation` 设为 `agents.react_agent.ReActAgent`，并记录模型、temperature、thinking、conversation_mode、max_tool_rounds，便于与原始 agent 区分。

方法依据：[ReAct 作者说明与代码入口](https://react-lm.github.io/)。本实现使用原生工具调用，无固定示例轨迹和跨局经验。

可选 `--skill terran/two-base-tanks`、`--skill protoss/macro-stalkers` 等已有种族策略，种族必须与 `--race` 一致。默认 `--skill none`；选中的文档加入本局系统消息，ReAct 工具循环保持相同。
