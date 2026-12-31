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

默认非 Thinking，压缩阈值 49,152，保留最近 4 个完整决策，摘要上限 1600 token，每个决策最多 200 次模型回复。温度默认 0.0，可用 `--temperature` 覆盖。公共 Suite 示例仅一局，实际组数、风格、种子、游戏时限和重复次数由 `--suite` 决定。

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

启用 `--pregame-strategy` 后，主进程在并发对局开始前完成一次赛前规划。首次成功提交的 `initialization/policy.md` 用于本实验目录下的全部对局，包括补打和续跑。各局独立开始，不共享对话、战果或复盘。赛前模型默认使用 `deepseek-v4.1-flash`，可用 `--pregame-model-key` 单独指定。`--model-key` 选择对局和上下文压缩使用的模型。

模型在同一个赛前会话中先按[规划模板](initialization/planning.md) 列出阶段、预计时间、经济规模、生产与科技、分兵种数量，再按[策略模板](initialization/policy.md) 编写并提交 `policy.md`。模型自行决定阶段数量、打法与攻防时机。200 人口是满编目标，出击条件单独制定。核算所需的查询和计算工具可按需调用，规划表无需另附逐阶段的计算说明。对局会话只接收最终策略。规划表、赛前对话和工具回执保存在赛前记录中。

写入或编辑草稿时，工具按版本数据计算工人和军队的总人口。规划表的经济栏以工人总数开头，兵种栏用逗号分隔各兵种及其数量，包括支援单位。通过人口校验后，回执列出各行人口和最终部队的直接生产成本，后者不含工人、建筑、科技和变形所需的原有单位。模型可在同一会话里修正草稿。`submit_strategy` 检查各阶段是否超过 200，并核对最后一行与 `policy.md` 的 `At 200 supply —` 行是否为相同的满编阵容。它允许工人减少并提示变化。已有 `--skill` 不经过赛前提交检查。

人族使用[人族规划表](initialization/terran_planning.md)。每行记录该时点已经完成的总量。基地总数包括轨道指挥中心和行星要塞，升级后的形态另列在生产与科技栏。回执分别核对阵容占用和可用人口上限，还会检查科技前置、挂件占用、已完成研究和生产队列的时间下界。估算允许并行建造，假定资源充足，并考虑上一阶段可能已经开工的任务。通过检查仍需在实战中验证收入、建造顺序和战损的影响。

人族规划只列模型选定的关键节点。规划回执中的 `interval_costs` 按相邻两行新增的完工项目计算直接成本，扣除已知开局资产。任务可能提前付款，因此记账时点与实际扣款时点可能不同。瓦斯估算仅供复核。工人训练、军队生产和研究均跨阶段核算，同一条产线在一个时段内只抵扣一次已开工的进度。

按[人族策略模板](initialization/terran_policy.md)，模型为规划表中每个非零时点写一条建造顺序，说明先后关系和并行安排。提交时按时间逐行核对，将 `opening_targets` 中的经济规模、新增或变化的设施目标、已完成的升级和各兵种数量填入对应步骤。时间遗漏、顺序不符或明确的累计数量冲突会阻止提交。只有提交成功才改写草稿，原始回复保留在会话里。

两份人族草稿首次通过基础检查时，写入回执的 `review` 会同时给出规划表和补齐阶段数量后的完整策略预览。模型在下一次回复中决定修改或提交。后续修改只返回检查结果。程序核对可计算的约束，作战时机和策略中的条件由模型自行审阅。

人口不符时模型仍可查询、重写或局部修改。连续换算同一批任务且估算结果重复时，计算工具暂停一轮。两版错误草稿反复交替时，最近使用的写入工具暂停一轮。回执和交互历史均保留。提交后保留两份文件的摘要值，续跑会核对已提交的策略和对应规划表。

`calculate_production` 返回本批任务的直接成本、人口需求、新增人口容量、前置条件与队列工时。只给出 `window_seconds` 时可估算所需并行槽位的下限。给出 `ready_slots` 后，按该时段全程可用的槽位计算最低耗时。两者一起提供时，还会标出确定的时间缺口。普通生产槽位计入附带科技实验室的训练槽位，研究队列独立计算。估算使用基础速度，假设资源和前置条件已满足。模型仍需自行安排收入、建造顺序和产能启用时间。

对于支持 thinking 开关的服务，可在 `--pregame-strategy` 基础上加 `--pregame-thinking` 单独请求赛前推理。对局和上下文压缩沿用原模型配置。两个阶段共用 `--temperature`。赛前记录中的 `thinking_requested` 表示请求参数，实际推理用量以服务返回的 token 统计为准。

```bash
python scripts/run_react_benchmark.py --model-key deepseek-v4.1-flash \
  --suite benchmarks/react_example.json --record-dir records/pregame_run \
  --temperature 0.0 --max-parallel 10 --direct-http --pregame-strategy \
  --pregame-model-key deepseek-v4.1-flash
```

同一策略对应相同的双方种族和单局时限。主进程逐张地图读取公开开局状态后关闭环境，不推进游戏时间，不计入评测局数。模型可见地图名称、双方种族、时限、开局资产、游戏版本、采集估算、平台执行规则及局内工具说明。观测字段和局内交互流程可查阅 `reference/platform.md`，局内工具完整参数可查阅 `reference/gameplay_tools.json`。难度、对手风格、种子及历史记录不进入赛前会话。知识查询、`calculate_production`、文件读写与提交工具可在赛前调用。预算为 200 轮模型回复和 200 次工具执行。每次请求最多尝试 `--api-attempts` 次，默认五次。

赛前会话、规划表、各次 API 返回、工具回执和提交信息保存在 `initialization/`。策略哈希写入 `protocol.json` 和各局审计记录。生成未完成或已提交的策略发生变化时停止实验，不自动重新生成。`report.json` 在 `shared_initialization` 中单列一次生成开销，并将其计入实验总量。人工与模型策略使用相同的局内引导和中性标题，不向对局模型标注作者。

不传 `--pregame-strategy` 或 `--skill` 时运行无策略基线。若需跨实验目录复用同一份策略，可将冻结的 `policy.md` 原样保存至相应种族的 Skill 目录，再用 `--skill` 加载。比较策略来源时应统一对局模型、地图、对手配置和种子，提前固定策略，在未用于调试的对局上评估。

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
