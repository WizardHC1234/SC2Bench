# llm_agent

仓库附带的 LLM Agent。它实现 `AgentInput → AgentTurn`，调用 OpenAI 兼容 Chat Completions。默认的 `full_session` 模式在一个实例内保留整局消息历史；`per_decision` 模式只保留当前决策中的查询、动作与工具结果，下一次决策从当前 Observation 和 Feedback 重新开始。它只转换这一轮 `request.tool_specs`，不按种族重新取全量工具。查询、动作和 `advance` 走同一个工具接口；这个示例 Agent 先进行零次或多次查询，再提交本轮 Action，最后单独调用 `advance`。该顺序是示例 Agent 自己的流程，不是平台合同。模型正文不会被解析成动作，合法工具调用也不要求同时输出正文。

## 目录结构

```text
agents/llm_agent/
├── agent.py       # Agent 会话、消息历史和工具调用循环
├── client.py      # OpenAI 兼容 Chat Completions 客户端
├── config.py      # 模型默认配置和环境变量读取
├── prompts.py     # Agent 自己的查询/动作回复约束
├── cli.py         # 单局命令行入口
├── skills/
│   ├── __init__.py  # Skill 发现与加载
│   ├── terran/      # 12 个人族策略与运营建议
│   ├── protoss/     # 11 个神族策略
│   └── zerg/        # 11 个虫族策略
├── __init__.py    # 稳定的公开导入入口
└── __main__.py    # `python -m agents.llm_agent`
```

平台负责提供 Observation、Feedback 和工具；Agent 负责保存单局消息历史、按需查询、调用模型并提交动作。模型接口、命令行启动和可选 Skill 与决策循环分开，便于替换模型或编写新的 Agent，而不需要修改平台代码。

其中 32 个 Skill 来自 [Sharpy `develop` 分支的 `dummies`](https://github.com/DrInfy/sharpy-sc2/tree/develop/dummies) 策略脚本，并固定记录了所检查的源提交 `d9577a00ee47634b56ff7ee0740c6ed3043659a2`。文件中的经济、科技、生产、出兵阈值和条件按源代码整理。随机选择器和调试脚本没有转换成策略；代理建筑位置、工人进攻和单位级技能若不能由当前高层动作直接表达，会在对应 Skill 中明确标出，不另行编造替代策略。

另有 `terran/tvt-tank-timing`：当前候选聚焦10分钟前形成30个Marine、额外4个Marauder、6个Tank、3个Medivac并完成步兵一攻；保留30个Marine预算，Marauder单独追加预算及兵营科技实验室。强调明确产线、SCV目标、持续补单及增援。参考本平台胜局与 [Pfoe的TvT运营构筑](https://lotv.spawningtool.com/build/135193/)、[TerranCraft的持续生产说明](https://terrancraft.com/2021/05/17/tvt-all-rounder-ladder-build/)，按平台能力简化。正文保留旧版五节结构。旧时间表版本20局为10胜10负，后续24/4集结版本为6胜13负1平；各实验保留冻结原文与哈希，当前十分钟候选尚未实战验证。加载方式为 `--skill terran/tvt-tank-timing`；默认仍为 `none`，无需启用预生成策略。

`terran/production-efficiency` 当前为三基地持续推进方案，采用 [三节策略模板](../react_agent/initialization/policy.md)，将建造顺序和生产优先级放在运营管理中，将侦察、首攻和增援放在军事战略中。生产目标为66 SCV＋60 Marine＋10 Marauder＋14 Tank＋6 Medivac，配套5兵营（3反应堆、2科技实验室）、3科技重工、1反应堆星港、6气矿和20补给站，一攻、兴奋剂及战斗盾牌尽早研究。Skill 中将首攻设为最高优先级：满编造齐即攻，最迟游戏11:30用现有主力发动进攻，必须早于12:00；10:30后到首攻前每次最多推进15秒。截止时不等工人、精确配比、升级、归队或更多侦察。临时防守后回收，首攻后新兵持续增援同一队；使用固定敌方基地目标，禁用 clear 分队搜索。加载方式为 `--skill terran/production-efficiency`。上述都是提示词规则，未增加程序控制；每局保留冻结快照，是否达成首攻时限须查实际工具和执行记录。该版本同时改变构筑、兵力规模和进攻规则，不能将结果单独归因于生产效率。

Agent 默认不加载 Skill。选择 Skill 时使用 `race/strategy` 名称，`--help` 会列出当前全部名称。

## 运行

从仓库根目录：

```bash
python -m agents.llm_agent --help
python -m agents.llm_agent --dry-run --opponent mediumhard
python -m agents.llm_agent --opponent mediumhard
python -m agents.llm_agent --max-tool-rounds 24 --opponent mediumhard
python -m agents.llm_agent --conversation-mode per_decision --opponent mediumhard
python -m agents.llm_agent --skill terran/two-base-tanks --opponent mediumhard
python -m agents.llm_agent --race protoss --skill protoss/macro-stalkers --opponent mediumhard
python -m agents.llm_agent --race zerg --skill zerg/roach-hydra --opponent mediumhard
```

`--race` 选择己方种族，对手仍是内置电脑；`--enemy-race` 只改电脑种族。Skill 的目录前缀必须与己方种族相同。省略 `--skill` 或使用 `--skill none` 都运行无 Skill 基线。
该命令直接运行一局 `Environment`，记录文件夹直接写入 `records/`，不会创建 `batch_*`、`episodes/` 或 `batch.json`。批量评测才使用 `BenchmarkRunner` 的批次目录。

客户端会对工具参数做有界的 JSON 编码修复：完整 JSON 外围的代码围栏、双重编码、字符串化的数组/对象，以及字符串外的尾逗号。数组和对象的修复必须符合工具 Schema 声明的容器类型；不会从普通正文提取动作，也不会推断目标名称、修改数量、补齐截断参数或重发执行结果未知的动作。无法确定的内容仍交给平台校验，并由现有工具回合处理拒绝反馈。

发生修复时，`metrics.json` 的对应 `model_calls[].tool_argument_repairs` 保存原始参数、修复结果和变更字段路径；会话中的工具调用保存实际提交的参数。正式评测应区分使用此修复版本与旧客户端的运行。ReAct Agent 还会在同一决策内重复读取同一查询时提示状态仍冻结；提示不自动调用 `advance` 或派兵。


用 BenchmarkRunner 加载工厂：

```python
from sc2bench_env import EpisodeConfig
from sc2bench_env.benchmark import BenchmarkRunner
from agents.llm_agent import create_agent

BenchmarkRunner().run(
    [EpisodeConfig(opponent="mediumhard")],
    create_agent,
)
```

`create_agent()` 默认运行无 Skill 基线。加载策略时传入完整名称，例如 `create_agent(skill_name="terran/two-base-tanks")`。

每调用一次 `create_agent()` 得到一个新实例；一局不要复用上一局的实例。
`max_tool_rounds` 是单次决策内允许的最大模型工具轮数，默认 24；它只用于终止失控的工具循环，不改变正常的查询、动作和 `advance` 流程。正式评测应把该值写入 `agent_metadata.settings`。
批量评测时应把 `conversation_mode` 写进 `agent_metadata.settings`，以便区分整局多轮上下文和逐决策上下文的结果。Agent 同时会把实际会话范围写入记录：`full_session` 的完整历史保存在 `session.json`，`per_decision` 的每次独立决策保存在 `decision_sessions.jsonl`，`session.json` 保留最近一次决策。Evaluator 不把两种会话范围合并成一个胜率。
