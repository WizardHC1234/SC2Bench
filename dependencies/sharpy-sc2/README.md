# Sharpy 维护副本

SC2Bench 内部独立维护的 Sharpy 库，负责底层控制，不依赖 Commander 或相邻目录。原 MIT 许可证保留在 LICENSE。

从 SC2Bench 根目录安装：

```bash
python -m pip install -e dependencies/sc2-pathlib -e dependencies/sharpy-sc2 -e '.[sharpy]'
```

平台通过 `sharpy.runtime_config.configure(config_provider, version_provider)` 提供配置，不查找顶层 config.py。库自身也有包内默认配置。

任务、观测和指令适配在 `sc2bench_env.backends.sharpy` 中维护；记录由平台统一负责，默认关闭额外数据写入。完整安装见 [安装文档](../../docs/installation.md)。

## 微操维护边界

单位微操和寻路执行模型给出的编队命令；战略进攻、增援和撤退仍由模型决定。上游对照参考为 [DrInfy/sharpy-sc2 的 d9577a0](https://github.com/DrInfy/sharpy-sc2/tree/d9577a00ee47634b56ff7ee0740c6ed3043659a2)，当前维护副本及平台处理器包含额外修改，并非未经修改的上游版本。

明确的执行修复与队形、集结、架收等行为调整应分别审查。固定实验开始后保留同一套控制器和补丁，不根据中途胜率更改微操。

目前的回归检查包括：长射程敌军接触后释放行军约束、驻守不覆盖受火时的走位、通用风筝的冷却分支、攻城兵力累加，以及分散小组全部收到撤退命令。对应测试为 `tests/unit/test_combat_execution.py`、`tests/unit/test_station_combat_priority.py`、`tests/unit/test_generic_micro_kiting.py`、`tests/unit/test_extended_power_aggregation.py` 和 `tests/unit/test_group_retreat_dispatch.py`。这些检查验证执行约定，不代表已经证明微操强度或胜率。

原生场景诊断应固定初始阵容、血量、升级、视野和敌方脚本，并分别检查静态接敌、移动目标、坡道视野以及改令撤退。记录引擎实际派发的命令，区别于提交到客户端队列的命令。冷却值在变形时可能恢复，不能把每次冷却上升直接当作新射击；采样未看到冷却变化也不等于没有开火。

坦克的局部目标直接围绕本单位查询，避免单位类型小组中心的查询范围漏掉前沿坦克附近的可见敌人。目标可见性、15 格局部范围、架收阈值、错峰延迟与变形锁保持原有规则；回归测试见 `tests/unit/test_tank_per_unit_local_query.py`。这一查询修复不代表已消除上坡进攻的视野、地形或预先架设火力劣势。

集火选择优先考虑当前武器射程内的合法目标，再按原有优先级评分；没有可射目标时仍可追击。反攻城模型不会让已准备开火的短射程单位绕过这一选择、直接追射程外的坦克。坦克新架设还会检查近身移动火力接触，避免在双方都已能开火时优先变形；已架设、收架和进行中的变形保留原控制。

重组行军的后方目标也按包含单位体积的有效射程检查，避免漏掉射程边缘的现成攻击。额外队形路点须通过当前动态地面图的小窗口路径检查；路径为空、端点被自动偏移或查询不可用时保留原寻路动作。对应回归为 `test_push_ready_shot_radius.py` 和 `test_tank_role_pathing.py`，不改变撤退命令、射击优先级或单位碰撞尺寸。

医疗运输机的跟随对象由平台提供的当前任务成员限定。自动防御与家中作战也传入本次参与者；即使空军被 Sharpy 分成独立小组，也应跟随相应地面部队。普通作战任务的地面部队消失后，孤立医疗机不继续独自前进；新命令会重置此状态，运输任务保留原有处理。清图的独立空中搜索小组按自身成员判断是否需要跟随地面部队，调用后恢复父任务状态，避免地面小组的保护状态误拦搜索。对应回归包括 `test_clear_support_scope.py` 和 `test_clear_medivac_scope_e2e.py`。

战巡的等修检查使用实际指向本机的修理订单和血量进展，不再仅因附近有 SCV 而停留。平台沿用原有低血量阈值，在跃迁不可用且无有效修理时沿空中影响路径返航；跃迁、技能蓄力和显式撤退的优先级保留。维京起落使用同一套具体空中目标判断，避免地面维京的战略战力分类引发反复变形。相关测试见 `test_battlecruiser_repair_wait.py`、`test_battlecruiser_critical_fallback.py` 和 `test_viking_form_targets.py`。

低血量避险移动和已观察到的跃迁、大和炮、幽灵狙击、飓风锁定引导使用专用动作类型，避免最终驻守范围规则将它们改成返回驻守点；普通移动、攻击和 `NoAction` 仍受原有约束。幽灵和飓风的显式撤退仍优先输出移动命令。修理器的正常与预备候选都排除正在引导战术跃迁的目标，原生订单结束后恢复选择，修理能力 ID 与工人调度规则保持原样。集成回归见 `test_bc_safety_retreat_guard.py`、`test_terran_channel_guard.py` 和 `test_repair_native_ability.py`。

基地受到可见战斗单位威胁时，自动防御可临时征用家中和已出征编队的部队，按空地战力需求挑选，而非直接调回全军。出征编队保留成员与存活统计，暂停对回援成员下令，并在观测中显示 `Auto-defending`；危机解除后恢复当前任务。正在装卸、实际召回、变形和经济施法的单位不被打断。对应检查为 `test_home_emergency_defense.py`、`test_emergency_mission_handoff.py` 和 `test_auto_defense_observation.py`。
