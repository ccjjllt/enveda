# 075 当前研究

更新于 2026-11-30。比赛用 **MRR@25**。正式分数、离线独立得分与盲测运行状态分开记录。

## 正式结果

| 版本 | 公榜与回执 |
| --- | --- |
| 本队最好 | Koushik v1 复现 **0.511**（`59042751`），C45 换首 `59116968` 和严格 H1 `59133515` 同分。 [原版](../../data/references/075-public-0511-submission-2026-11-28.json) · [C45](../../data/references/075-v80-c45-terminal-formal-submission-2026-11-30.json) · [H1](../../data/references/075-v80-archived-pooled-head-formal-submission-2026-11-30.json) |
| 保留基线 | 068a N-1c，`LAM=0.35`，**0.492**（`58412029`）。 [源码](../068-n1c-lam035/068a/) |
| 公榜与最佳已核实公开方案 | 榜首 **0.569**；Ishan Karnick 的母体谱叠加 **0.512**（`59074739`），发布了赛用 notebook，未公开多母体索引选择规则。 [公榜](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) · [作者方案及复现](../../data/references/075-public-0512-parent-spectrum-evidence-2026-11-30.json) |
| 已出分单因素 | VT 仅关批量填槽 **0.508**（`59131456`），较原版低 **0.003**。 [正式回执](../../data/references/075-v80-vt-score-only-formal-submission-2026-11-30.json) |
| 已提交待分 | C32 非有限能量回退 `59140834`、H1 后恢复 C41 首位 `59141474`。 [C32](../../data/references/075-v80-c32-ce-formal-submission-2026-11-30.json) · [C41](../../data/references/075-v80-c41-recovery-formal-submission-2026-11-30.json) |

## 保留的证据

- **VT 填槽。** 只关闭批量填槽使 RIKEN80 **0.763226→0.767752**、E18096 **0.685066→0.694444**、Pluskal64 **0.822725→0.827311**。完全跳过 VT 相对该规则只多 **+0.002334 / +0.001215 / +0.000430**，没有新增首位或前 25 命中。正式公榜方向与这三组离线对照相反。恢复原填槽作为赛用基准，按来源与加合物核对可重复的差异。 [两组对照](../../data/references/075-v80-vt-score-only-grade-2026-11-30.json) · [Pluskal](../../data/references/075-pluskal-v80-vt-score-only-grade-2026-11-30.json)
- **母体全窗。** 作者索引在 83 个活跃窗的 **133,231** 个训练关联单母体候选均可独立复算。作者全索引与独立单母体在 176 道留出题上均未改变真值名次。`qingyu1232` 的 T4 重建在 400 道流程占位题上逐字节复现作者两阶段输出，12 个活跃窗，重建耗时 **27.78 秒**。 [索引](../../data/references/075-v80-parent-index-windows-grade-2026-11-30.json) · [作者臂](../../data/references/075-v80-parent-spectrum-window-grade-retry-2026-11-30.json) · [单母体](../../data/references/075-v80-parent-singleton-grade-v2-2026-11-30.json) · [T4 回执](../../data/references/075-v80-parent-rebuilt-smoke-v2-2026-11-30.json)
- **真实双模型重排。** E18096 的严格 H1 从 **0.685066** 到 **0.728469**。E180121 在 H1 后恢复同谱双模型支持的 C41 首位为 **0.710886→0.730796**，新增 4 个正确首位。E18096 的独立复验验签 241 张谱，严格恢复零动作，宽守卫 3 个提名均非真值，MRR@25 **0.728469** 持平。 [C41 留出](../../data/references/075-e180121-v80-c41-recovery-score-v2-2026-11-30.json) · [独立复验](../../data/references/075-e18096-v80-c41-recovery-score-2026-11-30.json)
- **首式与深池。** 原 E18096 旧名单扩池为 **0.469204→0.565558**；精确 0.511 的等预算验证只新增 2 个 C34 漏题，严格骨架隔离 7 题没有独有增量。MB110 原粗筛 **355,534** 个逐题候选覆盖 52 道原榜漏题中的 **42** 个真结构，其中 **16** 个在原第 100 位之后。保留池，排序增益须单独验证。 [E18096](../../data/references/075-e18096-v80-c34-formula-supply-2026-11-30.json) · [深池覆盖](../../data/references/075-mb110-c34-deep-oracle-2026-11-30.json)
- **实测参比。** 合规 MassSpecGym 谱在 1,335 道来源留出题的谱库检索中 **0.250319→0.303191**；钠加合物 881 题 **0.134128→0.226069**。有赛用候选和 APEX 保护的 RIKEN 终榜对照尚未出现增益。GNPS 扩库 /2 正确识别 **389,560** 张 GNPS 谱，22 库原始编号读档失败、30 库触及预算，未核实可用原采集研究标识。五个标准库经官方旧接口交叉核对 **648** 个精确交集，核实 **51** 条标准品，**0** 条提供可确认的原采集研究编号。 [来源试验](../../data/references/075-harmonized-gnps-legacy-pilot-2026-11-30.json) · [质子化回执](../../data/references/075-harmonized-msg-peaks-2026-11-30.json) · [钠谱](../../data/references/075-msg-sodium-grade-2026-11-30.json) · [GNPS](../../data/references/075-harmonized-gnps-direct-assets-v2-2026-11-30.json)
- **RIKEN80 对照队列。** 固定 64 个弱参比和 16 个强参比，合计 80 个骨架、212 张谱，与开发队列的比赛身份和通用骨架重叠均为零。谱来自比赛训练数据，用于衡量跨来源转移。 [排重](../../data/references/075-riken-pc-guard-identity-audit-2026-11-29.json) · [采集桥接](../../data/references/075-riken-pc-guard-acquisition-bridge-2026-11-29.json) · [精确 v80](../../data/references/075-riken-pc-guard-v80-archive-2026-11-29.json)

## 活跃验证

| 作业 | 判定依据 |
| --- | --- |
| RIKEN64 VT、C45 和 FT 组合 | 64 题、183 张谱的独立评分 **0.685432→0.695848**，其中 FT 单独为 **0.693244**、仅关填槽 **0.688036**、C45 单独持平。组合首位及前五各增 1，前 25 数不变；骨架区间 **[0,+0.03125]**，无合格错谱。主办方确认隐藏谱均来自 timsTOF，现有 FT 分支不接受该仪器。 [评分](../../data/references/075-riken64-v80-c45-ft-score-2026-11-30.json) · [主办方数据说明](https://www.kaggle.com/code/evgendvorkin/enveda-casmi-2026/input?scriptVersionId=350922451) |
| RIKEN64 实测参比供给 | 钠参比独有真结构覆盖 **0/64**，结束此配置。已有质子化参比元数据覆盖 **5/8** 道漏题，官方 2、MassSpecGym 3，均属 30 道弱库、无 APEX 题；同加合物独立检索中，先前覆盖的 2 道官方漏题有 1 道排第 12，0 道过旧阈值。MassSpecGym 的 3 道分别排第 1、第 2、未检出，只有第 1 道过旧阈值。64 道用移峰对照，衡量参比检索。 [同 H 评分](../../data/references/075-riken64-h-reference-gap-score-2026-11-30.json) · [同 H 盲测](../../data/references/075-riken64-h-reference-gap-blind-2026-11-30.json) · [独立覆盖](../../data/references/075-riken64-cross-adduct-ref-score-2026-11-30.json) |
| timsTOF 的 VT 填槽 | E18096 去填槽使 **0.685066→0.694444**，前五 **76→80**，C45 两臂均零换位。E180121 原榜逐字节复现，去填槽 **0.698489→0.711236**，前五 **97→103**，修复 9 道真结构降位，首位与前 25 持平。两组均为无强库、无 APEX 提升的质子化谱，仍无法定位公榜反号。 [E18096](../../data/references/075-e18096-v80-vt-c45-crossover-score-2026-11-30.json) · [E180121](../../data/references/075-e180121-v80-vt-attribution-score-2026-11-30.json) |
| C41 原序优先 | E180121 的 121 道 timsTOF 质子化题均满足弱库、无 APEX 提升和原阶段完成条件。固定名单宽度并优先取原 C41 **0.698489→0.769146**，新增 12 个首位、2 个前 25，无对应损失。保留 C41 候选集合并沿用原终榜顺序为 **0.742857**。继续核对互斥的 E18096。 [E180121 评分](../../data/references/075-e180121-c41-precedence-score-2026-11-30.json) · [E18096 盲测](../../data/references/075-e18096-c41-precedence-blind-2026-11-30.json) |
| MB110 CE 与 BCE 深池 | /2 重算的 **355,534** 行和 **101** 个原榜头已验签。Parquet 文件、顺序及 Float64 分数均与独立见证完全一致，归一化作业使用这份封存结果。 [独立摘要](../../data/references/075-mb110-c34-canonical-witness-q-2026-11-30.json) · [重算](../../data/references/075-jiyujia-mb110-c34-full-reservoir-v2-2026-11-30.json) · [归一化](../../data/references/075-jiyujia-mb110-c34-normalized-reservoir-2026-11-30.json) |
| 跨分子式实谱近邻 | 固定 C34 提案式与 C41 名单。供体筛选剔除留出身份、通用骨架和近重复谱，封存后比较真实子式、错谱、仅组成和原始峰近邻。Kaggle 供体准备 /2 已受理。 [方法](https://arxiv.org/html/2610.02249v1#S5) · [供体回执](../../data/references/075-khoo-subformula-e180121-donors-v2-2026-11-30.json) |
| 同仪器公开参比 | MetaSci 六板 **48** 个计划质子化结构中 **3** 个通过实测谱峰和前体核验，三板重放未核实厂商扫描 ID 或唯一碰撞能。 [MetaSci](../../data/references/075-metasci-peak-qualification-2026-11-30.json) |

## 口径

Kaggle 断网运行。可见占位集只做流程检查。结构按规范身份和通用骨架分组留出，谱库按采集来源和近重复隔离。同一候选预算下报告升首、丢首和错谱对照。

[已停止方向](../../archive/research-archive.md) · [机器回执](../../data/references/) · [远端操作](../../ops/remote-workflow.md)
