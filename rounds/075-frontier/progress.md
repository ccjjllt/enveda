# 075 当前研究

更新于 2026-11-30。比赛用 **MRR@25**。正式分数、离线独立得分与盲测运行状态分开记录。

## 正式结果

| 版本 | 公榜与回执 |
| --- | --- |
| 本队最好 | Koushik v1 复现 **0.511**（`59042751`）；C45 末段换首同为 **0.511**（`59116968`）。 [原版](../../data/references/075-public-0511-submission-2026-11-28.json) · [C45](../../data/references/075-v80-c45-terminal-formal-submission-2026-11-30.json) |
| 保留基线 | 068a N-1c，`LAM=0.35`，**0.492**（`58412029`）。 [源码](../068-n1c-lam035/068a/) |
| 公榜与最佳已核实公开方案 | 榜首 **0.569**；Ishan Karnick 的母体谱叠加 **0.512**（`59074739`），发布了赛用 notebook，未公开多母体索引选择规则。 [公榜](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) · [作者方案及复现](../../data/references/075-public-0512-parent-spectrum-evidence-2026-11-30.json) |
| 已提交待分 | VT 仅关批量填槽 `59131456`、严格 H1 `59133515`、C32 非有限能量回退 `59140834`、H1 后恢复 C41 首位 `59141474`。 [VT](../../data/references/075-v80-vt-score-only-formal-submission-2026-11-30.json) · [H1](../../data/references/075-v80-archived-pooled-head-formal-submission-2026-11-30.json) · [C32](../../data/references/075-v80-c32-ce-formal-submission-2026-11-30.json) · [C41](../../data/references/075-v80-c41-recovery-formal-submission-2026-11-30.json) |

## 保留的证据

- **VT 填槽。** 只关闭批量填槽使 RIKEN80 **0.763226→0.767752**、E18096 **0.685066→0.694444**、Pluskal64 **0.822725→0.827311**。完全跳过 VT 相对该规则只多 **+0.002334 / +0.001215 / +0.000430**，没有新增首位或前 25 命中。在原首位、宽度和 APEX 保护下，部分面板的完全跳过臂更低。 [两组对照](../../data/references/075-v80-vt-score-only-grade-2026-11-30.json) · [Pluskal](../../data/references/075-pluskal-v80-vt-score-only-grade-2026-11-30.json)
- **母体全窗。** 83 个活跃窗中，作者索引的 **133,231** 个训练关联单母体候选均可独立复算。作者全索引与独立单母体两臂在 176 道留出题上均未改变真值名次。保留索引核验和在跑的 `qingyu1232` T4 预检。 [索引](../../data/references/075-v80-parent-index-windows-grade-2026-11-30.json) · [作者臂](../../data/references/075-v80-parent-spectrum-window-grade-retry-2026-11-30.json) · [单母体](../../data/references/075-v80-parent-singleton-grade-v2-2026-11-30.json) · [T4 回执](../../data/references/075-v80-parent-rebuilt-smoke-v2-2026-11-30.json)
- **真实双模型重排。** E18096 的严格 H1 从 **0.685066** 到 **0.728469**。叠加 VT 限制版只多 **0.001045**，少 1 个正确首位。E180121 在 H1 后按同谱双模型分恢复 C41 首位为 **0.710886→0.730796**，新增 4 个正确首位；MassBank110、RIKEN80 均零动作。 [VT × H1](../../data/references/075-e18096-v80-vt-h1-factorial-score-2026-11-30.json) · [C41 留出](../../data/references/075-e180121-v80-c41-recovery-score-v2-2026-11-30.json)
- **首式与深池。** 原 E18096 旧名单扩池为 **0.469204→0.565558**；精确 0.511 的等预算验证只新增 2 个 C34 漏题，严格骨架隔离 7 题没有独有增量。MB110 原粗筛 **355,534** 个逐题候选覆盖 52 道原榜漏题中的 **42** 个真结构，其中 **16** 个在原第 100 位之后。保留池，排序增益须单独验证。 [E18096](../../data/references/075-e18096-v80-c34-formula-supply-2026-11-30.json) · [深池覆盖](../../data/references/075-mb110-c34-deep-oracle-2026-11-30.json)
- **实测参比。** 合规 MassSpecGym 谱在 1,335 道来源留出题的谱库检索中 **0.250319→0.303191**；钠加合物 881 题 **0.134128→0.226069**。有赛用候选和 APEX 保护的 RIKEN 终榜对照尚未出现增益。GNPS 扩库 /2 正确识别 **389,560** 张 GNPS 谱，22 库原始编号读档失败、30 库触及预算，未核实可用原采集研究标识。 [质子化回执](../../data/references/075-harmonized-msg-peaks-2026-11-30.json) · [钠谱](../../data/references/075-msg-sodium-grade-2026-11-30.json) · [GNPS](../../data/references/075-harmonized-gnps-direct-assets-v2-2026-11-30.json)

## 活跃验证

| 作业 | 判定依据 |
| --- | --- |
| RIKEN64 VT、C45 和 FT 组合 | `zhuating` 的 64 题、183 张谱。盲封逐字节复现原终榜，去填槽改变 32 份名单，FT 改变 3 份，C45 单独零动作。独立评分已受理，无合格匹配错谱。 [盲封](../../data/references/075-riken64-v80-c45-ft-blind-v2-2026-11-30.json) · [评分](../../data/references/075-riken64-v80-c45-ft-score-2026-11-30.json) |
| RIKEN64 异加合物参比 | 同一 64 题，在 10 ppm 中性质量窗核对真实覆盖，官方、MassSpecGym、两套 APEX 分开，排除近重复谱。只统计漏题覆盖与理论上限。 [盲封](../../data/references/075-riken64-cross-adduct-ref-blind-2026-11-30.json) · [评分](../../data/references/075-riken64-cross-adduct-ref-score-2026-11-30.json) |
| 公开中性丢失排序 | 作者 A 在 400 份可见名单零改动，B 已取消，尚无可归因分数。用 RIKEN80、E18096 的 176 题和 453 张谱比对原候选、同采集错谱或移峰，再接原 VT 和无填槽 VT；/2 按旧匿名归档字段清单核验。 [作者 A](https://www.kaggle.com/code/samarthmishra208/casmi26-41a-nlc-ranks2to25/versions/2) · [离线回执](../../data/references/075-v80-nlc-transfer-blind-v2-2026-11-30.json) |
| MB110 CE 与 BCE 深池 | `jiyujia` 已验签同账号 110 题、170 张谱，Kaggle 正重算原始池。归一验签后比较实谱与零峰，在原第 100 名之后提名，固定原前五并独立评分。 [匿名桥](../../data/references/075-mb110-native-ce-query-transport-retry-2026-11-30.json) · [原始池](../../data/references/075-jiyujia-mb110-c34-full-reservoir-2026-11-30.json) |

## 口径

Kaggle 断网运行。可见占位集只做流程检查。结构按规范身份和通用骨架分组留出，谱库按采集来源和近重复隔离。同一候选预算下报告升首、丢首和错谱对照。

[已停止方向](../../archive/research-archive.md) · [机器回执](../../data/references/) · [远端操作](../../ops/remote-workflow.md)
