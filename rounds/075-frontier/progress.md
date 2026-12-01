# 075 当前研究

2026-12-01 更新。比赛指标为 **MRR@25**。

## 正式成绩与可复现版本

- 本队最好 **0.511**，068a 底座 **0.492**（`58412029`），12 月 1 日公榜首位 **0.573**。已核实的最高公开代码为 Aditya 的 Exp355、Exp356，原作者正式成绩均为 **0.514**。 [本队回执](../../data/references/075-public-0511-submission-2026-11-28.json) · [公开版本](../../data/references/075-public-exp355-score-binding-2026-12-01.json)
- 正式计分中有 `qingyu1232` 复现版 **59182778**、`zhuating` VT 回退版 **59183192** 和 Exp355 原训练权重版 **59190641**。后者的 400 行可见 CSV 与原版逐字一致。 [复现版](../../data/references/075-v80-parent-parallel-formal-2026-12-01.json) · [VT 回退](../../data/references/075-v80-parent-checkpoint-fallback-formal-2026-12-01.json) · [Exp355 提交](../../data/references/075-exp355-producer-vt-formal-2026-12-01.json) · [可见回放](../../data/references/075-exp355-producer-vt-visible-2026-12-01.json)

## 继续推进

| 方向 | 证据与当前状态 |
| --- | --- |
| Exp355 双模型 | 实谱相对原排序在 E18096 **+0.005241**，多 3 道前五，区间触零。RIKEN80 **−0.017012**。两组实谱都优于移峰。正在用独立身份的 E180121 复验同仪器迁移。 [E18096](../../data/references/075-e18096-exp355-terminal-fresh-2026-12-01.json) · [RIKEN80](../../data/references/075-riken80-exp355-terminal-fresh-2026-12-01.json) · [E180121](../../data/references/075-e180121-exp355-terminal-fresh-2026-12-01.json) |
| 实谱短名单 | MassBank 36 道旧榜漏题的短名单前 25 命中 **5→11**，前五 **2→6**。JESTR 重排后的单候选补位与移峰同分。E180121 尾部核分及 CASMI2022 深池复验在跑。 [MassBank](../../data/references/075-mb110-fragment-inverse-retrieval-2026-12-01.json) · [二阶段](../../data/references/075-mb110-jestr-shortlist-2026-12-01.json) · [尾部](../../data/references/075-e180121-jestr-tail-2026-12-01.json) · [CASMI2022](../../data/references/075-casmi2022-c34-inverse-fragment-2026-12-01.json) |
| VT 分流检查点 | 两个 Enveda-180 身份隔离面板各增 **5、7** 道前五。Pluskal64 **0.822725→0.827741**，前 25 **59→64**。已提交同一规则。 [Enveda](../../data/references/075-v80-vt-checkpoint-fallback-2026-11-30.json) · [Pluskal](../../data/references/075-pluskal-v80-vt-checkpoint-2026-12-01.json) |
| 稀有离子排序 | MIST 增强权重的实谱改变 **33/33** 个合格预测式的前 32 位指纹，待训练目录排重。另在 E18057 用多采集共有碎片与移峰对照检验固定候选池。 [MIST](../../data/references/075-e18057-mist-aug-native-2026-12-01.json) · [目录审计](../../data/references/075-mist-aug-catalog-audit-2026-12-01.json) · [碎片对照](../../data/references/075-e18057-native-inverse-graph-2026-12-01.json) |

## 可复用结论

- **排序是主要瓶颈。** E18057 的 56 道漏题有 **50** 道真值在 10 ppm 池内，**48** 道在百位之后。MB110 的 52 道可审计漏题有 **42** 道真值在深池，冻结前五式覆盖 36 道独立漏题中的 **23** 道。 [E18057](../../data/references/075-e18057-native-retrieval-gap-v2-2026-11-30.json) · [MB110](../../data/references/075-mb110-c34-deep-oracle-2026-11-30.json) · [多式上限](../../data/references/075-mb110-mist-aug-headroom-2026-12-01.json)
- **争取前排增益。** 公榜差 **0.062**，固定前 20 后，全部漏题在第 21 位补对的理论上限也只有 **0.0476**。同式候选等预算加深在 E180121 增益至多 **0.002004**，MB110 持平。 [榜单](../../data/references/075-public-frontier-delta-2026-12-01.json) · [同式加深](../../data/references/075-v80-depth-iceberg21-2026-12-01.json)
- **谱库按来源验证。** MassSpecGym 的 1,335 道来源留出题 **0.250319→0.303191**。 [谱库核分](../../data/references/075-harmonized-msg-peaks-2026-11-30.json)

Kaggle 断网运行。可见占位集用于流程验证。结构评估按规范身份和通用骨架分组留出，谱库评估另隔离采集来源与近复制。

[结案归档](../../archive/research-archive.md) · [远端操作](../../ops/remote-workflow.md)
