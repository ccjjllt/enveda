# 075 当前研究

2026-12-01 更新。比赛指标为 **MRR@25**。代码、可见回放、独立核分和正式结果分别记录。

## 正式成绩与可复现版本

- 本队最好 **0.511**（`59042751`、`59157801`），保留 068a **0.492**（`58412029`）。12 月 1 日公榜首位 **0.573**（`59171941`）。目前核实的最高公开代码是 Aditya 的 Exp355 和 Exp356，原作者正式提交各 **0.514**（`59161756`、`59162681`）。 [本队回执](../../data/references/075-public-0511-submission-2026-11-28.json) · [公开版本核对](../../data/references/075-public-exp355-score-binding-2026-12-01.json)
- `qingyu1232` 的公开方案复现版 **59182778** 和 `zhuating` 的 VT 回退版 **59183192** 均已正式受理，隐藏分待出，团队当天余 3 次。 [复现版](../../data/references/075-v80-parent-parallel-formal-2026-12-01.json) · [VT 回退](../../data/references/075-v80-parent-checkpoint-fallback-formal-2026-12-01.json)

## 继续推进

| 方向 | 证据与当前状态 |
| --- | --- |
| Exp355 公开复现 | 用 `zhuating` 的 T4 运行私有断网原版，代码逐字一致。作者可见运行因 Python 版本不匹配跳过 ICEBERG、GLACIER，改序 **0/400**，隐藏分的模型贡献和 `scorer-v2` 许可待核实。 [作者版本](https://www.kaggle.com/code/adityaraj0612/casmi26-exp355-0511-icegl-only/versions/1) · [复跑回执](../../data/references/075-public-exp355-exact-visible-run-2026-12-01.json) |
| VT 分流检查点 | 两个身份隔离的 Enveda-180 面板各增 **5、7** 道前五。独立 Pluskal64 **0.822725→0.827741**，前 25 **59→64**，首位与前五持平。已提交同一回退规则。 [Enveda](../../data/references/075-v80-vt-checkpoint-fallback-2026-11-30.json) · [Pluskal](../../data/references/075-pluskal-v80-vt-checkpoint-2026-12-01.json) |
| MIST 增强权重 | 9 道稀有正离子的 **33/33** 个合格预测式中，实谱均改变仅前体的前 32 位指纹。作者候选目录有 **3,922,527** 条，首次重合审计取消后已提交 CPU 并行重扫。上游 GLACIER 训练复现仍待作者说明。 [离子流程](../../data/references/075-e18057-mist-aug-native-2026-12-01.json) · [目录审计](../../data/references/075-mist-aug-catalog-audit-2026-12-01.json) · [比赛讨论](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762228) |
| 生成验证 | FRIGID 在 **2,303** 个骨架隔离样本上将精确长度覆盖从 **10.12%** 提到 **37.21%**，**24** 次解码零精确式。MARLIN 在质量窗内留下实谱 **1** 个、空谱 **0** 个候选，均零结构命中。 [FRIGID 长度](../../data/references/075-frigid-msg-train-length-2026-12-01.json) · [解码](../../data/references/075-frigid-msg-author-smoke-2026-12-01.json) · [MARLIN](../../data/references/075-c34-marlin-formula-free-2026-12-01.json) |
| CANOPUS 权重 | **69** 道身份和骨架隔离题的实谱与同式移峰均改变前 32 位。作者来源说明与后续论文对 NPLIB1 是否含 NIST 的描述冲突，暂停正式用途与独立核分。 [来源回执](../../data/references/075-mb110-canopus-msgpt-likelihood-2026-12-01.json) |

## 可复用结论

- **候选排序。** E18057 的 56 道漏题有 50 道真结构在严格 10 ppm 池内，其中 48 道排名在第 100 位后；MB110 的 52 道可审计漏题有 42 道在深池内。多路前五式并集已经覆盖有 LOTS 支持的 **41/42** 道漏题，另加谱单头零独有公式命中。固定候选预算和错谱对照优先用于检验排序增益。 [E18057](../../data/references/075-e18057-native-retrieval-gap-v2-2026-11-30.json) · [MB110](../../data/references/075-mb110-c34-deep-oracle-2026-11-30.json) · [分子式](../../data/references/075-e18057-complete-formula-head-2026-11-28.json)
- **MassBank 多式余量。** 53 道实测训练隔离题里有 36 道旧榜漏题。冻结前五式覆盖其中 **23** 道真结构，**9** 道原候选在百位之后，首式仅覆盖其中 **3** 道。原前五按同式完美调序的 MRR@25 上限为 **+0.009434**。 [候选预检](../../data/references/075-mb110-mist-aug-preflight-2026-12-01.json) · [可达性核分](../../data/references/075-mb110-mist-aug-headroom-2026-12-01.json)
- **榜首差距。** 当前差 **0.062**。固定前 20 时，即使所有漏题都在第 21 位补对，MRR@25 增量上限仍是 **1/21≈0.0476**。尾部实验用来验证能否召回，缩小差距还需独立验证前排净增益。 [榜单](../../data/references/075-public-frontier-delta-2026-12-01.json)
- **实测参比。** MassSpecGym 在 1,335 道来源留出题的库检索由 **0.250319→0.303191**。RIKEN64 的 8 道漏题中仅一条同加合物参比过旧阈值。MoNA 两库逐条筛选后，四面板 **133** 道旧榜漏题无新增真值。 [库检索](../../data/references/075-harmonized-msg-peaks-2026-11-30.json) · [RIKEN64](../../data/references/075-riken64-h-reference-gap-score-2026-11-30.json) · [MoNA 核分](../../data/references/075-mona-natural-ref-grade-2026-12-01.json)
- **同式等预算。** E180121 上 GLACIER 深位相对浅位 **−0.001377**。ICEBERG 深位较原榜 **+0.002004**，增 1 道前五，身份与骨架隔离的 39 题持平。两模型在 MB110 均持平。 [GLACIER](../../data/references/075-v80-same-formula-depth-budget-2026-12-01.json) · [ICEBERG](../../data/references/075-v80-depth-iceberg21-2026-12-01.json)

Kaggle 断网运行。可见占位集用于流程验证。结构评估按规范身份和通用骨架分组留出，谱库评估另隔离采集来源与近复制。

[结案归档](../../archive/research-archive.md) · [远端操作](../../ops/remote-workflow.md)
