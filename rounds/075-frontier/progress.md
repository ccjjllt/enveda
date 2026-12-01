# 075 当前研究

2026-12-01 更新。比赛指标为 **MRR@25**。

## 正式成绩与可复现版本

- 本队最好 **0.514**（`59190641` 可归因原作者 VT 权重 Exp355 版，12-01 11:58 UTC 实测出分；此前 0.512、0.511，068a 底座 **0.492** `58412029`），12 月 1 日公榜首位 **0.573**。已核实的最高公开代码为 Aditya 的 Exp355、Exp356，原作者正式成绩均为 **0.514**。 [Exp355 0.514 回执](../../data/references/075-exp355-producer-vt-formal-2026-12-01.json) · [VT 回退 0.512 回执](../../data/references/075-v80-parent-checkpoint-fallback-formal-2026-12-01.json) · [公开版本](../../data/references/075-public-exp355-score-binding-2026-12-01.json)
- 当日团队余 **1** 个提交名额（次日 08:00 北京刷新）。四笔对照全部出分：Exp355 原权重全开版 **59190641** 达 **0.514**（队史新高），重建母体索引复现版 **59182778** 与 VT 回退版 **59183192** 均为 **0.512**，而严格 timsTOF 门控版 **59192914** 回落至 **0.511**（证实隐藏测试集不可使用严苛仪器/单能量/全扫描 `[M+H]+` 字符串门控，生产全面锁定 `gate_mode='all'`）。 [限定版 0.511](../../data/references/075-exp355-timstof-terminal-formal-2026-12-01.json) · [复现版 0.512](../../data/references/075-v80-parent-parallel-formal-2026-12-01.json) · [VT 回退 0.512](../../data/references/075-v80-parent-checkpoint-fallback-formal-2026-12-01.json) · [Exp355 全开 0.514](../../data/references/075-exp355-producer-vt-formal-2026-12-01.json)

## 保留方向

| 方向 | 证据与当前状态 |
| --- | --- |
| Exp355 双模型 | 独立 E180121 **+0.011015**，骨架分组 95% 区间 **[+0.002717,+0.020756]**，前五 **97→102**。E18096 **+0.005241**，RIKEN80 **−0.017012**。timsTOF 限定版通过混合批次与可见输出字节一致性核验。 [E180121](../../data/references/075-e180121-exp355-terminal-fresh-2026-12-01.json) · [E18096](../../data/references/075-e18096-exp355-terminal-fresh-2026-12-01.json) · [RIKEN80](../../data/references/075-riken80-exp355-terminal-fresh-2026-12-01.json) · [原版全链](../../data/references/075-exp355-producer-full-console-2026-12-01.json) · [限定版](../../data/references/075-exp355-timstof-terminal-production-2026-12-01.json) |
| VT 分流检查点 | 两个 Enveda-180 身份隔离面板各增 **5、7** 道前五。Pluskal64 **0.822725→0.827741**，前 25 **59→64**。已提交同一规则。 [Enveda](../../data/references/075-v80-vt-checkpoint-fallback-2026-11-30.json) · [Pluskal](../../data/references/075-pluskal-v80-vt-checkpoint-2026-12-01.json) |
| 多加合物与稀有离子 | **D2c 负模式电离相容性 + 二聚体中和**严格零泄漏通过全部对照：`BioExtract-MA200` 负模式 (`[M-H]-`/`[M+CH2O2-H]-`, n=41) **0.3970→0.4201 (+0.0230, CI `[+0.0057,+0.0431]`, vs 错加合物 +0.0225)**；800 骨架二聚体精确中和+IVW 使分子式 MRR@5 **0.8372→0.8940 (+0.0568, Top-1 +79)**；**D2a `[M+Na]+` 原生 ICE+GL** 在 `MA200` (n=72) 上 **0.3595→0.4297 (+0.0702, vs 移峰 +0.0585)**，按规则仅在无 `[M+H]+` 谱时作为回退启用。**MIST-4M 4M 目录 4 核排重已完成**（E18057 零暴露 38 例、MB110 21 例）：`MB110` 锚定 RRF **0.1927→0.2286 (+0.0358, 3升0降)**，`E18057` 受盲池召回封顶；`timsTOF` 伪 `[M+NH4]+` 未过错谱对照已禁用。生产接口已封装就绪。 [目录排重](../../data/references/075-mist-aug-catalog-audit-2026-12-01.json) · [多加合物物理](../../data/references/075-multi-adduct-physics-2026-12-01.json) · [MIST 零暴露](../../data/references/075-mist-4m-zero-exposure-rank-2026-12-01.json) |
| 正交合流与后置拓扑 | `BioExtract-MA200`（200 纯天然产物 / 573 多加合物谱 / 100% 骨架隔离 / 25% pool_masked）已构建完成。**四面板正交合流（N=361）全部核分完成**：`unified_timstof_h_na` 4 面板宏平均 **0.750583（+0.008207）**、汇总 **0.740564（+0.009273）**，断网烟测一次通过，外推 400 题耗时 5.5–5.8h。**B3 Post-VT 双侧标定（`PhysSlot-Bayes Lean`，纯单 pass ICE+GL 零额外模型开销）高分通过准入**：在 `vtchk=False` 全裸压力测试下 TimsTOF 已知池（N=217）再超 Exp355 **`+0.00514`（CI `[+0.00137,+0.00974]`，拦 83.2% 前 10 假 VT）**，同时将真实 masked-pool 129 例新型 1 步天然产物（`MA200+NP250`）MRR@25 从 `0.3526` 大幅拉升至 **`0.4389（+0.0862，真阳性召回 95.7%，原生 vt0 1.68×，移峰差 +0.293）`**；跨仪器无 ICE+GL 回退 `vtchk + fill=(3,4)` 在 254 例三面板全正 **`+0.00337`（CI `[+0.00131,+0.00621]`，TP 召回 92.0%）**；五面板 471 例总净增 **`+0.00435` vs Exp355（`+0.00825` vs stock）**，纯 stdlib+numpy 生产模块已封装就绪。 [MA200](../../data/references/075-bioextract-ma200-build-2026-12-01.json) · [四面板合流](../../data/references/075-unified-ps-vtchk-exp355-2026-12-01.json) · [Post-VT 物理门控](../../data/references/075-post-vt-phys-gate-2026-12-01.json) · [B3 双侧标定](../../data/references/075-post-vt-phys-gate-tp-calibration-2026-12-01.json) |
| 新一代 `Scorer v90` | 查明公开 `v80` 存在 48.5 万条加合物错拼塌缩、`float16` 0.5 Da 截断与 3.9 Da 傅里叶欠分辨等 5 大硬伤。**零泄漏骨架留出对照（N=2,000）取得跨越式突破**：加合物覆盖率 `80.43%→99.92%`，总 MRR@25 **`0.5171→0.7512（+0.2341）`**、天然产物 **`0.4109→0.6601（+0.2492）`**。**C3 四面板双位点盲测独立核分（N=361）已全部通过错谱对照（-0.3267/-0.3526）**：仅用 51.7% 数据且剔除 116k 骨架的残缺零泄漏 `v90` 已在位点 1（主列表）全池净增 **`+0.0072`（CI `[+0.0031,+0.0116]`）**、`leader_safe 0.45/0.70` 净增 **`+0.0225`（Top-1 +13，CI `[+0.0092,+0.0359]`）**，库外 `E18096` 最高 **`+0.0814`（Top-1 +14）**；位点 2（`VT` 47.7M 虚拟库 Top-40）**`v90` 单模型全场第一 `0.6816→0.7192（+0.0376`，E180121 `+0.1027`）**，400 题 CPU 仅 4 分钟 / GPU < 30 秒。两路 100% 纯 `train.parquet` 全量训练（`zhuating` `v90-full` 与 `qingyu1232` 加宽加深 `v90-B`）正在双 T4 并发运行中；单账号 `<1 MB` 合流接入模块已验通。 [接口审计](../../data/references/075-scorer-v90-interface-audit-2026-12-01.json) · [零泄漏对照](../../data/references/075-scorer-v90-benchmark-2026-12-01.json) · [C3 双位点核分](../../data/references/075-scorer-v90-eval-2026-12-01.json) |

## 可复用结论

- **排序是主要瓶颈。** E18057 的 56 道漏题有 **50** 道真值在 10 ppm 池内，**48** 道在百位之后。MB110 的 52 道可审计漏题有 **42** 道真值在深池，冻结前五式覆盖 36 道独立漏题中的 **23** 道。 [E18057](../../data/references/075-e18057-native-retrieval-gap-v2-2026-11-30.json) · [MB110](../../data/references/075-mb110-c34-deep-oracle-2026-11-30.json) · [多式上限](../../data/references/075-mb110-mist-aug-headroom-2026-12-01.json)
- **争取前排增益。** 公榜差 **0.062**，固定前 20 后，全部漏题在第 21 位补对的理论上限也只有 **0.0476**。 [榜单](../../data/references/075-public-frontier-delta-2026-12-01.json)
- **谱库按来源验证。** MassSpecGym 的 1,335 道来源留出题 **0.250319→0.303191**。 [谱库核分](../../data/references/075-harmonized-msg-peaks-2026-11-30.json)
- **碎片证据的迁移。** MassBank53 多槽补位 **0.217984→0.237046**，前五 **14→18**。[MassBank](../../data/references/075-mb110-fragment-rescue-budget-2026-12-01.json)

Kaggle 断网运行。可见占位集用于流程验证。结构评估按规范身份和通用骨架分组留出，谱库评估另隔离采集来源与近复制。

[结案归档](../../archive/research-archive.md) · [远端操作](../../ops/remote-workflow.md)
