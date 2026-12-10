# 研究归档

001–067 将公榜从 **0.323** 推至 **0.488**。068a 达到 **0.492**，069–074 的 kNN、ICE 和对齐方案最多持平。075 自研 `C1e` 达到 **0.520**，复现公开路线依次达到 **0.526、0.527、0.531**。当前提交及离线主线见 [研究进度](../rounds/075-frontier/progress.md)。下表的变化量均为离线 MRR@25，公榜单独标明。

## 12 月 10 日结案

| 方向 | 代表结果与放弃原因 |
| --- | --- |
| 多谱仲裁、候选近邻与残差排序（Wave-8–12、35） | 公开多谱仲裁原版公榜 **0.456**。Enveda 的双条件投票加碎片 **+0.00461**，两个分组方向相反；近邻实谱和残差指纹未迁移。391 道留出题均没有超过六条合格谱，无法验证扩展谱数。 [多谱](../data/references/075-wave8-e217-paired-scan-fragment-cpu-2026-12-09.json) · [正式对照](../data/references/075-wave8-public-e1-control-2026-12-10.json) |
| 深池补位与原 C34 加深（Wave-13、16、19、28–29、38、44、48、52、54） | 等预算碎片第 5 位插入在 Enveda 217 仅 **+0.00024**，外部面板 **+0.00914**。提高分子式、采集条件保留位及重排原 C34 深名单有个别短名单增益，最终前 25 零新增。保留冻结强底座与归因方法供后续补召回验证。 [等预算](../data/references/075-wave16-deep-fragment-budget-cpu-2026-12-09.json) · [采集条件](../data/references/075-wave54-c34-scan-reserve-2026-12-10.json) |
| PubChem 联合补位（Wave-86） | 217 道骨架隔离留出中，保护首位的联合补位离线 **+0.00154**，相对同一批题固定第 5 位仅 **+0.00061**（95% 区间跨零）。允许首位的实谱动作完全相同，补回 1 道、误降 1 道。停止联合补位，保留 Wave-79 的公开候选索引和等预算结论。 [核分](../data/references/075-wave86-pubchem-joint-insertion-2026-12-10.json) |
| 候选近邻与前向谱合流（Wave-121–122） | 初试 14 次换首多修正 1 道，采集匹配复核在 Enveda 217 上同预算持平。合流的实谱相对错谱 **+0.00230**，95% 区间跨零；两外部面板均未触发。保留原前向谱规则及封存预测回执。 [匹配核分](../data/references/075-wave122-forward-neighborhood-matched-2026-12-10.json) |
| 缓存打分增量（Wave-127） | 在 Enveda 217 上，三路实谱打分的同式前五方案做 20 次换首，修正 4 道、误降 5 道，**−0.00307 MRR@25**；正收益门控和同式锁首均持平。两外部面板无净增。保留冻结建模输入及核分。 [等预算对照](../data/references/075-wave127-tail-utility-2026-12-10.json) |
| 质量与引用的式内排序（Wave-119、120、123） | 校准可提高首选分子式命中，但未稳定提高结构前 25 召回。281 道新非质子化谱中，分子式分组后按引用排序使 MRR@25 下降 **0.01895**。MassBank 扩展剔除 Enveda 和 MassSpecGym 的相同身份及骨架后无新增独立题。保留核分和校准数据，式内谱证据另行验证。 [分层核分](../data/references/075-wave123-formula-structure-decomposition-2026-12-10.json) · [MassBank 筛选](../data/references/075-wave120-native-adduct-scaffold-panel-2026-12-10.json) |
| 原生谱 Spec2FP-v2（Wave-130） | 从头训练 29,616 条谱。281 道非质子化留出上相对实测近邻指纹 **−0.00496 MRR@25**，融合 **−0.00280**。第五位补回 5 道、挤出 3 道；配对实谱与错谱净收益相同。保留近邻指纹为主，并保留神经模型作为补召回对照。 [训练与核分](../data/references/075-wave130-spec2fp-native-2026-12-10.json) |
| 同式换首正式回放（Wave-60、63） | 两版公榜均为 **0.527**，保留 **0.531** 原版基线。仍保留同式前五的独立留出、错谱对照和写回记录。Wave-107 的额外补位仍在评分。 [Wave-60](../data/references/075-wave60-0531-forward-listwise-submission-2026-12-10.json) · [Wave-63](../data/references/075-wave63-0531-polarity-combined-submission-2026-12-10.json) |
| 纯负离子宽池补位（Wave-91–93） | 旧 47 题宽池比前五换首多 **+0.02927**。独立 35 题上少 **0.02054 MRR@25**，宽池没有新增前 25 真结构。有 C34 深排支持的规则实际补位 25 次，正确 0 次，16 道可配对题的实谱和错谱同分。保留前五换首，结束此宽池补位规则。 [旧归因](../data/references/075-wave92-negative-fusion-attribution-2026-12-10.json) · [独立对照](../data/references/075-wave93-negative-deep-support-2026-12-10.json) |
| 纯负离子谱裁剪与仪器改码（Wave-95、97、101–102） | 48 峰裁剪 MRR@25 持平；90% 总强度的双视图 **−0.00285**。35 道 Eawag 谱确属 Orbitrap，修正编码后紧凑库补位 MRR@25 持平。结束这两项变体。 [TIC 核分](../data/references/075-wave97-negative-spectrum-tic-2026-12-10.json) · [仪器核分](../data/references/075-wave102-negative-orbitrap-token-2026-12-10.json) |
| 四个 GNPS 纯负离子来源（Wave-100） | 四个实测谱库保留 2,278 条谱、1,478 个标准化表述。排除 Enveda 和 MassSpecGym 训练身份与骨架后剩 0 道。保留来源和筛选统计。 [筛选核查](../data/references/075-wave100-independent-negative-standards-2026-12-10.json) |
| 质子化第 5 位质量补位（Wave-112） | 四源缓存的 391 道题都为纯质子化。386 次补位零补回，原有命中后移带来 **−0.00097 MRR@25**。结束此扩展，其他加合物缺少该面板的实测覆盖。 [四面板核分](../data/references/075-wave112-guarded-compact-mass-transfer-2026-12-10.json) |
| FIDDLE 分子式接入（Wave-94） | 在旧 E18057 中，FIDDLE 实谱纠正 6 道首选式、误改 3 道。6 道纠正题的真结构均未进入存档 FIDDLE 路线的前 100。结束现有候选池的公式重排尝试，保留公式模型供有独立结构召回的实验使用。 [结构核查](../data/references/075-wave94-fiddle-formula-structure-ceiling-2026-12-10.json) · [训练来源](../data/references/075-fiddle-e180-score-2026-11-28.json) |
| GraphSpec 和同式难负样本续训（Wave-23、36、39–40） | 续训后在冻结 Enveda 217 上直接换首 **−0.17066**，与 v90 同向仍 **−0.04025**。和两个前向模型联合也没有可靠净增。内部训练留出改善未迁移至实际候选。 [独立核分](../data/references/075-wave36-graph-warm-terminal-2026-12-10.json) |
| 目录更新、谱库扩展与外部离子（Wave-17、24、27、30、41、53、64、77–81、88–89） | COCONUT 新版实测质量窗无新增真值。MSnLib 作者原始谱的 **2,971** 个候选与查询配对中真结构覆盖为 **0**；FragHub2 合并表缺少可核验的单次采集来源。MS-DIAL 质子化 **214** 个配对、纯负离子 **1** 个配对的真结构覆盖均为 **0**。原生钠谱持平，负离子 GLACIER 微调未迁移，MassBank 整链面板无纯负离子题。纯负离子 C34＋v90 合流仍在 Wave-63 正式验证。 [COCONUT](../data/references/075-wave41-coconut-delta-grade-2026-12-10.json) · [MSnLib](../data/references/075-wave81-msnlib-direct-coverage-2026-12-10.json) · [MS-DIAL 正离子](../data/references/075-wave88-msdial-reference-delta-2026-12-10.json) · [负离子](../data/references/075-wave89-msdial-pure-negative-2026-12-10.json) |
| TTT 结构生成和似然（Wave-45–47、49、66、68、71–72、82、84） | Enveda 的已知式诊断没有补回真结构。作者公开留出集修正填充后，在同一 T4 扩大到 **50** 条 beam，24 道仍无同式候选。候选似然的配对错谱与实谱同分，停止接入。 [公开正对照](../data/references/075-wave84-ttt-nplib1-author-beams-2026-12-10.json) · [候选似然](../data/references/075-wave68-listwise-ttt-likelihood-2026-12-10.json) |
| Wave-59 之后的重排消融（Wave-62、65、67、69–70、76、83、85） | 碰撞能量、候选连续分差、首位可信度和第 2–5 位重排均未提高原模型。碎片强度响应等量换首持平，候选特有峰似然相对原模型同预算 **−0.00922**。同式重排保留 Wave-59 原模型。 [碎片响应](../data/references/075-wave83-listwise-fragment-response-2026-12-10.json) · [特有峰](../data/references/075-wave85-listwise-fragment-likelihood-2026-12-10.json) |
| 公开 0.526/0.531 的调参和旧组合同分支（Wave-1–7、Phase 6、v94–v97） | `train.parquet` 全量二阶段替换公榜 **0.511/0.505**；跨式贝叶斯叠加公开底座仍 **0.526**。第五投票者与 15–30 的换首上限仍 **0.531**，有前向谱覆盖的列表强行换首降至 **0.527**。保留 v90/v91 与核心跨式算子，结束旧整链变体和重复回放。 [正式回执](../data/references/075-wave4-public0526-runs-2026-12-06.json) · [自研 0.520](../data/references/075-sovereign-wave3-submissions-2026-12-03.json) |

## 早期结论索引

- **生产保护**。B3 后置物理合流公榜 **0.481**，强谱库首位被覆盖，预测候选膨胀并触发超时。严格 timsTOF 门控为 **0.511**，原版 **0.514**。固定强命中与前向推理预算。旧 Mega-v90 整链入口可从 `pre-cleanup-2026-12-10-mega-v90` 恢复。 [B3](../data/references/075-mega-v90-formal-submission-2026-12-02.json) · [门控](../data/references/075-exp355-timstof-terminal-formal-2026-12-01.json)
- **候选与质量**。原 v90 裸扫 35.5 万深池候选，极值挤占原首位，MB110 的 52 道漏题无一从百名外救回。E18057 真值通常已在质量窗，瓶颈在综合排序。 [深池](../data/references/075-scorer-v90-deep-c34-rescue-2026-12-01.json) · [非质子归因](../data/references/075-e18057-native-retrieval-gap-v2-2026-11-30.json)
- **传统物理与外部表示**。固定碎片、失水适配、跨仪器配对和 MIST 旧权重未通过等预算或错谱对照。UltraMS 全量重排使 E180121 从 **0.76152** 降到 **0.14664**，JESTR 补位未超过移峰。 [固定碎裂](../data/references/075-native-fragment-chain-2026-12-01.json) · [失水](../data/references/075-native-dehydration-fixed-rank-2026-11-29.json) · [UltraMS](../data/references/075-ultrams-e180121-open-transfer-2026-11-29.json)
- **公开谱嵌入**。原 GeMS/MoNA DreaMS 加 Enveda 指纹头，在 110 道弱谱库题的 PubChem 分支比原生指纹低 **0.05652 MRR@25**。新版 MassSpecGym 权重已查到发布哈希，GeMS 预训练只用正离子谱。跨极性谱库审计在 NP234 没有对侧独占的真结构，在 E18057 上 MS2DeepScore 真谱重排也低于 C34。 [DreaMS](../data/references/075-dreams-native-fp-2026-11-28.json) · [跨极性](../data/references/075-cross-polarity-supply-2026-11-28.json) · [MS2DeepScore](../data/references/075-e18057-ms2ds-measured-analog-2026-11-29.json)
- **结构编辑与独立生成**。075c/d 公榜从 **0.492** 降到 **0.381**。既有规则、MolSMARTS、SAVI、DiffMS、FRIGID、MADGEN、MARLIN 和 WHUF 小面板没有可靠新增精确结构。保留公式与虚拟库的可复用基础程序。 [编辑可达性](../data/references/075-site-edit-v6-reachability-2026-12-01.json) · [FRIGID](../data/references/075-frigid-msg-author-smoke-2026-12-01.json) · [MADGEN](../data/references/075-madgen-msgym-retrieval-readiness-2026-12-01.json)

## 清理与恢复

- **2026-12-10** 清理 `075-frontier` 的结案脚本、两个重复阶段说明、旧 Phase 6 运行输出，以及 `artifacts/075-frontier` 的旧 Class1 回放与 WHUF 四样本临时文件。保留现役 068a、Wave-60/63 的精确提交副本、仍需的共用模块及 `data/raw/`、`data/references/`。退役源码和原长进度保存在提交 `96af3de`（`pre-cleanup-2026-12-10-retired-075`）。
- 本批清理 655 个前沿工作树文件，以及 `/private/tmp` 的 244 项已结案实验包和旧公开对照副本。忽略的缓存、旧 notebook 产物、WHUF 临时标签及 `/private/tmp` 文件没有纳入标签。可重取产物按回执的精确 Kaggle 版本下载。正式评分和只读观察脚本继续保留。
- Wave-86 与 Wave-88 的核分脚本可从 `pre-cleanup-2026-12-10-wave86-wave88` 恢复。已归档指标和封存哈希。两项私有 Kaggle 精确版本保留完整预测，`/private/tmp` 的作业包和下载副本已清理。
- Wave-91 v1 缺少指纹校验所需的 `sha256` 导入，已由 v2 接续。临时 v1 打包副本和 Wave-90 的重复生成文件已清理。Wave-90 仍保留构建源码及 Kaggle 输出回执。 [Wave-91 v1](https://www.kaggle.com/code/zhuating/enveda-075-wave91-negative-scaffold-fusion/versions/1) · [Wave-90](../data/references/075-wave90-negative-scaffold-panel-2026-12-10.json)
- Wave-93 深池支持、Wave-100 GNPS 扩展与 Wave-102 仪器改码的三个退役入口可从 `pre-cleanup-2026-12-10-wave93-wave100-wave102` 恢复。仍用到的封存哈希归并到 Wave-91 构建器。三个入口和六个本机打包文件共清理 126 KiB。临时打包文件可按上表回执从精确 Kaggle 版本重取。
- 查恢复点用 `git rev-parse pre-cleanup-2026-12-10-retired-075^{commit}`，取回源码用 `git restore --source=pre-cleanup-2026-12-10-retired-075 -- <路径>`。更早的恢复点见 `git tag -l 'pre-cleanup-*'`，其中 B3、Site 3 和严格 timsTOF 门控分别对应 `pre-cleanup-2026-12-02-b3-physslot`、`pre-cleanup-2026-12-01-site3-deep-c34-v90`、`pre-cleanup-2026-12-01-timstof-gate`。
