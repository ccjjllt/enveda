# 研究归档

001–067 将公榜从 **0.323** 推至 **0.488**。068a 达到 **0.492**，069–074 的 kNN、ICE 和对齐方案最多持平。075 自研 `C1e` 达到 **0.520**，复现公开路线依次达到 **0.526、0.527、0.531**。当前提交及离线主线见 [研究进度](../rounds/075-frontier/progress.md)。下表的变化量均为离线 MRR@25，公榜单独标明。

## 12 月 10 日结案

| 方向 | 代表结果与放弃原因 |
| --- | --- |
| 多谱仲裁、候选近邻与残差排序（Wave-8–12、35） | 公开多谱仲裁原版公榜 **0.456**。Enveda 的双条件投票加碎片 **+0.00461**，两个分组方向相反；近邻实谱和残差指纹未迁移。391 道留出题均没有超过六条合格谱，无法验证扩展谱数。 [多谱](../data/references/075-wave8-e217-paired-scan-fragment-cpu-2026-12-09.json) · [正式对照](../data/references/075-wave8-public-e1-control-2026-12-10.json) |
| 深池补位与原 C34 加深（Wave-13、16、19、28–29、38、44、48、52、54） | 等预算碎片第 5 位插入在 Enveda 217 仅 **+0.00024**，外部面板 **+0.00914**。提高分子式、采集条件保留位及重排原 C34 深名单有个别短名单增益，最终前 25 零新增。保留冻结强底座与归因方法供后续补召回验证。 [等预算](../data/references/075-wave16-deep-fragment-budget-cpu-2026-12-09.json) · [采集条件](../data/references/075-wave54-c34-scan-reserve-2026-12-10.json) |
| PubChem 联合补位（Wave-86） | 217 道骨架隔离留出中，保护首位的联合补位离线 **+0.00154**，相对同一批题固定第 5 位仅 **+0.00061**（95% 区间跨零）。允许首位的实谱动作完全相同，补回 1 道、误降 1 道。停止联合补位，保留 Wave-79 的公开候选索引和等预算结论。 [核分](../data/references/075-wave86-pubchem-joint-insertion-2026-12-10.json) |
| GraphSpec 和同式难负样本续训（Wave-23、36、39–40） | 续训后在冻结 Enveda 217 上直接换首 **−0.17066**，与 v90 同向仍 **−0.04025**。和两个前向模型联合也没有可靠净增。内部训练留出改善未迁移至实际候选。 [独立核分](../data/references/075-wave36-graph-warm-terminal-2026-12-10.json) |
| 目录更新、谱库扩展与外部离子（Wave-17、24、27、30、41、53、64、77–81、88） | COCONUT 新版实测质量窗无新增真值。MSnLib 作者原始谱的 **2,971** 个候选与查询配对中真结构覆盖为 **0**；FragHub2 合并表缺少可核验的单次采集来源。MS-DIAL 在质子化留出题的 **214** 个配对中真结构覆盖为 **0**。原生钠谱持平，负离子 GLACIER 微调未迁移，MassBank 整链面板无纯负离子题。纯负离子 C34＋v90 合流仍在 Wave-63 正式验证。 [COCONUT](../data/references/075-wave41-coconut-delta-grade-2026-12-10.json) · [MSnLib](../data/references/075-wave81-msnlib-direct-coverage-2026-12-10.json) · [MS-DIAL](../data/references/075-wave88-msdial-reference-delta-2026-12-10.json) |
| TTT 结构生成和似然（Wave-45–47、49、66、68、71–72、82、84） | Enveda 的已知式诊断没有补回真结构。作者公开留出集修正填充后，在同一 T4 扩大到 **50** 条 beam，24 道仍无同式候选。候选似然的配对错谱与实谱同分，停止接入。 [公开正对照](../data/references/075-wave84-ttt-nplib1-author-beams-2026-12-10.json) · [候选似然](../data/references/075-wave68-listwise-ttt-likelihood-2026-12-10.json) |
| Wave-59 之后的重排消融（Wave-62、65、67、69–70、76、83、85） | 碰撞能量、候选连续分差、首位可信度和第 2–5 位重排均未提高原模型。碎片强度响应等量换首持平，候选特有峰似然相对原模型同预算 **−0.00922**。同式重排保留 Wave-59 原模型。 [碎片响应](../data/references/075-wave83-listwise-fragment-response-2026-12-10.json) · [特有峰](../data/references/075-wave85-listwise-fragment-likelihood-2026-12-10.json) |
| 公开 0.526/0.531 的调参和旧组合同分支（Wave-1–7、Phase 6、v94–v97） | `train.parquet` 全量二阶段替换公榜 **0.511/0.505**；跨式贝叶斯叠加公开底座仍 **0.526**。第五投票者与 15–30 的换首上限仍 **0.531**，有前向谱覆盖的列表强行换首降至 **0.527**。保留 v90/v91 与核心跨式算子，结束旧整链变体和重复回放。 [正式回执](../data/references/075-wave4-public0526-runs-2026-12-06.json) · [自研 0.520](../data/references/075-sovereign-wave3-submissions-2026-12-03.json) |

## 早期结论索引

- **生产保护**。B3 后置物理合流公榜 **0.481**，强谱库首位被覆盖，预测候选膨胀并触发超时。严格 timsTOF 门控为 **0.511**，原版 **0.514**。固定强命中与前向推理预算。 [B3](../data/references/075-mega-v90-formal-submission-2026-12-02.json) · [门控](../data/references/075-exp355-timstof-terminal-formal-2026-12-01.json)
- **候选与质量**。原 v90 裸扫 35.5 万深池候选，极值挤占原首位，MB110 的 52 道漏题无一从百名外救回。E18057 真值通常已在质量窗，瓶颈在综合排序。 [深池](../data/references/075-scorer-v90-deep-c34-rescue-2026-12-01.json) · [非质子归因](../data/references/075-e18057-native-retrieval-gap-v2-2026-11-30.json)
- **传统物理与外部表示**。固定碎片、失水适配、跨仪器配对和 MIST 旧权重未通过等预算或错谱对照。UltraMS 全量重排使 E180121 从 **0.76152** 降到 **0.14664**，JESTR 补位未超过移峰。 [固定碎裂](../data/references/075-native-fragment-chain-2026-12-01.json) · [失水](../data/references/075-native-dehydration-fixed-rank-2026-11-29.json) · [UltraMS](../data/references/075-ultrams-e180121-open-transfer-2026-11-29.json)
- **结构编辑与独立生成**。075c/d 公榜从 **0.492** 降到 **0.381**。既有规则、MolSMARTS、SAVI、DiffMS、FRIGID、MADGEN、MARLIN 和 WHUF 小面板没有可靠新增精确结构。保留公式与虚拟库的可复用基础程序。 [编辑可达性](../data/references/075-site-edit-v6-reachability-2026-12-01.json) · [FRIGID](../data/references/075-frigid-msg-author-smoke-2026-12-01.json) · [MADGEN](../data/references/075-madgen-msgym-retrieval-readiness-2026-12-01.json)

## 清理与恢复

- **2026-12-10** 清理 `075-frontier` 的结案脚本、两个重复阶段说明、旧 Phase 6 运行输出，以及 `artifacts/075-frontier` 的旧 Class1 回放与 WHUF 四样本临时文件。保留现役 068a、Wave-60/63 的精确提交副本、仍需的共用模块及 `data/raw/`、`data/references/`。退役源码和原长进度保存在提交 `96af3de`（`pre-cleanup-2026-12-10-retired-075`）。
- 本批清理 655 个前沿工作树文件，以及 `/private/tmp` 的 244 项已结案实验包和旧公开对照副本。忽略的缓存、旧 notebook 产物、WHUF 临时标签及 `/private/tmp` 文件没有纳入标签。可重取产物按回执的精确 Kaggle 版本下载。正式评分和只读观察脚本继续保留。
- Wave-86 与 Wave-88 的核分脚本可从 `pre-cleanup-2026-12-10-wave86-wave88` 恢复。已归档指标和封存哈希。两项私有 Kaggle 精确版本保留完整预测，`/private/tmp` 的作业包和下载副本已清理。
- 查恢复点用 `git rev-parse pre-cleanup-2026-12-10-retired-075^{commit}`，取回源码用 `git restore --source=pre-cleanup-2026-12-10-retired-075 -- <路径>`。更早的恢复点见 `git tag -l 'pre-cleanup-*'`，其中 B3、Site 3 和严格 timsTOF 门控分别对应 `pre-cleanup-2026-12-02-b3-physslot`、`pre-cleanup-2026-12-01-site3-deep-c34-v90`、`pre-cleanup-2026-12-01-timstof-gate`。
