# 研究归档

001–067 将公榜从 **0.323** 推到 **0.488**，068a 达 **0.492**，069–074 的 kNN、ICE 和对齐方案最多持平。075 自研组合达 **0.520**，公开路线复现最高 **0.531**。以下变化量除注明外均为离线 MRR@25。 [当前研究](../rounds/075-frontier/progress.md)

## 已停止的方向

| 方向 | 代表结果与停止原因 |
| --- | --- |
| 旧同式换首、纯负离子合流与紧凑库补位（Wave-59/60/63/91/107） | Wave-59 在旧 Enveda 217 **+0.02074**，接入后的三版公榜均 **0.527**。Eawag 35 道的负离子换首只修正 1 道，宽池、裁谱、仪器改码和质量补位缺少稳定迁移。保留负离子基础库及核分。 [离线](../data/references/075-wave59-forward-listwise-utility-2026-12-10.json) · [负离子](../data/references/075-wave91-negative-scaffold-fusion-2026-12-10.json) · [正式](../data/references/075-wave107-0531-negative-mass-slot-submission-2026-12-10.json) |
| 原生谱指纹直接接入（Wave-128/130–141） | Spec2FP-v2 比实测近邻低 **0.00496**，Eawag 重排 **−0.00806**，RIKEN 钠谱大库重排 **−0.01328**。跨加合物移峰持平或下降，Wave-136 只有接入验证。保留参考谱指纹和多次采集一致性。 [接入](../data/references/075-wave136-public0531-native-fingerprint-2026-12-10.json) · [钠谱](../data/references/075-wave141-riken-native-2026-12-10.json) · [跨加合物](../data/references/075-wave138-paired-adduct-2026-12-10.json) |
| 宽池补位与多路融合（Wave-8–16/54/79/86/142–149/162） | 局部碎片复排让漏题进入前五从 2 道增到 5 道，MassBank 59 道漏题仅补回 1 道，12 道配对题实谱与错谱同分。停止原固定补位及盲目加深，保留全库索引、互补名单和回执。 [局部](../data/references/075-wave144-anchor-fragments-2026-12-11.json) · [外部](../data/references/075-wave149-external-fragment-transfer-2026-12-11.json) · [实际候选](../data/references/075-wave162-public0531-reservoir-2026-12-11.json) |
| 质量先验、同位素与早期物理尾排（Wave-94/119–123/153/155） | 281 道非质子化谱首选式命中 **165→186**，结构前 25 **109→104**。147 道 Enveda 题检出 M+1，强度换首修正与误降各 1 道。早期物理回填 **+0.00090**，区间跨零。保留公式核分和实测质量分布。 [质量](../data/references/075-wave123-formula-structure-decomposition-2026-12-10.json) · [同位素](../data/references/075-wave153-precursor-isotope-probe-2026-12-11.json) · [尾排](../data/references/075-wave155-public0531-stage-tail-2026-12-11.json) |
| 额外模型与换首门控（Wave-23/36/39–40/62–85/121–127/139） | GraphSpec 难负样本续训直接换首 **−0.17066**，匹配前向近邻的增量区间跨零，三路缓存打分 **−0.00307**。错谱分差门控误降 16 道、修正 0 道，**−0.05046**。 [GraphSpec](../data/references/075-wave36-graph-warm-terminal-2026-12-10.json) · [前向对照](../data/references/075-wave122-forward-neighborhood-matched-2026-12-10.json) · [错谱门控](../data/references/075-wave139-decoy-head-2026-12-10.json) |
| 外部谱库、生成与表示 | COCONUT 更新在质量窗内无新增真值，MSnLib 和 MS-DIAL 的已测新增配对无真结构。075c/d 结构编辑公榜 **0.381**，DiffMS、FRIGID、MADGEN、MARLIN 和 TTT 未可靠新增精确结构，原 DreaMS 指纹低 **0.05652**。 [外部谱](../data/references/075-wave81-msnlib-direct-coverage-2026-12-10.json) · [结构编辑](../data/references/075-site-edit-v6-reachability-2026-12-01.json) · [TTT](../data/references/075-wave84-ttt-nplib1-author-beams-2026-12-10.json) · [DreaMS](../data/references/075-dreams-native-fp-2026-11-28.json) |
| 旧生产变体与保护规则 | 全量二阶段替换公榜 **0.511/0.505**，原跨式贝叶斯持平 **0.526**，加入第五投票者仍 **0.531**。B3 覆盖高置信谱库首位并触发超时，降到 **0.481**。保留高置信首位保护与前向推理预算。 [正式回执](../data/references/075-wave4-public0526-runs-2026-12-06.json) · [B3](../data/references/075-mega-v90-formal-submission-2026-12-02.json) |

## 清理与恢复

- **2026-12-12** 已删除 10 个结案源码入口、16 个旧运行包及 `/private/tmp` 中本项目 149 项临时包、下载副本和状态回执。共 336 个文件，按磁盘占用计约 **129 MiB**。覆盖旧负离子提交链、直接指纹接入、旧宽池对照、同位素和早期尾排。现役 e160、独立谱源、候选召回入口及共用依赖继续保留。
- 结案源码与删除前归档由 `pre-cleanup-2026-12-12-frontier` 指向。用 `git rev-parse pre-cleanup-2026-12-12-frontier^{commit}` 查看恢复提交，用 `git restore --source=pre-cleanup-2026-12-12-frontier -- <路径>` 取回指定源码。忽略的生成包和临时下载未入 Git，已发布产物按回执中的精确 Kaggle 版本取回，未发布的临时副本没有恢复保证。
- **2026-12-10** 早期恢复点为提交 `96af3de`（`pre-cleanup-2026-12-10-retired-075`）。另有 `pre-cleanup-2026-12-10-mega-v90`、`pre-cleanup-2026-12-10-wave86-wave88` 和 `pre-cleanup-2026-12-10-wave93-wave100-wave102`。更完整的历史可从本轮标签之前的版本查看。 [数据入口](../data/README.md) · [远端工作流](../ops/remote-workflow.md)
