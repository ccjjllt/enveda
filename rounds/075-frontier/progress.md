# 075 当前研究

2026-12-10（北京时间）。比赛以结构 **MRR@25** 计分。队内公榜最高 **0.531**（`59518380`，`sanpier` v1），自研组合最高 **0.520**（`59282672`），仓库保留基线 **0.492**。最近核对榜首 **0.578**。 [公榜](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) · [历史提交](../../data/references/075-wave4-public0526-runs-2026-12-06.json)

已找到的最高公开方案为 `cosmorin` Iter17 KEEP1，正式公榜 **0.532**（`59614013`）。它在 0.531 上锁定首位，仅重排第 2–25 位。Wave-124 在 Kaggle T4×2 断网回放成功，400 行可见输出与作者回执哈希一致，八个模型通道通过自检。Wave-125 在公开包中未找到原始训练代码和数据清单，本队未提交该版。 [公开复现 v1](https://www.kaggle.com/code/cosmorin/casmi26-0532-repro-iter17-keep1/versions/1) · [私有回放](https://www.kaggle.com/code/zhuating/enveda-075-wave124-iter17-public-repro/versions/1) · [核查回执](../../data/references/075-public-dec10-top-notebook-source-2026-12-10.json)

## 正式评分

| 版本 | 编号 | 最新确认状态 |
| --- | --- | --- |
| Wave-60 v1，同式正收益重排 | `59627478` | **0.527**。 [回执](../../data/references/075-wave60-0531-forward-listwise-submission-2026-12-10.json) |
| Wave-63 v1，Wave-60 加纯负离子合流 | `59627643` | **0.527**。 [回执](../../data/references/075-wave63-0531-polarity-combined-submission-2026-12-10.json) |
| Wave-107 v1，Wave-63 加紧凑库第 5 位补位 | `59638885` | `PENDING`，无公榜分数。 [回执](../../data/references/075-wave107-0531-negative-mass-slot-submission-2026-12-10.json) |

三版均完成 Kaggle 断网回放，核对了 400 行 ID、候选数及哈希。可见占位谱的 12 道有效分子都触发保护。Wave-107 于 12 月 10 日 **14:25** 受理，当天还余 **2** 次提交。精确副本在 `artifacts/075-frontier/active/`。 [Wave-107 Notebook](https://www.kaggle.com/code/qingyu1232/enveda-075-wave107-0531-negative-mass-slot/versions/1) · [断网核查](../../data/references/075-wave107-0531-negative-mass-slot-2026-12-10.json)

Wave-136 在已计分的 Sanpier 0.531 v1 上单独加原生谱指纹，并记录 Apex 保护名单。Wave-135 在另一授权账号按相同哈希重建了已验证的排序器和参考谱索引。Wave-136 正在进行完整断网回放。 [Wave-136 Notebook](https://www.kaggle.com/code/zhuating/enveda-075-wave136-public0531-native-fingerprint/versions/1) · [封存回执](../../data/references/075-wave132-native-worker-replay-2026-12-10.json) · [构建入口](sovereign_v92/build_0531_native_fingerprint_notebook.py)

## 继续保留

- **同式前五重排**。Wave-59 在 217 道按规范结构和骨架隔离的 Enveda 题上，14 次正收益换首修正 9 道、误降 0 道，MRR@25 **+0.02074**（95% 区间 `[+0.00721,+0.03604]`）。真谱相对匹配错谱 **+0.01152**，区间下界为零。MassBank 和 Pluskal 的正收益规则均未触发。Wave-73 隔离回放已确认 Wave-60 能写回预期交换。 [核分](../../data/references/075-wave59-forward-listwise-utility-2026-12-10.json) · [写回](../../data/references/075-wave73-0531-forward-writeback-2026-12-10.json) · [提交入口](sovereign_v92/build_0531_forward_utility_notebook.py)
  - **重排空间**。Wave-126 在 Wave-59 换首后的 Enveda 217 上，锁首理论增益 **+0.02447**，其中第 6–25 位贡献 **+0.00342**；同式前五换首理论上限 **+0.11321**。Enveda 有 29 道、两外部面板有 59 道真结构缺失于前 25。Wave-127 的三路缓存模型未产生额外净增。 [上限核分](../../data/references/075-wave126-keep1-rank-budget-2026-12-10.json) · [训练对照](../../data/references/075-wave127-tail-utility-2026-12-10.json)
- **纯负离子合流**。Wave-26 在 47 道 MassBank 纯负离子题的冻结 C34 前五上 **+0.02837**，11 次换首修正 4 道、误降 2 道，区间跨零。Wave-63 保留谱库、Apex、C2 和前向谱保护；整链外部面板没有足量同类题，正式效果由与 Wave-60 的对照实测。 [核分](../../data/references/075-wave26-negative-rrf-guard-2026-12-10.json) · [组合入口](sovereign_v92/build_0531_polarity_combined_notebook.py)
  - **Wave-91 独立核分**。35 道纯负离子题来自 Eawag，通用骨架各不相同。前五换首 **+0.01905 MRR@25**，修正 1 道、误降 0 道，95% 区间下界为零。宽池比前五换首 **−0.02054**，两者均命中 4 道前 25。 [核分](../../data/references/075-wave91-negative-scaffold-fusion-2026-12-10.json) · [面板](../../data/references/075-wave90-negative-scaffold-panel-2026-12-10.json)
  - **Wave-98 漏题归因**。31 道 C34 前 25 漏题中，29 道真结构在完整 PubChem ±15 ppm，27 道通过候选预筛。其中 **20 道**在紧凑库，被宽池补位规则排除。其余 7 道候选都未进入融合前 25。放宽至 ±30 ppm 未新增真结构。 [核查回执](../../data/references/075-wave98-negative-recall-ceiling-2026-12-10.json)
  - **紧凑库质量补位**。原始质量下，Eawag 35 题与旧 MassBank 47 题分别补回 14 和 5 道，MRR@25 **+0.07968 / +0.02090**。施加 256 个 Enveda-180 实测残差后分别 **+0.07129 / +0.02053**，后者区间跨零。额外校准没有稳定净增。Wave-108 逐题复现 35 道名单，34 道补位均保留前四位。Wave-107 已正式提交。 [质量审计](../../data/references/075-wave104-negative-precursor-sensitivity-2026-12-10.json) · [旧面板](../../data/references/075-wave106-negative-compact-mass-transfer-2026-12-10.json) · [写回](../../data/references/075-wave108-negative-mass-slot-writeback-2026-12-10.json) · [实测误差重放](../../data/references/075-wave111-negative-empirical-mass-replay-2026-12-10.json)
  - **CIeaD 实测谱**。作者负离子 CID 文件有 11,051 条谱，其中 5,094 条唯一同名且质量兼容单去质子化。隔离后剩 8 个独立骨架、26 条谱。每骨架取一谱，质量和引用补位各补回同一道，均为 **+0.02500 MRR@25**。8 道前体记录均距理论值不足 0.008 ppm，质量误差迁移仍以 Enveda-180 重放为依据。 [面板](../../data/references/075-wave110-ciead-negative-cid-panel-2026-12-10.json) · [核分](../../data/references/075-wave113-ciead-negative-cid-transfer-2026-12-10.json)
- **ICEBERG PubChem 图谱**。访客下载通过六组正负离子样例。全式下载抽查 20 式，18 式超过单文件 48 MiB，只有 1 道题可比。单结构公开样例可返回 20 个能量档；冻结候选的批量查询因涉及对外发送 SMILES 被自动审批拒绝。 [官方图谱](https://iceberg-ms.mit.edu/) · [同池核分](../../data/references/075-wave116-iceberg-atlas-fixed-replay-2026-12-10.json) · [单结构样例](../../data/references/075-wave117-iceberg-atlas-candidate-access-2026-12-10.json)
- **有约束的补召回**。全量 PubChem 等预算试验新增 7 道真结构进入前 25，第 5 位实际补回 2 道，MRR@25 **+0.00124**，收益集中在 E18096。E18057 的 56 道漏题中有 50 道真值已在 ±10 ppm 窗，48 道排在百位以后。保留全库索引、FIDDLE 公式核分和结构编辑基础模块。 [PubChem](../../data/references/075-wave79-pubchem-delta-blind-rank-2026-12-10.json) · [非质子谱归因](../../data/references/075-e18057-native-retrieval-gap-v2-2026-11-30.json) · [盲排入口](sovereign_v92/build_pubchem_delta_blind_rank_cpu.py)
  - **补位损益**。Wave-129 复核 88 道前 25 漏题在归档候选和宽 PubChem 快照中的可达性，同时比较第 5、10、25 位的补回与挤出，以及前 25 内的跨式换首。 [核分作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave129-catalogue-rescue/versions/1)
  - **原生加合物**。Wave-123 在 281 道新留出上，校准使首位分子式命中 **165→186**，结构前 25 命中 **109→104**。Wave-128 用 762 条骨架隔离参考谱做式内重排，结构 MRR@25 **+0.00782**。227 道可配对题的实谱比错谱高 **+0.00803**（95% 区间 `[+0.00059,+0.01694]`）。 [分层核分](../../data/references/075-wave123-formula-structure-decomposition-2026-12-10.json) · [实测对照](../../data/references/075-wave128-native-fingerprint-2026-12-10.json)
  - **实测谱迁移与接入**。Wave-132 逐题复现 331 道封存排序结果，并在 Wave-107 可见输出中保护 12 道强命中。Wave-131 v4 保留 Eawag 的一题空候选为零分。Wave-133 在 150 道同预算题上补回 6 道，错谱补回 5 道，净差区间跨零，暂缓补位。 [Eawag 迁移](https://www.kaggle.com/code/zhuating/enveda-075-wave131-eawag-fingerprint-transfer/versions/4) · [接入回执](../../data/references/075-wave132-native-worker-replay-2026-12-10.json) · [补召回核分](../../data/references/075-wave133-reference-recall-2026-12-10.json)
- **可复用底层模型与数据**。保留 v90/v91 的可训练打分器、三源 Analog v2、虚拟天然产物生成、公开 ICEBERG 2.1 权重桥接，以及外部谱和结构留出构建。Analog v2 在 471 道同预算盲测中前 25 召回 **38→40**；独立参考库的提升单列。 [v90](../../data/references/075-scorer-v90-benchmark-2026-12-01.json) · [Analog v2](../../data/references/075-analog-v2-multilib-eval-2026-12-02.json) · [谱库](../../data/references/075-harmonized-msg-peaks-2026-11-30.json)

## 评估口径

结构泛化按规范身份与通用骨架整组留出，谱库增量另隔离采集来源与近复制。候选池、实际换位预算和错谱对照一起比较，先封存预测再绑定真值。公开 notebook 名称中的数字以正式提交回执为准。旧公开权重与中间文件在最终提交时需能用允许的数据和原生成代码重建。 [主办方答复](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762314)

Wave-87 的 Kaggle CPU 核查确认 scorer-v2 与公开训练作业 V80 的 `final_model.pt` 逐字节相同，训练配置仅有路径差异。ICEBERG 和 GLACIER 封装分别有 **91** 和 **264** 份张量存储与 MassSpecGym 作者发布包完全匹配。 [来源回执](../../data/references/075-wave87-base-asset-audit-2026-12-10.json)

复核公开 EDA 的 32 个推理单元。解包后 28 个语法树一致，其余为绘图、Apex 审计 ID、P5 临时文件路径和同哈希 analog 权重的加载方式。 [公开代码核查](../../data/references/075-public-dec10-top-notebook-source-2026-12-10.json)

[结案归档与恢复](../../archive/research-archive.md) · [Kaggle 操作](../../ops/remote-workflow.md)
