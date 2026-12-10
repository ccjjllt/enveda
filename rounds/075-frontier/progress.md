# 075 当前研究

2026-12-10（北京时间）。比赛以结构 **MRR@25** 计分。队内公榜最高 **0.531**（`59518380`，`sanpier` v1），自研组合最高 **0.520**（`59282672`），仓库保留基线 **0.492**。最近核对榜首 **0.578**。 [公榜](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) · [历史提交](../../data/references/075-wave4-public0526-runs-2026-12-06.json)

## 正式评分

| 版本 | 编号 | 最新确认状态 |
| --- | --- | --- |
| Wave-60 v1，同式正收益重排 | `59627478` | `PENDING`，无公榜分数。 [回执](../../data/references/075-wave60-0531-forward-listwise-submission-2026-12-10.json) |
| Wave-63 v1，Wave-60 加纯负离子合流 | `59627643` | `PENDING`，无公榜分数。 [回执](../../data/references/075-wave63-0531-polarity-combined-submission-2026-12-10.json) |

12 月 10 日 **08:49** 和 **08:55** 接受上述提交，当天还余 **3** 次。两个精确版本在 Kaggle 断网 T4 完成可见回放，400 行 ID、候选数和哈希均通过核对。可见占位谱的 12 道有效分子都触发保护。Kaggle 的隐藏集结果另记；提交版本可从作业读回，本机精确副本在 `artifacts/075-frontier/active/`。 [Wave-60 Notebook](https://www.kaggle.com/code/qingyu1232/enveda-075-wave60-0531-forward-listwise) · [Wave-63 Notebook](https://www.kaggle.com/code/qingyu1232/enveda-075-wave63-0531-polarity-combined)

## 继续保留

- **同式前五重排**。Wave-59 在 217 道按规范结构和骨架隔离的 Enveda 题上，14 次正收益换首修正 9 道、误降 0 道，MRR@25 **+0.02074**（95% 区间 `[+0.00721,+0.03604]`）。真谱相对匹配错谱 **+0.01152**，区间下界为零。MassBank 和 Pluskal 的正收益规则均未触发。Wave-73 隔离回放已确认 Wave-60 能写回预期交换。 [核分](../../data/references/075-wave59-forward-listwise-utility-2026-12-10.json) · [写回](../../data/references/075-wave73-0531-forward-writeback-2026-12-10.json) · [提交入口](sovereign_v92/build_0531_forward_utility_notebook.py)
- **纯负离子合流**。Wave-26 在 47 道 MassBank 纯负离子题的冻结 C34 前五上 **+0.02837**，11 次换首修正 4 道、误降 2 道，区间跨零。Wave-63 保留谱库、Apex、C2 和前向谱保护；整链外部面板没有足量同类题，正式效果由与 Wave-60 的对照实测。 [核分](../../data/references/075-wave26-negative-rrf-guard-2026-12-10.json) · [组合入口](sovereign_v92/build_0531_polarity_combined_notebook.py)
- **有约束的补召回**。全量 PubChem 等预算试验新增 7 道真结构进入前 25，第 5 位实际补回 2 道，MRR@25 **+0.00124**，收益集中在 E18096。E18057 的 56 道漏题中有 50 道真值已在 ±10 ppm 窗，48 道排在百位以后。保留全库索引、FIDDLE 公式核分和结构编辑基础模块。 [PubChem](../../data/references/075-wave79-pubchem-delta-blind-rank-2026-12-10.json) · [非质子谱归因](../../data/references/075-e18057-native-retrieval-gap-v2-2026-11-30.json) · [盲排入口](sovereign_v92/build_pubchem_delta_blind_rank_cpu.py)
- **可复用底层模型与数据**。保留 v90/v91 的可训练打分器、三源 Analog v2、虚拟天然产物生成、公开 ICEBERG 2.1 权重桥接，以及外部谱和结构留出构建。Analog v2 在 471 道同预算盲测中前 25 召回 **38→40**；独立参考库的提升单列。 [v90](../../data/references/075-scorer-v90-benchmark-2026-12-01.json) · [Analog v2](../../data/references/075-analog-v2-multilib-eval-2026-12-02.json) · [谱库](../../data/references/075-harmonized-msg-peaks-2026-11-30.json)

## 评估口径

结构泛化按规范身份与通用骨架整组留出，谱库增量另隔离采集来源与近复制。候选池、实际换位预算和错谱对照一起比较，先封存预测再绑定真值。公开 notebook 名称中的数字以正式提交回执为准。旧公开权重与中间文件在最终提交时需能用允许的数据和原生成代码重建。 [主办方答复](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762314)

Wave-87 的 Kaggle CPU 核查确认 scorer-v2 与公开训练作业 V80 的 `final_model.pt` 逐字节相同，训练配置仅有路径差异。ICEBERG 和 GLACIER 封装分别有 **91** 和 **264** 份张量存储与 MassSpecGym 作者发布包完全匹配。 [来源回执](../../data/references/075-wave87-base-asset-audit-2026-12-10.json)

[结案归档与恢复](../../archive/research-archive.md) · [Kaggle 操作](../../ops/remote-workflow.md)
