# 075 当前研究

更新于 2026-12-12（北京时间）。比赛以结构 **MRR@25** 计分。本队已确认公榜 **0.531**（`59518380`，Sanpier v1），自研组合最高 **0.520**，仓库基线 **0.492**。最高已核实公开方案为 Cosmorin Iter17 KEEP1（**0.532**，`59614013`；同榜第 1 名 `0.591`）。Cosmorin `0.532` 复现提交（`59748237`）与 `Wave-172`（`59753579`）正在 Kaggle 队列重跑。 [正式历史](../../data/references/075-wave4-public0526-runs-2026-12-06.json) · [公开方案核查](../../data/references/075-public-dec10-top-notebook-source-2026-12-10.json)

## 优先验证

| 候选 | 目前证据 |
| --- | --- |
| Wave-180（`0.532 + e160-tail + FIORA-OS KEEP1`） | 已在 `Wave-151` 与盲测 `Wave-157` 核验：`e160-tail + FIORA-OS v1.0.0 KEEP1 (alpha=0.6, lib_max<0.825)` 在 `Wave-151` 为 **0.62882→0.64835（+0.01953）**，盲测 `Wave-157` 为 **0.48493→0.50380（+0.01888，mb110 +0.00993、pluskal64 +0.03426，0 Rank-1 丢失）**；`ICE+GL+FIORA` 换首在盲测集退步 **−0.00555**（1 修正 / 2 丢失），按门控保持严格 `KEEP1=True`。已构建并推送至 Kaggle GPU（`qingyu1232/enveda-075-w180-0532-e160tail-fiora`），待离线提交。 [构建入口](frontier_train/build_w180_0532_e160tail_fiora.py) · [盲测报告](../../data/references/075-wave179-e160tail-fiora-blind-w157-2026-12-12.json) |
| 自研训练 `w174` / `w175`（Phase 3 底座） | 基于零泄漏分片 `Wave-170`（全部 6 项泄漏断言 `0`），已在 Kaggle GPU（`zhuating`）启动训练 `SpecGraphX-AllAdduct`（`w174`，6 epochs / 600k 谱，全 11 加合物）与 `FIORA-CASMI26-FT`（`w175`，5 epochs / 250k 谱，`patch_edge_module` + 负离子模式支持）。 [分片脚本](frontier_train/build_leakfree_shards_cpu.py) · [SpecGraphX 训练](frontier_train/train_specgraphx_alladduct.py) · [FIORA 微调](frontier_train/train_fiora_domain_adapt.py) |
| 候选广池与截断诊断 | `eval_391` 的 86 道漏题中 `e004_pubchem` 含 16 道；使用零样本 FIORA-OS 对 19,950 广池候选重打分并执行 `T1_lock15_margin0.5` 在 `Wave-157` 盲测救回 4 道进前 25（`+0.00061`），但在 `Wave-151` 为 `+0.00000`。解析 `FROZEN_B64` 确认 PubChem `pc_runner.py` 硬截断 `K=25`、Engine-1 截断 `TOPN=60→25`。 [广池重排](../../data/references/075-wave179-widepool-fiora-rescue-2026-12-12.json) · [瓶颈诊断](../../data/references/075-wave181-recall-bottleneck-diagnosis-2026-12-12.json) |
| Wave-159 同式换首＋锁首尾排 | 217 道同底座留出 **0.62882→0.65785 MRR@25**（**+0.02902**，95% 区间 `[+0.01377,+0.04668]`）。15 次换首修正 7 道、误降 0 道。 [留出核分](../../data/references/075-wave158-public0531-e160-joint-replay-2026-12-11.json) · [预检回执](../../data/references/075-wave159-public0531-joint-smoke-2026-12-12.json) |
| Wave-164 再加跨分子式换首 | 同组留出 **0.67013**（底座差值 **+0.04131**，95% 区间 `[+0.02328,+0.06206]`）。共 22 次换首修正 12 道、误降 0 道，新增跨式收益来自 E180121。 [部署回放](../../data/references/075-wave163-public0531-extended-replay-2026-12-11.json) · [构建入口](sovereign_v92/build_0531_e160_notebook.py) |
| Wave-157 独立谱源 | MassBank 110 与 Pluskal 64，共 298 条谱、158 个通用骨架。匿名输入、同底座回放和 `Wave-163` / `Wave-179` 外部盲测已完成。 [输入](../../data/references/075-wave156-public0531-held-external-input-2026-12-11.json) · [GPU 回放](https://www.kaggle.com/code/zhuating/enveda-075-wave157-0531-external-replay/versions/1) |

## 可复用结论

- **首位与尾排**。锁首采用 e160 后排顺序 **+0.01213**，双模型同式换首 **+0.01997**。换首预算从 15 扩到 24 多 **0.00461**，增加 1 道误降，收益集中在一个分组。 [消融](../../data/references/075-wave154-public0531-e160-regrade-2026-12-11.json) · [预算对照](../../data/references/075-wave160-public0531-swap-budget-2026-12-11.json)
- **候选召回**。实际 0.531 流水线的 29 道漏题中，旧候选库包含 4 道真结构。PubChem 首选补到第 10 位净增 **0.00092**。全质量窗实谱碎片与近邻合流把短名单前 25 召回从 5 道增至 11 道，固定补位只救回 1 道。 [实际候选](../../data/references/075-wave162-public0531-reservoir-2026-12-11.json) · [全窗碎片](../../data/references/075-wave146-full-window-fragments-2026-12-11.json) · [v90 检索训练](../../data/references/075-wave148-listwise-wide-training-2026-12-11.json)
- **原生加合物**。大参考谱库在 281 道留出 **+0.01246**，在独立 RIKEN 钠谱 64 道上直接重排 **−0.01328**。两次采集支持同一换首时修正 2 道、误降 0 道。 [留出](../../data/references/075-wave137-reference-scaling-2026-12-10.json) · [RIKEN](../../data/references/075-wave141-riken-native-2026-12-10.json)
- **基础模块**。保留 v90/v91 打分器、Analog v2、虚拟天然产物、FIDDLE 核分、结构编辑基础与独立谱源构建。 [v90](../../data/references/075-scorer-v90-benchmark-2026-12-01.json) · [Analog v2](../../data/references/075-analog-v2-multilib-eval-2026-12-02.json)

验证按规范结构与骨架隔离参考库，另查采集来源和近复制。公开预训练权重沿用原发布版本。可见占位回放验证执行和输出，正式成绩以 Kaggle 回执为准。 [输入审计](../../data/references/075-wave150-public0531-held-input-2026-12-11.json) · [模型来源](../../data/references/075-wave87-base-asset-audit-2026-12-10.json) · [结案归档](../../archive/research-archive.md) · [远端操作](../../ops/remote-workflow.md)
