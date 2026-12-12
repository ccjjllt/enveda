# 075 当前研究

更新于 2026-12-12（北京时间）。比赛以结构 **MRR@25** 计分。本队已确认公榜 **0.531**（`59518380`，Sanpier v1），自研组合最高 **0.520**，仓库基线 **0.492**。最高已核实公开方案为 Cosmorin Iter17 KEEP1（**0.532**，`59614013`）。其断网可见输出已对齐，原权重训练源码和数据清单仍待核实。 [正式历史](../../data/references/075-wave4-public0526-runs-2026-12-06.json) · [公开方案核查](../../data/references/075-public-dec10-top-notebook-source-2026-12-10.json)

## 优先验证

| 候选 | 目前证据 |
| --- | --- |
| Wave-159 同式换首＋锁首尾排 | 217 道同底座留出 **0.62882→0.65785 MRR@25**（**+0.02902**，95% 区间 `[+0.01377,+0.04668]`）。15 次换首修正 7 道、误降 0 道。断网预检的 400 行 ID、候选数和哈希已核对，正式分数待验证。 [留出核分](../../data/references/075-wave158-public0531-e160-joint-replay-2026-12-11.json) · [预检回执](../../data/references/075-wave159-public0531-joint-smoke-2026-12-12.json) |
| Wave-164 再加跨分子式换首 | 同组留出 **0.67013**（底座差值 **+0.04131**，95% 区间 `[+0.02328,+0.06206]`）。共 22 次换首修正 12 道、误降 0 道，新增跨式收益来自 E180121。预检包已构建。 [部署回放](../../data/references/075-wave163-public0531-extended-replay-2026-12-11.json) · [构建入口](sovereign_v92/build_0531_e160_notebook.py) |
| Wave-157 独立谱源 | MassBank 110 与 Pluskal 64，共 298 条谱、158 个通用骨架。匿名输入和同底座 GPU 回放完成，策略迁移待核分。 [输入](../../data/references/075-wave156-public0531-held-external-input-2026-12-11.json) · [GPU 回放](https://www.kaggle.com/code/zhuating/enveda-075-wave157-0531-external-replay/versions/1) |

## 可复用结论

- **首位与尾排**。锁首采用 e160 后排顺序 **+0.01213**，双模型同式换首 **+0.01997**。换首预算从 15 扩到 24 多 **0.00461**，增加 1 道误降，收益集中在一个分组。 [消融](../../data/references/075-wave154-public0531-e160-regrade-2026-12-11.json) · [预算对照](../../data/references/075-wave160-public0531-swap-budget-2026-12-11.json)
- **候选召回**。实际 0.531 流水线的 29 道漏题中，旧候选库包含 4 道真结构。PubChem 首选补到第 10 位净增 **0.00092**。全质量窗实谱碎片与近邻合流把短名单前 25 召回从 5 道增至 11 道，固定补位只救回 1 道。 [实际候选](../../data/references/075-wave162-public0531-reservoir-2026-12-11.json) · [全窗碎片](../../data/references/075-wave146-full-window-fragments-2026-12-11.json) · [v90 检索训练](../../data/references/075-wave148-listwise-wide-training-2026-12-11.json)
- **原生加合物**。大参考谱库在 281 道留出 **+0.01246**，在独立 RIKEN 钠谱 64 道上直接重排 **−0.01328**。两次采集支持同一换首时修正 2 道、误降 0 道。 [留出](../../data/references/075-wave137-reference-scaling-2026-12-10.json) · [RIKEN](../../data/references/075-wave141-riken-native-2026-12-10.json)
- **基础模块**。保留 v90/v91 打分器、Analog v2、虚拟天然产物、FIDDLE 核分、结构编辑基础与独立谱源构建。 [v90](../../data/references/075-scorer-v90-benchmark-2026-12-01.json) · [Analog v2](../../data/references/075-analog-v2-multilib-eval-2026-12-02.json)

验证按规范结构与骨架隔离参考库，另查采集来源和近复制。公开预训练权重沿用原发布版本。可见占位回放验证执行和输出，正式成绩以 Kaggle 回执为准。 [输入审计](../../data/references/075-wave150-public0531-held-input-2026-12-11.json) · [模型来源](../../data/references/075-wave87-base-asset-audit-2026-12-10.json) · [结案归档](../../archive/research-archive.md) · [远端操作](../../ops/remote-workflow.md)
