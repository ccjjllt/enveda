# PC 原榜资格锁的独立盲测

原验证队列 NP60、MB110 和 E18057 已用于提出资格锁。MassBank March 的 MB101 共 101 个可用结构，均来自已用过的 Eawag。Enveda E180121 与 E18057 共用 Enveda 180 实测源。二者缺少 v80 的 NPX、E180X 和 VT 中间记录。2026 独立分离物有真实 v80 记录的只有两题。

## 冻结的匿名输入

使用独立采集源 RIKEN FT 的实测谱。旧冻结的 619 个规范身份与开发队列的泛 Murcko 骨架去重并剔除无环后，剩 595 个身份、481 个泛骨架。用已冻结的跨源参比检索余弦在 .825 分层，确定性地抽取 64 个弱参比、16 个强参比，保留有实测 `[M+H]+` 的不同骨架。只用匿名 ID、泛骨架、极性和历史参比强度决定去留。

从 `jiyujia/enveda-075-riken-fp-uniq-freeze/1` 读取 `riken_fp_uniq_queries.parquet`，运行以下命令生成同一队列。

```bash
python3 rounds/075-frontier/source_rank_fusion/pc_guard_blind_roster.py \
  --queries /path/to/riken_fp_uniq_queries.parquet \
  --out artifacts/075-frontier/pc-guard-riken-ft-80-roster
```

实测产物有 80 个不同泛骨架和 212 张谱，匿名谱 SHA-256 为 `54ead900ec14ba7fb6836dd9d693c14ad047e73cb5c9500bd5e19ccbed87f87f`。分层来自原独立谱检索，实际 `.825` 保护用 v80 冻结候选证据重新判定。RIKEN 记录来自竞赛训练集，该面板衡量跨采集来源的资格锁迁移，发布的权重可能已经接触这些结构。

## 规范身份排重

私有 Kaggle CPU `/2` 用 RDKit `2026.03.3` 的规范互变异构体连接键及重原子组成，对照 NP60、MB110、E18057 的 227 条封存真值。冻结的 **80** 个 RIKEN 身份、**212** 张谱和 **80** 个泛骨架中，官方身份重叠和泛骨架重叠均为 **0**。原匿名文件通过 SHA-256 核对，保留 64 弱参比、16 强参比的原抽样。 [排重回执](../../../data/references/075-riken-pc-guard-identity-audit-2026-11-29.json)

## 等算力可用后补齐的阶段

1. 私有 Kaggle CPU 谱文件桥接挂载身份审计的精确版本，逐行复现冻结谱的顺序与峰表，再从同一原行取仪器、原始碰撞能、单位和基峰强度。输出仅含匿名谱、采集字段和占位表，附逐文件 SHA-256。 [桥接入口](pc_guard_acquisition_bridge.py) · [Kaggle 回执](../../../data/references/075-riken-pc-guard-acquisition-bridge-2026-11-29.json)
2. 以作者 v80 `461ac0b6c679ff7ea3c5a985f6d41102fcb2dd51cbcee956edbce5463b23db0e` 的实际阶段跑一次同一批查询。复用 `four_arm/baseline` 的参考谱拷贝筛查和 `vt_leader_guard/class1.py` 的 APEX 双源筛查思路。全部参比入口屏蔽 RIKEN 采集、重复谱与近拷贝，保留可确认独立采集的参考谱，使真实强参比保护可观测。记录参比源与每题实际 `library_max`。选择前的历史余弦不进入后续重排。用 `production_v80_guarded_npx.py` 的 `verified_v4_apex` 校验 APEX A/B 实际双源与逐题首位提升回执，不套用早期 MassBank 的整层跳过逻辑。
3. 在 VT 完成时冻结作者原榜 `stock` 和 `vt_lists.json`，并冻结 `submission_pre_apex_extlib.csv`、`submission_pre_uniq.csv`、`submission_pre_npx.csv`、`submission_pre_e180x.csv`、`submission_before_vt.csv`、真实 C41 `e004_candidate_inputs.json`、`frozen_candidate_evidence.parquet` 与 APEX、NPX、E180X、VT 的状态和 SHA-256。以第一次实际 C41 物理榜的首个可计分身份作为唯一提名。基于同批调用结果，用 `npx_vt_c41_joint.py` 的顺序构造 v4 联合榜，并逐题校验实际 VT 路由。原榜用原 `fill=[3,8]`，保护行维持原路径，符合资格的联合行使用 NPX bypass、原 E180X、VT no-fill 和原 C41 合并。
4. 盲侧只比较联合榜与「同一 PC 首个身份同时位于原榜及联合榜 2–5 位才与联合首位互换」。逐题证明候选字面集合不变，其余位置无变化。APEX 实际提升、库证据 `.825` 及以上、缺失 APEX 或库证据、阶段未执行均保护；对照静态拟合时使用的无锁互换。冻结盲结果后再用独立 CPU 真值评分，报告所有 80 题、真实保护题及实际变更题，给出 MRR@25、Top1 得失和配对骨架区间。

## 现有 v4 的影子原榜

真实 MB110 封存记录中，VT 原路由启用而 NPX bypass 跳过的六题为 `U023`、`U036`、`U039`、`U053`、`U074`、`U102`。v4 在根据 `cmp1` 路由取舍前，对所有查询运行 `vt_runner.py`，因此可直接复用每题的 VT 候选及分数。若在原 NPX 调用中同时保留 `npx_reorder` 的结果，可让这个同批原顺序使用与 v4 共用的 E180X tiers，再用 `npx_cascade.py` 的 `align_overlay` 将 VT 的 `tower_keys` 与 `tower_fz` 对齐到原顺序。位置变换无需增加模型请求。`cmp1` 优先使用实际 `pre_uniq`，缺失时各分支与同一个 `pre_apex` 分别比较。NPX、E180X、VT 的执行回执、候选集合或参考保护证据缺失时不激活资格锁。
