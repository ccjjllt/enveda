# 075 当前研究

2026-12-10（北京时间）更新。比赛指标为 **MRR@25**。

## 正式成绩与可复现版本

- **当前队内公榜最好 `0.531`**（如 `59518380`，`sanpier` v1）。075 自研组合最高 `0.520`（`59282672`、`59274738`），仓库基线 068a 为 `0.492`（`58412029`）。12 月 10 日 06:33（北京时间）核对榜首 `0.578`，两队同分，差距 `0.047`。 [Kaggle 公榜](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) · [Wave-4 至 Wave-7 回执](../../data/references/075-wave4-public0526-runs-2026-12-06.json)

### Wave-8 · 多谱证据与图模型

- 公开的多谱仲裁原版 `swx7ppj/casmi26-e1-multispectrum-adjudication-541` v1 按发布内容提交，`59605034` 正式公榜 **0.456**，较 `sanpier` v1 低 **0.075**。可见提交日志为 12 道有效分子、零换首。公开标题保留为版本标识，以正式回执记录结果。 [公开原版](https://www.kaggle.com/code/swx7ppj/casmi26-e1-multispectrum-adjudication-541) · [正式评分回执](../../data/references/075-wave8-public-e1-control-2026-12-10.json)
- 私有 0.531 多谱变体 v1 已推送到 `qingyu1232` T4。保留 C2 已换首和有强谱库、ICEBERG 或 GLACIER 支持的列表，只在两个同式候选有至少两组非重叠采集条件一致支持时交换。对照和逐谱分差随运行输出。 [Notebook](https://www.kaggle.com/code/qingyu1232/enveda-075-wave8-0531-paired-scans) · [打包入口](sovereign_v92/build_paired_scan_notebook.py)
- 多谱变体 v1 的可见回放已完成。12 题均读到冻结候选和外部候选逐谱缓存，8 个同式首二候选均被强谱库保护，提交文件哈希前后一致。已核验 400 个唯一分子 ID，每题 1–25 个候选。北京 12 月 9 日 08:00 起的五次正式名额已用完，下一窗口为 12 月 10 日 08:00。 [回放回执](../../data/references/075-wave8-paired-scans-visible-2026-12-09.json) · [提交记录](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions)
- E217 CPU v3 已核分（213 秒）。在 E180121/E18096 冻结候选上，合并谱、分条件投票和单独碎片证据分别变化 `−0.04378`、`−0.00691`、`−0.02535`。分条件投票加碎片确认取得 **`+0.00461`**（6 个首位修正、4 个破坏，骨架分组 95% 区间 `[−0.00966,+0.01923]`，近质量同加合物错谱 `−0.02074`）。两个面板方向相反（E180121 `−0.00826`，E18096 `+0.02083`）。v1 缺 RDKit，v2 权重挂载名匹配错误，v3 修复并出报告。 [Notebook](https://www.kaggle.com/code/qingyu1232/enveda-075-wave8-e217-pair-cpu) · [核分回执](../../data/references/075-wave8-e217-paired-scan-fragment-cpu-2026-12-09.json)
- 按 E217 信号增加碎片确认单独实验，保持 0.531 底座、E1 打分和顶位保护规则。v1 可见回放完成。12 题均有候选缓存，8 道同式题保留强谱库首位，零提议，输出哈希与原底座一致。这次运行只验证接入和保护规则。 [Notebook](https://www.kaggle.com/code/qingyu1232/enveda-075-wave8-0531-paired-fragments)
- GraphSpec v92 v1 已推送到 `zhuating` T4，挂载三源零泄漏预处理语料（190,547 结构、1,061,602 谱）。每个查询用 20 个难负样本，其中最多 16 个同式难负样本。预算 14 轮、每轮 350 步，训练上限 6.5 小时。图表示和候选级难负样本训练的目标是提高同式分辨率。已打包五面板独立核分，等待训练权重。 [Notebook](https://www.kaggle.com/code/zhuating/enveda-075-wave8-graphspec) · [核分入口](scorer_v92_graph/pack_eval_kaggle_v92.py) · [语料审计](../../data/references/075-v92-graph-prep-audit-2026-12-03.json) · [MSAlign](https://arxiv.org/abs/2605.19752) · [MS-AGG](https://arxiv.org/abs/2611.40614)

### Wave-9 · 同式前五与碎片偶然匹配

- 已在 `qingyu1232` Kaggle CPU 提交 E217 和独立 Pluskal64 / MB110 复验。保留冻结候选，比较仅第二名与前五同式候选上移，并比较原始碎片分数与扣除 `±0.19`、`±0.37 Da` 局部错位背景的分数。每臂沿用近前体质量同加合物错谱对照，并计入首位下移和前三到前五顺位变化的代价。 [E217](https://www.kaggle.com/code/qingyu1232/enveda-075-wave9-e217-top5) · [外部面板](https://www.kaggle.com/code/qingyu1232/enveda-075-wave9-external174-top5) · [评估入口](sovereign_v92/build_e217_paired_scan_cpu.py)
- E217 v1 核分复现第二名换首 `+0.00461`。同式放宽到前五多出 12 道可挽回真值，但实际新增 8 次换首、0 个真值升首、2 个首位误降及 3 个较低名次后移，总变化 **`−0.00230`**。质量错位校正前后四个臂的决策汇总一致。 [E217 回执](../../data/references/075-wave9-e217-top5-cpu-2026-12-09.json)
- Pluskal64 / MB110 共 174 题复验完成。第二名臂持平；前五臂 **`−0.00862`**，错位校正后 **`−0.01149`**，四个臂均无真值升首。保留 Wave-8 第二名实验作为对照，停止推进本轮前五规则到公榜。 [外部面板回执](../../data/references/075-wave9-external174-top5-cpu-2026-12-09.json)

### Wave-10 · 候选结构近邻的实谱证据

- 已推送 `zhuating` Kaggle CPU v1。复用 GraphSpec 预先隔离身份和骨架的三源谱库，在每个候选的 32 个 Morgan 近邻中用同加合物、相近碰撞能量和改性余弦找实谱支持。要求至少两个不同供体，比较第二名、同式前五、纯结构近邻及近质量错谱。E217、Pluskal64 与 MB110 共 391 题先封存打分再绑定真值。 [Notebook](https://www.kaggle.com/code/zhuating/enveda-075-wave10-candidate-reference-cpu) · [评估入口](sovereign_v92/build_candidate_reference_cpu.py) · [MS-AGG](https://arxiv.org/abs/2611.40614)
- v1 已核分（561 秒）。第二名规则在 E217 `+0.00230`、匹配错谱 `−0.00691`，在 Pluskal64 / MB110 `−0.01724`、匹配错谱 `−0.00575`。前五规则分别 `−0.01382`、`−0.04310`，外部两面板均无真值升首。纯结构前五分别 `−0.09816`、`−0.10441`。本轮规则保留为离线对照。 [核分回执](../../data/references/075-wave10-candidate-reference-cpu-2026-12-09.json)
- 原 GraphSpec T4 v1 排队超过半小时。Colab `ccjjllt0` 分配 T4 返回 503，事后核对为 0 个已分配会话。另用 `zhuating` 现有配额提交 Kaggle L4 短试验 v1，固定同一预处理语料，将难负样本数改为 28、其中同式上限 24，6 轮×275 步、训练上限 2.4 小时。两条训练均已受理排队。 [L4 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave10-graph-hard-l4)

### Wave-11 · 同分子式残差指纹

- `qingyu1232` Kaggle CPU v1 已推送，使用同一三源身份和骨架隔离语料。把碎片与中性损失编码后，训练普通岭回归，以及在每个分子式内减去谱图和 Morgan 指纹均值的岭回归。内部骨架留出确定换首分差尺度，E217 / Pluskal64 / MB110 先封存分数，再独立对照普通回归、残差回归和近质量错谱。 [Notebook](https://www.kaggle.com/code/qingyu1232/enveda-075-wave11-formula-residual-cpu) · [打包入口](sovereign_v92/build_formula_residual_cpu.py)
- 另提交一条无需重算模型的 Kaggle CPU 回放，把 0.531 的弱列表保护用于两条已经封存的第二名规则。强谱库、Apex 或有 ICE/GL 分数的列表保留原名次。历史留出面板无法重建隐藏集上的 C2 换首名单。 [Notebook](https://www.kaggle.com/code/zhuating/enveda-075-wave11-weak-rank2-audit)
- 残差模型 v1 在 157,246 个结构上训练并完成核分（403 秒）。1,600 题内部骨架留出同式检索，普通回归 **0.52866**、残差回归 **0.57209**。在真实冻结候选上，残差第二名换首分别为 E217 **−0.02535**、外部 174 题 **−0.02874**，训练目标的增益未在这两组回放中兑现。 [残差核分](../../data/references/075-wave11-formula-residual-cpu-2026-12-09.json)
- 弱列表回放 v1 完成。391 题中 **390 题有 ICE/GL 分数、1 题被强谱库保护**（按先谱库后物理的判定顺序），两条规则的保护后触发均为 0。该回放仅核对保护范围，无法估计缺物理证据时的换首收益。 [保护回执](../../data/references/075-wave11-weak-rank2-audit-2026-12-09.json)

### Wave-12 · 前向物理缺失模拟

- 已提交 Kaggle CPU v1。在 391 题的前向物理前 VTchk 候选表中，逐来源留一并剔除跨面板共骨架训练案例，用 v90、v80、x1 分差及候选来源拟合成对首位判断，对照三模型一致换首和既有错谱。保留强谱库与 Apex 保护，模拟缺少 ICE/GL 的排序，真实无覆盖查询仍需独立验证。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave12-masked-pairwise-cpu) · [评估入口](sovereign_v92/build_masked_pairwise_cpu.py)
- v1 在读取盲包前因 RDKit wheel 匹配遗漏 Python 次版本号终止，v2 修正后已重新推送。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave12-masked-pairwise-cpu)
- v2 完成。模拟缺少前向物理的 E217 上，学习式第二名换首 **+0.01843**（8 修正、0 误降，骨架 95% 区间 `[+0.00708,+0.03196]`，错谱 `+0.00230`），高于三模型一致换首 `+0.00230`。外部 174 题学习式 **−0.02586**（2 修正、11 误降），低于三模型一致 `−0.01437`。 [核分回执](../../data/references/075-wave12-masked-pairwise-cpu-2026-12-09.json)
- v1 跨来源复核把两个 Enveda 面板整组留出，并反向整组留出 Pluskal/MassBank，继续剔除跨折共骨架。新三分类模型拟合第二名正确、首位正确和真值在首二之外三种情形，以期望 MRR 换首收益取代条件胜率，保留二分类对照。 [跨来源作业](https://www.kaggle.com/code/zhuating/enveda-075-wave12-cross-source-utility-cpu)
- 跨来源 v1 完成。整组留出后，二分类在 E217 **持平**、在 Pluskal64 / MB110 **−0.04023**（2 修正、16 误降）。三分类分别为 **−0.00230** 和 **持平**。此前 E217 的正收益未通过整组来源复核，两个学习式换首规则均不进入正式提交。 [跨来源核分回执](../../data/references/075-wave12-cross-source-utility-cpu-2026-12-09.json)

### Wave-13 · 深池碎片候选进入前五

- `qingyu1232` Kaggle CPU v1 已受理。回放 Enveda 两组和 Pluskal64 / MB110 共 391 题，复用冻结 e004 候选，MB110 额外并入 C34 前 250。基线候选保留原顺序，最多在第 5 位插入一个候选。以同分子式候选经常命中的断键碎片降权，并扣除局部错位质量背景。比较无碎片、原始碎片、区分性碎片和近质量同极性错谱，匹配对照完全复用无碎片臂决定的插入题目。模型拟合和核分按整组来源和共骨架隔离，目标为净 MRR@25 与新增前五。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave13-deep-fragment-cpu) · [打包入口](sovereign_v92/build_deep_fragment_retrieval_cpu.py)
- MS-AGG 的列表内排序用于本轮组合证据。GEMS 的同式结构编辑需要好种子，历史无谱两步可达诊断在 MB110 的 52 道漏题只找到 1 道一步可达和 1 道两步可达，先提高深池召回再考虑扩大编辑。`guiwuer` 的 `kz550apex-sov` v1 源码描述的是 0.509 / 0.508 两条链，`kz535-nlrrf` v1 加了保首的分子式后验，两者标题数字均未找到正式提分回执。 [MS-AGG](https://arxiv.org/abs/2611.40614) · [GEMS](https://arxiv.org/abs/2610.23617) · [可达诊断](../../data/references/075-two-hop-diagnostic-2026-11-28.json) · [公开候选一](https://www.kaggle.com/code/guiwuer/casmi26-kz550apex-sov) · [公开候选二](https://www.kaggle.com/code/guiwuer/casmi26-kz535-nlrrf)
- v1 完成 E180121 特征后，E18096 的一个深池候选在 RDKit 生成通用骨架时触发原子价异常。v2 复用 B2 生成候选池时的结构摘要，候选去重只需结构身份，训练折隔离仍按真值骨架。四个面板并行计算，v2 已受理。两条 GraphSpec GPU 仍排队，`ccjjllt0` Colab T4 重试仍返回 503，读回 0 个已分配会话。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave13-deep-fragment-cpu)
- v2 完成（684 秒）。完整深池含 **44** 个原前 25 之外的真值，短名单保留 **24** 个。MassBank 贡献 **35→15**，三个其余面板的 **9** 个全保留。390 题有可比候选，所有规则在最小期望收益 `0.003` 下均未插入，整体持平。该门槛下无法比较碎片臂，已另作等预算核分。 [核分回执](../../data/references/075-wave13-deep-fragment-cpu-2026-12-09.json)

### Wave-14 · 负离子证据的绝对分差

- 生产 D2c 在每个分子式组内分别标准化底座分数和离子相容性。一个组恰有两个候选时，两路非零标准化分差的绝对值都相同，`0.35` 的离子权重永远无法改变该组次序。过往 MA200 的负离子 **+0.0230** 来自另一种全候选池定标，不能直接验证这个生产限制。
- `zhuating` Kaggle CPU v1 已受理。对外部 MassBank 负离子查询用公开目录按 ±15 ppm 重建候选，底座为冻结 v90 与公开目录先验。对比旧的逐组标准化、截断的离子对数概率分数和未观测加合物对照，分别测前 25 内排序和前 80 补召回。产出封存之后才读取真值，单列纯负离子与 Enveda 通用骨架未见子集。历史候选归档的文件清单读取被自动审批拒绝，本轮使用公开目录重新召回。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave14-negative-ion-odds-cpu) · [打包入口](sovereign_v92/build_negative_ion_odds_cpu.py) · [过往离子实验](../../data/references/075-multi-adduct-physics-2026-12-01.json)
- v1 核分 47 道纯负离子题。紧凑目录只覆盖 **7/47** 道，底座已把其中 6 道排在首位、7 道全排进前五。旧标准化使 1 道首位掉到第二，MRR@25 **−0.01064**。直接保留离子分差和错加合物对照均持平。4 道 Enveda 未见通用骨架全部缺少真值候选，不能据此判断该子组的排序效果。 [核分回执](../../data/references/075-wave14-negative-ion-odds-cpu-2026-12-09.json)

### Wave-15 · ICEBERG 2.1 完整 MassSpecGym 权重

- `zhuating` Kaggle CPU v1 已受理，固定作者代码 `e2fc3a9`，单独下载 `msg_all` 的作者发布包，记录文件角色、SHA-256、静态训练路径与加合物标记。此前已测的是 `msg_simulation` 已知碰撞能量子集；编码标记本身不能证明训练覆盖，也未做模型核分。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave15-iceberg-msg-all-assets) · [作者发布](https://github.com/coleygroup/ms-pred#pretrained-iceberg-21-model-weights-on-massspecgym) · [打包入口](library_support/iceberg21_msg_all_assets.py)
- v1 完成。两个 checkpoint 的静态路径都指向 `msg_all`，包含 `[M+H]+`、`[M+Na]+`、Orbitrap、QTOF 标记。`msg_all` 和 `msg_simulation` 对应文件的字节数相同、整档哈希不同。v2 已受理，读取两套公开发布包，直接比较张量存储哈希以判断是否有不同的模型参数。 [来源回执](../../data/references/075-wave15-iceberg-msg-all-assets-2026-12-09.json)
- v2 完成。两套权重的生成器 **78** 个张量存储有 **67** 个不同，强度模型 **239** 个有 **227** 个不同，按顺序和忽略顺序的比较均判为不同权重。接下来有独立模型可做原生加合物核分，当前结果仅验证发布包及参数身份。 [张量比较回执](../../data/references/075-wave15-iceberg-msg-all-tensor-comparison-2026-12-09.json)

### Wave-16 · 深池等预算复核

- `qingyu1232` Kaggle CPU v1 已受理，读取 Wave-13 封存特征并验证整组来源留出重新拟合的系数。以无碎片模型统一选取预算最高的 10%、25% 和全部可比较题，比较真实碎片、原始碎片、无碎片和近质量错谱挑出的同预算候选，分别核算插入第 3 位和第 5 位的净 MRR@25。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave16-deep-fragment-budget-cpu) · [打包入口](sovereign_v92/build_deep_fragment_budget_cpu.py)
- v1 核分（84 秒）复现两折模型系数。全预算第 5 位，区分性碎片全 391 题 **+0.00420**（骨架 95% 区间 `[+0.00124,+0.00772]`，10 道新进前五、4 道跌出），无碎片 **+0.00266**，错谱 **+0.00215**。区分性碎片分别为 Enveda 217 **+0.00024**、外部 174 **+0.00914**。第 3 位外部 **+0.01278**、Enveda **−0.00329**。第 5 位 25% 预算全体 **+0.00141**，区间跨零。正收益主要来自外部面板，正式底座需单独验证。 [等预算核分回执](../../data/references/075-wave16-deep-fragment-budget-cpu-2026-12-09.json)

### Wave-17 · ICEBERG 2.1 原生钠加合物复核

- 从 `qingyu1232` 的旧 GLACIER 作业读回并钉住盲测、核分源码。复用 RIKEN64 的 112 条原生 `[M+Na]+` 谱、原候选和库命中保护，只允许原同式第 2–5 位互调。按实测 eV 和前体预测，FTMS 明确映射为 Orbitrap，比较真实谱、`+0.073 Da` 移峰和原同仪器 10 ppm 内错谱。待结果封存后独立绑定官方 RIKEN 真值，并分开报告公开 MassSpecGym 名单未见身份和通用骨架的子集。
- Kaggle v1 接收后拒绝添加跨账号权重和 Python 环境两个输入，v1 已终止。`qingyu1232` 下的公开发布物重建作业已受理，按原哈希验证权重并测试原生钠加合物前向调用。另提交公开 MassSpecGym 1.5 结构名单下载作业，供脱离盲测的曝光审计。 [盲测作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave17-iceberg-all-riken64-na) · [环境重建](https://www.kaggle.com/code/qingyu1232/enveda-075-wave17-iceberg-msg-all-cpu-bridge) · [名单作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave17-msg-public-roster) · [打包入口](library_support/iceberg21_msg_all_sodium.py)
- 名单作业已封存 **31,602** 个公开结构，发布数据的训练分折有 **27,640** 条 `[M+Na]+` 谱。实际权重训练名单仍以公开名册作保守代理。重建 v1 在封存权重时遇到同名函数覆盖，已修复并推送 v2。 [名单回执](../../data/references/075-wave17-msg-public-roster-2026-12-10.json)
- 环境重建 v2 完成，校验权重后在 Kaggle CPU 成功调用 Orbitrap 20 eV 的原生 `[M+Na]+` 前向预测。RIKEN64 盲测 v2 已封存，51 个可比较列表中有 44 个完成真谱和移峰评分，匹配错谱覆盖 4 个。独立核分 v1 已运行。 [环境核验回执](../../data/references/075-wave17-iceberg-msg-all-cpu-bridge-2026-12-10.json) · [核分作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave17-iceberg-all-riken64-na-grade)
- 整体核分与 MassSpecGym 公开名单审计均已完成。64 题原排序、真谱和移峰的 MRR@25 均为 **0.60168**。真谱触发 3 次第 2–5 位重排，均未改变真值名次。4 道有匹配错谱的题也持平。31,602 个公开结构中未见真值身份的 8 题，以及身份和通用骨架均未见的 6 题，同样无增益。保留原钠加合物排序。 [独立核分回执](../../data/references/075-wave17-iceberg-msg-all-riken64-grade-2026-12-10.json)

### Wave-18 · 负离子 PubChem 候选扩展

- 同一 47 道 MassBank 纯负离子题，Kaggle CPU v1 已核分（700 秒）。在相同 ±15 ppm 窗口加入按文献和质量误差定额的公开 PubChem 候选，候选池真值覆盖 **7→32/47**，前 25 **7→29**，冻结 v90 底座 MRR@25 **0.13830→0.35100**。在宽池内保留离子绝对分差 **+0.00677**（95% 区间 `[−0.00649,+0.03941]`，错加合物 **−0.04415**），但前五从 22 降至 20。Enveda 未见骨架子集 4 道召回 **0→2**，离子项 **−0.01370**。后续依据宽池新增真值是否已在 0.531 底座内决定能否迁移，离子项暂留离线复核。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave18-negative-pubchem-tier-cpu) · [核分回执](../../data/references/075-wave18-negative-pubchem-tier-cpu-2026-12-10.json)

### Wave-19 · 0.531 底座深池补位回放

- Kaggle CPU v1 已受理。挂载 Wave-8 可见回放中按哈希确认的 0.531 底座输出，复用原始 e004 候选和逐谱文件，用 Wave-16 的特征、Enveda 留出折参数及第 5 位全预算比较，禁止改变前四和强谱库保护列表。实际只有 12 道完整推理的可见题，受保护案例仅用于核对打分链，原提交文件保持原哈希。 [回放作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave19-0531-deep-transfer) · [打包入口](sovereign_v92/build_0531_deep_transfer.py)
- v1 完成（66 秒）。12 道完整推理题全部跑通，按规范结构去重后每题有 **50–96** 个表外候选，短名单 **33–39**。12 道均有强谱库保护，补位 0 次，400 行底座输出哈希一致。该回放核实生产文件和打分链，尚无泛化分数。 [回放回执](../../data/references/075-wave19-0531-deep-transfer-2026-12-10.json)

### Wave-20 · 在更强的留出排序上复核深池补位

- 固定 Wave-16 的模型、候选提议、补位预算和错谱候选，在同一 391 题上用 VTchk+Exp355 与 VTchk+v90+ICE/GL 的第 25 位前列表复核。已在新列表内的候选不重复插入，另比较所有实验臂都能插入的共同题目。两账号的 v1 分别缺冻结特征或历史排序挂载，v2 在冻结碎片特征所有者下用已授权的源面板和同哈希 v90 权重重建底座，已受理。 [作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave20-deep-fragment-rebase-cpu) · [打包入口](sovereign_v92/build_deep_fragment_budget_cpu.py)
- v2 完成（816 秒）。同预算补第 5 位的全体收益在旧底座为 **+0.00420**，在 VTchk+Exp355 为 **+0.00200**，在 VTchk+v90+ICE/GL 为 **+0.00240**（95% 区间 `[+0.00014,+0.00516]`，无碎片和近质量错谱均 **+0.00086**）。最后一组的 Enveda 217 贡献 **+0.00046**（1 道进前五、3 道跌出），外部 174 贡献 **+0.00482**。保留外部补召回证据，正式提分优先验证新的同式排序和互补候选。 [核分回执](../../data/references/075-wave20-deep-fragment-rebase-2026-12-10.json)

### Wave-21 · 负离子新增真值的质量窗口

- 核对 0.531 内嵌 C34 源码，已从完整 PubChem 主库和两个补充库按 **±10 ppm** 搜索，再用指纹及文献先验截断。Wave-18 相对紧凑库的新增覆盖需要与这个已有渠道比较。Kaggle CPU v1 已受理，复用 47 题的冻结名单，单测新增真值在 **10 ppm 内**还是 **10–15 ppm**，后续再看指纹截断后的实际覆盖。 [0.531 源码](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) · [质量窗口作业](https://www.kaggle.com/code/zhuating/enveda-075-wave21-negative-pubchem-window-cpu) · [打包入口](sovereign_v92/build_negative_pubchem_window_audit.py)
- v1 完成。按 Wave-18 的实测中性质量估计，25 个新增真值和 15 个仍未召回的真值全部位于 **10 ppm 内**。25 个新增真值中，v90 已排进前 25 的有 22 个、前五有 15 个。该面板的宽池收益来自目录及截断选择，优先核对 C34 指纹短名单与 v90 短名单的互补性。 [窗口核分回执](../../data/references/075-wave21-negative-pubchem-window-2026-12-10.json)

### Wave-22 · 负离子 C34 与 v90 短名单互补

- Kaggle CPU v1 已受理。固定 0.531 所用 C34 的源码、FPNet 权重和 PubChem 主库及两个补充库，在同一 47 道纯负离子题上保留前 25 与前 100。封存 C34 与 Wave-18 v90 的候选及等长度合流后再绑定真值，统计两路独有召回、交集及前五。紧凑库候选另列，便于判断增益来自哪一路。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave22-negative-c34-complement-cpu) · [打包入口](sovereign_v92/build_negative_c34_complement_cpu.py)
- v1 使用的 Wave-14 固定哈希有一位抄错，作业在评分前停止。对照远端冻结文件与原报告核实后已修正，v2 正在运行。
- v2 完成 47 题原始 C34 搜索，核分时遇到 1 道 v90 没有短名单。复用 v2 原始输出哈希另起核分并保留该题。40 道紧凑库外题，两路交集 **17**，C34 独有 **3**，v90 独有 **5**。等长 RRF 将 C34 的首位 **13→16**、前 25 **20→24**、MRR@25 **0.38482→0.45255**。固定紧凑库前四看全体 47 题，合流后 **0.24811→0.25887**，前五 **20→23**，前 25 **27→31**，首位均为 7。4 道 Enveda 未见骨架有 2 道只被 v90 找回。本轮核分使用 C34 通道与独立紧凑库列表。 [核分作业](https://www.kaggle.com/code/zhuating/enveda-075-wave22-negative-c34-complement-grade) · [回执](../../data/references/075-wave22-negative-c34-complement-2026-12-10.json)

### Wave-23 · GraphSpec CPU 训练与独立核分

- Kaggle 两条 GPU 作业仍排队，Colab Ultra 余额 **0 CU**。Kaggle CPU v1 已运行，沿用已封存的 **190,547 结构、1,061,602 谱**三源语料及骨架切分。批量 24、每轮 220 步、最多 10 轮，每题 16 个难负样本且同式上限 12，训练最多 2.8 小时，保留续训状态。 [训练作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave23-graphspec-cpu) · [语料审计](../../data/references/075-v92-graph-prep-audit-2026-12-03.json)
- 临时脚本将在训练产出经内部留出验证的权重后，自动提交同账号的 471 题封存评估。固定候选和谱库保护，用同式前五比较冻结 v90、GraphSpec、等权融合与近质量同加合物错谱，并核对 Enveda 217。评估完成会清理脚本。 [训练入口](scorer_v92_graph/pack_train_kaggle_v92.py) · [核分入口](scorer_v92_graph/pack_stock_eval_kaggle_v92.py)
- 训练继续运行，待提交的核分包已加入同式双候选的分差消融。逐式标准化会使两个模型相反的名次意见等量抵消。新增臂用每个模型在整张冻结表的第 10–90 百分位分差定标，保留组内证据强度，同时保留原标准化和错谱对照。核分会单列第 2–5 位真值与首位同式的题数。 [核分入口](scorer_v92_graph/pack_stock_eval_kaggle_v92.py)
- CPU v1 完成（10,727 秒），训练预算用尽前完成 6 整轮及第 7 轮的 170 步，第 7 轮入选。内部跨源留出 MRR@25 **0.17023**，CPU 实测 100 题×25 候选 **12.27 秒**。同账号 471 题冻结候选核分 v1 已自动启动。 [训练回执](../../data/references/075-wave23-graphspec-cpu-training-2026-12-10.json) · [独立核分](https://www.kaggle.com/code/qingyu1232/enveda-075-wave23-graphspec-cpu-stock-eval)
- 471 题独立核分已完成（1,375 秒）。原冻结底座 **0.63204**，GraphSpec 直接重排 **0.43360**，与 v90 等权融合 **0.48385**，保留绝对分差的融合 **0.48254**。绝对分差融合仅比对应错谱高 **0.00718**，仍比底座低 **0.14950**。CPU 检查点的这些换首规则不进入正式提交。 [独立核分回执](../../data/references/075-wave23-graphspec-cpu-stock-eval-2026-12-10.json)

### Wave-24 · GLACIER 全极性权重的外部迁移

- 公开核对确认 GLACIER-PosNeg fold1 已发布权重、训练源码和 16 轮结果。作者的 350 道负离子天然产物身份留出 MRR **0.58750→0.70101**，整体复合指标 **0.62855→0.71509**。Kaggle CPU 已受理，在 47 道外部纯负离子题的固定 C34 候选上比较原版、微调版、移峰和近质量错谱，区分前五跨式与前八同式重排。 [作者作业](https://www.kaggle.com/code/hukumjailer/casmi26-glacier-posneg-fold1) · [作者回执](../../data/references/075-wave24-glacier-posneg-author-2026-12-10.json) · [独立作业](https://www.kaggle.com/code/zhuating/enveda-075-wave24-glacier-posneg-c34-cpu)
- v1 完成。前五跨式重排原版 **+0.01241**，微调版 **+0.00603**（95% 区间 `[−0.05093,+0.04751]`，移峰持平、错谱 **−0.01064**）。前八同式原版 **+0.01064**，微调版 **−0.00532**。作者训练增益未在这批外部冻表上迁移，保留原版作为候选互补合流后的物理对照。 [独立核分回执](../../data/references/075-wave24-glacier-posneg-c34-2026-12-10.json)

### Wave-25 · C34 与 v90 合流接入 0.531 回放

- Kaggle CPU 已受理。使用哈希一致的 0.531 输出、原 C34 候选和逐谱记录，仅在纯负离子题重建同样的 v90 宽池短名单。比较 10 与 15 ppm 下的重合和 RRF 首候选，只有弱谱库且原首位来自 C34 时才记录换首提议，并要求两路都支持新首位。可见跑只核对触发与保护，保持提交文件完整。 [回放作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave25-0531-negative-rrf-replay) · [打包入口](sovereign_v92/build_0531_negative_rrf_replay.py)
- v1 完成（39 秒）。12 道完整推理题有 1 道纯负离子，两个窗口的 RRF 首候选一致。该题有强谱库命中（相似度 1.0），0 次换首，400 行提交文件哈希一致。 [回放回执](../../data/references/075-wave25-0531-negative-rrf-replay-2026-12-10.json)

### Wave-26 · 负离子合流的前五换首

- Kaggle CPU v1 在 Wave-22 封存的 47 道 MassBank 负离子题上核分。只交换原首位和 C34、v90 共有的 RRF 首候选。原第 2 位臂持平，前五臂 **+0.02837**（MRR@25 `0.32751→0.35588`，11 次换首，4 道修正、2 道误降，骨架 95% 区间 `[−0.02778,+0.07037]`）。随机打乱 v90 短名单顺序的前五对照 **−0.01241**。允许第 25 位以内交换为同分，共触发 17 次。该核分复用 C34 通道列表，未应用完整底座的四类保护。 [核分作业](https://www.kaggle.com/code/zhuating/enveda-075-wave26-negative-rrf-guard-cpu) · [核分回执](../../data/references/075-wave26-negative-rrf-guard-2026-12-10.json)
- 0.531 前五变体 v1 已从排队进入运行，使用 `qingyu1232` 私有断网 GPU 作业。选择前五是因为在本面板与前 25 同分且交换更少。变体保留强谱库、Apex、已有 C2 换首和可用 ICE/GL 前向分数的列表。 [回放作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave26-0531-negative-rrf) · [打包入口](sovereign_v92/build_0531_negative_rrf_notebook.py)
- v1 可见回放完成。12 道完整推理题有 1 道纯负离子且有强谱库命中，零提议、零换首。已读回 `submission.csv`，400 个唯一 ID，文件 SHA-256 与回放前底座一致。该回放确认格式与保护规则，隐藏集效果待正式提交。 [回放回执](../../data/references/075-wave26-0531-negative-rrf-visible-2026-12-10.json)

### Wave-27 · MSnLib 负离子独立复验

- `qingyu1232` Kaggle CPU v1 已运行。固定 MSnLib v8 的 TargetMol 天然产物与 Enamine/Molport 羧酸集合，用发布方校验和核对原始 MGF。只选有采集来源的原生 `[M−H]−` 单次 MS2，排除与比赛训练集或 Wave-22 面板规范结构和通用骨架重合的条目，每来源最多 64 道。按固定顺序取样，未使用检索分数或候选可达性挑题。 [公开数据](https://zenodo.org/records/21105617) · [面板作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave27-msnlib-negative-panel) · [构建入口](sovereign_v92/build_msnlib_negative_panel.py)
- v1 完成结构审计（630 秒），2,592 个候选结构键因规范身份重合排除，剩余 2 个因无环或骨架重合排除。零条目达到纳入条件，作业在核分前退出，没有启动核分。 [审计回执](../../data/references/075-wave27-msnlib-negative-panel-2026-12-10.json)
- 复核 `banany338` 最新公开 Notebook。作者记录 cap 20、库阈值 0.70、四路中三路一致均为 **0.531**。三路一致加 cap 40 的版本尚无作者出分。 [公开消融](https://www.kaggle.com/code/banany338/casmi26-0-531-explained-small-experiments)

### Wave-28 · 正离子深池的候选背景分数

- `qingyu1232` Kaggle CPU v1 已运行。复用 391 题的冻结 B2 深池和 MB110 的 C34 前 250，限纯正离子且未被强谱库保护的列表。检验扣除候选在旧错谱得高分的部分，能否让真实候选更早进入补位短名单。原始 v90、候选背景校正、打乱背景和错谱单独排名共用候选池与补位预算，先封存再绑定真值，分别核算第 1、3、5 位补入的损益。旧错谱来自同面板下一条查询，未经近质量匹配，本轮用于筛查背景校正方向。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave28-deep-background-cpu) · [评估入口](sovereign_v92/build_deep_background_cpu.py) · [Querybank Normalisation](https://arxiv.org/abs/2112.12777)
- v1 完成。原始 v90 与背景校正的第一候选命中均为 2 道，所有 1、3、5 位等预算补位的 MRR@25 相同。背景校正使前五命中 `5→6`，前 20 都是 15，原召回顺序的前五和前 20 分别为 10、19。25% 预算强行补首 **−0.05742**，第 5 位 **+0.00072**，其 95% 区间跨零。匹配错谱另由 Wave-29 验证。 [核分回执](../../data/references/075-wave28-deep-background-2026-12-10.json)

### Wave-29 · 正离子深池的近质量错谱复核

- `qingyu1232` Kaggle CPU v1 已运行。每条查询谱使用 3 个同加合物、同仪器族且相差 `0.05–12 m/z` 的供体，只替换碎片峰，保留原查询前体和采集元数据。固定冻结候选和补位预算，将候选在三组错谱上的中位数用作背景，与原始 v90、Wave-28 的旧错谱和同分布乱序背景比较。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave29-matched-deep-background-cpu) · [评估入口](sovereign_v92/build_matched_deep_background_cpu.py)
- v1 完成（1,891 秒）。391 题中 335 题有三组匹配对照，供体前体质量差中位数 `0.995 m/z`。全预算补第 5 位，全体匹配校正 **+0.00097**（骨架 95% 区间 `[−0.00051,+0.00296]`）、原始 v90 **+0.00046**、原召回名次 **+0.00097**。Enveda 217 的匹配校正与原始 v90 均 **+0.00024**，区间跨零。全预算换首在 Enveda **−0.31781**。当前停止推进深池错谱背景扣除。 [核分回执](../../data/references/075-wave29-matched-deep-background-2026-12-10.json)

### Wave-30 · GNPS 直供标准品负离子复验

- 在 `qingyu1232` Kaggle CPU 构建 CEMBIO、Tübingen 和 Berkeley Lab 三个直供标准品的留出面板，沿用训练与 Wave-22 的结构和骨架排除。v1 成功读取 CEMBIO 的 75 条与 Tübingen 的 233 条合格负离子谱，Berkeley JSON 超过下载上限。已改为流式写入和逐记录读取，v2 已受理。若面板有合格结构，临时脚本会启动同账号断网核分，比较原 C34 与 v90 的合流和换首。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave30-gnps-negative-panel) · [GNPS 目录](https://library.gnps2.org/libraries) · [Berkeley 来源](https://jgi.doe.gov/work-with-us/offerings-capabilities/metabolomics)
- v2 完成（288 秒），三个来源分别保留 75、233、5,750 条原生去质子谱。2,851 个结构键直接命中训练结构，另有 2 个经规范化命中、7 个因无环或骨架重合排除。面板无合格结构，临时脚本已退出，独立核分未启动。 [面板回执](../../data/references/075-wave30-gnps-negative-panel-2026-12-10.json)

### Wave-31 · 强底座的深池掉题归因

- `qingyu1232` Kaggle CPU v1 核分完成（122 秒）。在 391 题的 `VTchk+v90+ICE/GL` 底座，全体真值有 210 道首位、67 道第 2–5 位、26 道第 6–25 位。另有 21 道进了补位短名单、20 道只在完整深池、47 道未进完整深池。Enveda 217 中第 2–5 位有 **56** 道，能从现有深池补回 **4** 道，另有 **25** 道在整个深池之外。现有深池即使把这 4 道全部正确补到第 2 位，Enveda MRR@25 的理论上限也只提高 **0.00922**。 [核分作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave31-deep-attrition-cpu) · [归因回执](../../data/references/075-wave31-deep-attrition-2026-12-10.json)
- 在这条底座上，原召回与 v90 名次融合后补第 5 位，全体 **+0.00105**（95% 区间 `[−0.00076,+0.00332]`），Enveda **−0.00061**、MB110 **+0.00604**。补第 2 位的 MB110 是 **+0.01271**，区间跨零，Enveda **−0.03309**。碎片排序保留为离线对照。本轮结果支持优先验证 Enveda 前五排序，宽池补位主要保留给外部目录不足的场景。 [评估入口](sovereign_v92/build_deep_attrition_cpu.py)

- 12 月 9 日终稿核对。Nature Methods 的 ICEBERG 2.0 论文区分了 MassSpecGym 独立结果和 NIST 基准，文章权重的许可依训练来源而定。已在 Wave-17 用作者公开的 2.1 MassSpecGym `msg_all` 权重核分原生钠谱，结果持平。 [ICEBERG 论文](https://doi.org/10.1038/s41592-026-03376-4) · [作者权重目录](https://github.com/coleygroup/ms-pred#pretrained-iceberg-21-model-weights-on-massspecgym)

### Wave-32 · 前五漏题分子式归因与区分性碎片

- `qingyu1232` Kaggle CPU v1 已运行。按 Wave-20 封存身份解析三条底座的前五结构，分开核算真值与原首位同式、跨式或结构字段未解析的数量与理论 MRR 上限。另在最强留出排序的固定前五中，仅允许同式挑战者和原首位交换。比较原始断键吻合、至少两个挑战者特有碎片、移峰与同加合物同仪器近质量错谱，保留强谱库和 Apex 首位。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave32-top5-exclusive-fragments) · [评估入口](sovereign_v92/build_top5_exclusive_fragments_cpu.py)
- v1 核分完成（257 秒）。最强底座的 67 道前五漏题中，同式 **58**、跨式 **9**，其中 Enveda 是 **50** 和 **6**。Enveda 的同式和跨式完美换首上限分别为 **+0.13395** 和 **+0.01613**。区分性碎片在 Enveda 修正 10 道、误降 22 道首位，MRR@25 **−0.04217**（骨架 95% 区间 `[−0.07609,−0.00939]`），匹配错谱 **−0.06352**。全 391 题 **−0.03998**，这条碎片规则不接入提交。 [核分回执](../../data/references/075-wave32-top5-exclusive-fragments-2026-12-10.json)

### Wave-33 · ICEBERG 2.1 原生质子谱同式前五比较

- `qingyu1232` Kaggle CPU v1 已运行。沿用 Wave-32 的最强冻结排序和谱库、Apex 保护，用作者 MassSpecGym `msg_all` 权重按实测 eV 预测最多两条原生 `[M+H]+` 谱，对比熵相似度、`+0.073 Da` 移峰和同仪器类别、近质量及近碰撞能量的错谱。封存分数后绑定真值，分别核算单次换首、两档能量一致换首与同预算错谱。timsTOF 临时使用 QTOF 输入并独立报告，另单列 MassSpecGym 公开名册未见身份和通用骨架的 Enveda 子集。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave33-native-forward-top5-cpu) · [评估入口](sovereign_v92/build_native_forward_top5_cpu.py) · [作者权重](https://github.com/coleygroup/ms-pred#pretrained-iceberg-21-model-weights-on-massspecgym)
- v1 完成（3,031 秒，2,102 次条件预测）。391 题中 228 道有分，223 道有匹配错谱。Enveda 换首分差 0.03 臂 **−0.04608 MRR@25**，11 道修正、23 道误降。真谱相对错谱 **+0.04086**，区间跨零；全体配对差 **+0.02856**，骨架 95% 区间 `[+0.00284,+0.05396]`。阈值 0.15 在 Enveda 近乎持平（3 修正、2 误降），公开名册身份和通用骨架均未见的 69 道 **−0.01401**。原始分差换首不进入提交。 [核分回执](../../data/references/075-wave33-native-forward-top5-2026-12-10.json)

### Wave-34 · 双向同式异构体诊断

- `qingyu1232` 私有 Kaggle CPU v1 已运行。用正式训练集中的 Enveda timsTOF 原生质子谱重建异构体对。两端均须有实测 20/40 eV、质量相差不超过 10 ppm，排除 MassSpecGym 公开名册的结构和通用骨架重合。每个分子式保留一对，固定最多 96 对。让两条实测谱分别选择它们对应的结构，比较熵相似度与扣除两候选共有强度的谱差异评分，并做移峰和互换碰撞能量对照。报告单谱、两端同时正确和双向指派的正确率，按相连的骨架分组估计区间。该诊断使用已知双候选答案衡量结构辨别能力，Wave-33 才检验实际前五换首。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave34-reciprocal-isomer-assay) · [评估入口](sovereign_v92/build_native_isomer_assay_cpu.py)
- v1 在定位比赛挂载路径时退出。v2 按唯一 `train.parquet` 查找，已重新受理运行。两个版本的入组和核分口径一致。
- v2 完成（2,259 秒）。96 对在 86 组骨架上完成两档能量和错谱对照。两档熵相似度平均的双向指派正确率 **76.04%**（骨架 95% 区间 `[67.02%,84.04%]`），移峰 **51.56%**、互换预测能量 **72.92%**。按每条查询单独选择的正确率为 **58.33%**，两端同时正确只有 **18.75%**。去共同谱强度的评分单谱正确率 **59.90%**、双向指派 **70.83%**。双向指派可抵消候选的整体得分偏置，单谱赛题仍需要独立背景校正和完整前五核分。 [诊断回执](../../data/references/075-wave34-reciprocal-isomer-2026-12-10.json)

### 公开 0.531 衍生方案核对

- 解包 `gaozheng123` 的 MQS10 v1，模拟近邻模块内仅将 `MAX_QUERY_SPECTRA` 从 6 改到 10，LightGBM 模型哈希相同，外层另强制全链运行。`kchuang` 的 NB16 v1 将近邻数从 12 改到 16，另加参数日志。两条公开变体均无已核实的增分回执。`shalukumari456` 的组合同时改动 DreaMS、碎片和从头生成等阶段，缺少单项归因。暂以这三条作公开对照。 [MQS10](https://www.kaggle.com/code/gaozheng123/casmi26-531-mqs10) · [NB16](https://www.kaggle.com/code/kchuang/casmi26-e367-nb16-on-531) · [多阶段组合](https://www.kaggle.com/code/shalukumari456/casmi26-exp496-super-a1b2-dr75-frag)
- 12 月 10 日 04:04（北京时间）复看公开高分和最近运行代码。Mizero 的 v2 说明沿用 e160、12 个模拟近邻及四路一致换首。`peaks-to-structures-v12` v2 正文标注历史版本 `0.503`，独立管线末尾叠加公开排序规则；`full-submit-selfcontained` v3 的 `d11` 自报公榜 `0.282`。这三份代码均未提供超过当前底座的已核实回执。 [Mizero v2](https://www.kaggle.com/code/mizeroluckygall/casmi26-six-model-fusion-neural-rank-1-swap) · [结构预测 v12](https://www.kaggle.com/code/zz3t3rn41/casmi26-peaks-to-structures-v12) · [独立管线](https://www.kaggle.com/code/chuyenhocielts/full-submit-selfcontained)

### Wave-35 · 模拟近邻的等预算谱选择

- `qingyu1232` Kaggle CPU v1 已运行。在原 391 道留出题先统计超过六条合格谱的题数。对可比较题固定 12 个近邻、隔离身份和骨架的供体谱库及原版 0.531 LightGBM 权重。比较按原顺序取 6 条、按加合物与采集条件挑 6 条、按原顺序扩到 10 条，记录固定预算下的候选召回和第 5 位补召回。FPNet 特征在各比较臂统一缺省，保留强谱库和 Apex 首位保护。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave35-analog-scan-budget) · [评估入口](analog_frontier/pack_scan_budget_cpu.py)
- v1 完成（129 秒）。391 道中 **0 道**超过六条合格谱，Enveda 217 与外部 174 均无可比较题，未加载供体库或计算候选召回。现有面板无法核验 MQS10 扩大扫描上限的效果。 [覆盖回执](../../data/references/075-wave35-analog-scan-budget-2026-12-10.json)

### Wave-36 · GraphSpec 在冻结强底座上的换首核分

- `zhuating` T4 与 L4 训练均在运行。两套 Kaggle CPU 核分已打包，临时观察脚本会在对应训练产出验证选中权重后自动发起，收齐回执后删除脚本。固定 Wave-20 的 391 道 `VTchk+v90+ICE/GL` 候选及强谱库、Apex 保护，比较 v90、GraphSpec、等权融合和两模型同向的同式前五换首。错谱只替换同仪器、同加合物、近前体和近碰撞能量的峰表，保留原前体和采集字段。按通用骨架核算原底座净变化、正确与错误换首和配对真谱优势。 [评估入口](scorer_v92_graph/pack_terminal_eval_kaggle_v92.py) · [L4 训练](https://www.kaggle.com/code/zhuating/enveda-075-wave10-graph-hard-l4) · [T4 训练](https://www.kaggle.com/code/zhuating/enveda-075-wave8-graphspec)
- 短训已完成六轮。作业元数据填了 L4，Kaggle 实际分配 Tesla T4。运行 937 秒，第 6 轮被选中。内部跨源留出 MRR@25 从第 1 轮 **0.10834** 到第 6 轮 **0.17984**，同式密集子集的训练源留出 MRR@25 从 **0.04594** 到 **0.09034**。391 题冻结候选核分已自动启动。 [训练回执](../../data/references/075-wave10-graph-hard-training-2026-12-10.json) · [核分作业](https://www.kaggle.com/code/zhuating/enveda-075-wave36-l4-graph-terminal)
- 短训 391 题核分已完成（942 秒）。Enveda 单独使用 GraphSpec 换首 **−0.22166**，7 道修正、78 道误降。要求 GraphSpec 与 v90 同向仍 **−0.06551**，7 道修正、27 道误降。融合真谱相对匹配错谱 **+0.01329**，骨架区间 `[−0.01824,+0.04709]`。六轮权重的直接换首不进入提交，主线长训及同候选联合核分另行判断。 [短训核分回执](../../data/references/075-wave36-graph-short-terminal-2026-12-10.json)
- 主线 T4 已完成 14 轮（2,852 秒），第 14 轮入选。内部跨源留出 1,030 题 MRR@25 **0.46970**，其中同式密集子集 519 题 **0.30336**。两次训练的步数、批量和留出名单不同，不能据其差值归因。两套权重已分别开始使用同一 391 题候选核分。 [主线训练回执](../../data/references/075-wave8-graphspec-t4-training-2026-12-10.json) · [主线核分作业](https://www.kaggle.com/code/zhuating/enveda-075-wave36-t4-graph-terminal)
- 主线 14 轮权重核分已完成（822 秒）。Enveda 图模型直接换首 **−0.15707**，15 修正、64 误降；与 v90 同向时 **−0.05077**，7 修正、23 误降。融合真谱相对匹配错谱 **+0.03441**，95% 区间 `[−0.00822,+0.07756]`。两组直接换首均劣于强底座，联合核分单独检验图模型能否确认前向模型的提议。 [主线核分回执](../../data/references/075-wave36-graph-long-terminal-2026-12-10.json)
- 已打通 0.531 Notebook 的打包入口，沿用核分中的分差计算和同式前五换首。保留原候选集合、强谱库、Apex 和已执行的 C2 交换。图模型在独立 CPU 子进程给出提议，推理超时或失败时沿用原文件，可见回放只输出提议。已核对原 Notebook 代码哈希并编译打包，约 963 KB。实际接入的权重和策略等待 Wave-36 回执。 [接入入口](scorer_v92_graph/pack_0531_graph_overlay.py)

### Wave-37 · 既有模型首选的互补性

- `qingyu1232` Kaggle CPU v1 已运行。固定同一 391 道强底座，读取原首位、Exp355 首位和归档 ICEBERG、GLACIER 的同式前五首选，分别核分单路换首、两前向模型一致和跨排序阶段一致。强谱库和 Apex 首位固定。真值在封存后绑定，单列这些现有通道能共同找回多少同式漏题，便于与新图模型的独有修正比较。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave37-top5-model-complement) · [评估入口](sovereign_v92/build_top5_complement_cpu.py)
- v1 核分完成（484 秒）。Enveda 50 道可交换同式漏题中，两前向模型合计提出 **21** 道正确首选，ICEBERG 独有 5、GLACIER 独有 7、共同 9。若 21 道都能正确辨别，离线 MRR@25 理论上限为 **+0.04916**。两模型一致时直接换首实际 **−0.00346**（95% 区间 `[−0.02558,+0.01848]`，9 道修正、9 道误降），全 391 题 **−0.01262**。旧阶段一致臂持平，单独 ICEBERG 和 GLACIER 分别在 Enveda **−0.10200**、**−0.07942**。后续用新图模型或原生前向谱的独立分差判别 21 道正确提议和同类误降。 [核分回执](../../data/references/075-wave37-top5-model-complement-2026-12-10.json)

### Wave-38 · 深池外真值的 PubChem 主目录归因

- `qingyu1232` Kaggle CPU v1 已运行。严格复现 Wave-31 Enveda 217 中深池和最终候选均缺失的 25 道，按正式指标的规范身份在 0.531 使用的公开 PubChem 主目录中查找。分开报告理论质量 ±20 ppm 窗内没有精确结构、结构存在但未进实测 ±10 ppm 窗、以及结构在实测窗内但被原短名单遗漏。记录相同分子式的候选数、质量和引文先验名次，以及可读取的 C34 缓存。该审计使用真值做归因，主目录覆盖只代表钉住的快照。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave38-missing-catalogue) · [评估入口](sovereign_v92/build_missing_catalogue_cpu.py)
- v1 完成（2,063 秒），扫描钉住的 105,875,489 条主目录索引。**18/25** 道真值在实测 ±10 ppm 内，原 C34 短名单 **0/25**。这 18 道最佳质量误差名次为 **123–16,944**，最佳引文和收录先验名次 **3,069–16,957**。另 7 道在理论质量 ±20 ppm 内有同式结构，未找到规范身份一致的真值。 [归因回执](../../data/references/075-wave38-missing-catalogue-2026-12-10.json)

### Wave-39 · 同式难负样本续训

- `zhuating` Kaggle GPU v1 已受理。锁定短训第 6 轮 EMA 权重哈希，采用新优化器，重采样训练批次，同时保留验证名单和 28 个难负样本、同式上限 24。预算 14 轮×350 步，批量 32，峰值学习率 `2.5e−4`。提交时用 `--accelerator NvidiaL4` 显式申请 L4，设备以远端回执为准。权重产出后将自动发起同一 391 题强底座核分。 [续训作业](https://www.kaggle.com/code/zhuating/enveda-075-wave39-graph-hardsame24-continue) · [训练入口](scorer_v92_graph/pack_train_kaggle_v92.py)
- 12 月 10 日 03:51（北京时间）查到作业已进入运行，实际设备待日志核对。
- v1 完成，实际分配 **Tesla T4**，用时 1,976 秒。第 14 轮入选，内部跨源留出 MRR@25 **0.41785**，CPU 100 题×25 候选实测 **8.93 秒**。沿用 391 道冻结底座的另行核分已自动启动。 [训练回执](../../data/references/075-wave39-graph-hardsame24-training-2026-12-10.json) · [独立核分](https://www.kaggle.com/code/zhuating/enveda-075-wave36-warm-graph-terminal)
- 独立核分完成（866 秒）。在同一冻结底座上，Enveda 217 的直接换首 **−0.17066**（16 道修正、69 道误降），与 v90 同向才换首仍 **−0.04025**（95% 区间 `[−0.06995,−0.01056]`）。融合的配对真谱比错谱 **+0.02788**，区间跨零。续训权重不进入正式推理。 [独立核分回执](../../data/references/075-wave36-graph-warm-terminal-2026-12-10.json)

### Wave-40 · 图模型与前向模型联合核分

- 已打包 Kaggle CPU 核分。两条 Wave-36 作业完成后，临时脚本会自动匹配已封存的前向提议与两套图模型分差，核对 391 道候选和保护规则一致。比较单模型、规则共识及逐来源留出的预期换首收益。Enveda 两组作为一个来源整组留出，训练时排除与评估题重合的骨架。等预算错谱只替换图模型分差，沿用同一套前向提议和实谱 v90 对照。 [评估入口](scorer_v92_graph/pack_graph_forward_fusion.py)
- v1 核分完成（168 秒）。长训图模型确认 ICEBERG 和 GLACIER 一致提议，在 Enveda 217 的 11 次换首中修正 4 道、误降 3 道，MRR@25 **+0.00230**（骨架 95% 区间 `[−0.01061,+0.01563]`），外部 174 题 **−0.00287**，合计持平。逐来源留出在 Enveda 未触发，合计真谱和匹配错谱均 **+0.00128**。当前证据不足以接入 0.531。 [核分回执](../../data/references/075-wave40-graph-forward-fusion-2026-12-10.json)

### Wave-41 · COCONUT 十二月目录补召回

- 官方 2026 年 12 月 CC0 目录已在 Kaggle CPU 封存。公开 CSV 压缩包 247,959,576 字节，抽取 **738,793 条**结构、精确质量和来源计数。准备阶段无比赛或留出输入。 [COCONUT 官方下载](https://coconut.naturalproducts.net/download) · [资源回执](../../data/references/075-wave41-coconut-dec2026-assets-2026-12-10.json)
- 断网核分 v1 已受理。比较新版和 `prvsiyan` 旧版标准化目录在同一批 217 题上的结构覆盖，按实测前体 ±10 ppm 提议，在绑定真值前封存排序。比较原版和新版定额 v90、新增结构文献先验、匹配错谱与第 5 位插入。新版索引不改原候选底座。 [核分作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave41-coconut-delta-grade) · [评估入口](sovereign_v92/build_coconut_delta_cpu.py)
- v1 读取目录并验证权重后退出。挂载的 v90 输出缺 `inference_v90.py`。已固定嵌入推理模块，沿用原权重哈希，v2 已重新受理。
- v2 核分完成（736 秒）。剔除原前 25 后，新旧目录分别为 212/217 和 210/217 道提供窗内候选。29 道未召回题在两个目录的实测 ±10 ppm 窗均无新增真值。旧版、新版与仅新增结构的第 5 位 v90 插入分别为 **−0.00046、−0.00057、−0.00026**。当前目录更新没有补回真值。 [核分回执](../../data/references/075-wave41-coconut-delta-grade-2026-12-10.json)

### Wave-42 · 前向谱候选偏置校正

- `qingyu1232` Kaggle CPU v1 已运行。复用 Wave-33 已封存的真实谱和匹配错谱向量，将挑战者相对首位的分差分别扣除半量、全量和有界的错谱分差。对照原始真谱、错谱和双碰撞能量一致性，按固定阈值及同面板等换首次数比较。真值在候选提议封存后绑定。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave42-native-forward-residual) · [评估入口](sovereign_v92/build_native_forward_residual_cpu.py)
- v1 核分完成（196 秒）。Enveda 217 中 207 道有匹配错谱。阈值 0.03 时原始分差 **−0.04608**，三种扣除方法介于 **−0.07573** 和 **−0.05553**。在各方法均有提议的 72 道中按面板定额，各换首 8 次时，原始分差 **+0.00691**（3 道修正、0 道误降，95% 区间下界为 0），半量与有界扣除均 **+0.00323**，全量扣除 **−0.00276**。预算增至 19 次后，各方法均降分。保留原始分差的小预算结果供独立复验。 [核分回执](../../data/references/075-wave42-native-forward-residual-2026-12-10.json)

### Wave-43 · 小预算同式换首的外部复验

- `qingyu1232` 私有断网 CPU v1 已运行。用 RIKEN80 原生质子谱和冻结前 25，沿用强谱库及 Apex 保护、近质量同仪器错谱和 Wave-42 的 10% 等交换预算。固定所有提议和入选 ID 后再绑定历史真值。逐组核分时保留同一份选择，并单列已知真值、身份和骨架均未见于 MassSpecGym 公开名册与 Enveda 217 开发集的子集。RIKEN 的历史底座使用过官方训练表，外推证据以新前向干预的独立子集为准。另复核 Enveda 原 8 次交换在 MassSpecGym 未见子集上的贡献。 [核分作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave43-native-forward-replication) · [评估入口](sovereign_v92/build_native_forward_replication_cpu.py)
- v1 完成（1,779 秒）。RIKEN80 只有 12 道满足原生谱条件、2 道有配对错谱，固定预算内零触发。身份及骨架均未见的 7 道中无配对谱，RIKEN80 本次无法提供有效外部复验。在 Enveda 217 已固定的同一批选择中，原始真谱相对错谱 **+0.01152**（骨架 95% 区间 `[+0.00237,+0.02328]`）。公开名册未见的 69 道中，原始分差 3 次换首修正 1 道、误降 0 道，净 **+0.00725**。这是原 Enveda 开发面板的子集归因。 [核分回执](../../data/references/075-wave43-native-forward-replication-2026-12-10.json)

### Wave-44 · C34 候选截断定位

- `qingyu1232` 私有断网 CPU v1 已受理。复用 0.531 的 C34 源码、三路 FPNet 权重和原三库输入，固定 Wave-38 的 25 道已知深池漏题。记录前 5,000 个 Morgan 预筛、热度补集、全指纹与去重前排序，以及将原输出预算放至 500 的短名单。封存这些阶段后再比对规范身份及原紧凑库排除规则。该运行只做失败归因，后续提议须在完整留出面板等预算核分。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave44-c34-shortlist-trace) · [评估入口](sovereign_v92/build_c34_shortlist_trace_cpu.py)
- v1 在校验输入前缺少 `file_digest` 导入，未计算候选。已补齐导入并推送 v2，沿用原输入和评分范围。
- v2 已核分（2,245 秒）。25 道中 **7** 道在实际 C34 窗内没有真结构，**8** 道在 5,000 个 Morgan 加热度补集的初筛中被剔除，**2** 道进全指纹但在原始全指纹排序已低至第 879 / 1,238，另 **8** 道保留在去重后第 **36–193** 位（其中 **6** 道在前 100）。8 道中只有 1 道原始全指纹排进前 25，加入热度后从第 22 落到第 43。前 25 截断与初筛各自漏掉 8 道，单独移除热度只能解释其中一小部分。 [归因回执](../../data/references/075-wave44-c34-shortlist-trace-2026-12-10.json)

### Wave-45 · TTT-MS/MS 端到端生成准备

- `zhuating` 私有 Kaggle CPU v1 已受理。固定作者代码 `f12f477` 和 Hugging Face 权重版本，校验 NPLIB1 的预处理器、配置及 1.87 GB 权重。作业只物化公开资源，无比赛输入。此前 FRIGID 在 E180121 原 C41 漏掉的 13 道中生成 0 道真值，MARLIN 的 24 道 C34 技术试验也为 0。TTT-MS/MS 直接编码实测谱和给定分子式，后续留出核分须单列冻结预测式、已知式上限及错谱对照。 [作者论文](https://research.ibm.com/publications/test-time-tuned-language-models-enable-end-to-end-de-novo-molecular-structure-generation-from-msms-spectra) · [权重](https://huggingface.co/laura-mismetti/ttt-msms) · [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave45-ttt-msms-nplib1-assets)
- v1 完成（31.9 秒），作者源码、配置、预处理器和 1,865,471,592 字节的 NPLIB1 权重均已封存。权重 SHA-256 与正式发布一致。 [资源回执](../../data/references/075-wave45-ttt-msms-nplib1-assets-2026-12-10.json)

### Wave-46 至 Wave-47 · TTT-MS/MS 离线解码与漏题核分

- `zhuating` Wave-46 CPU v1 已运行。使用已验证的 CPython 3.11 和 PyTorch 2.6 CPU，保留作者的 Transformers 4.47 和分词配置，下载固定 BART 配置。安装后按离线设置加载完整权重，用两条解码 beam 核验输入及输出接口。该作业只包含公开模型和合成谱。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave46-ttt-msms-nplib1-cpu-runtime) · [环境入口](sovereign_v92/build_ttt_msms_runtime_cpu.py)
- v1 完成模型解码，在跨文件系统移动配置时退出。改为写入配置字节后，v2 已完整核验（114 秒）。作者权重严格加载，合成谱返回两条 beam，均未通过分子式过滤。这次运行确认了解码接口。 [环境回执](../../data/references/075-wave46-ttt-msms-nplib1-cpu-runtime-2026-12-10.json)
- Wave-47 核分入口已准备。临时脚本观察 Wave-46 的真实解码回执，通过后启动私有断网 CPU。对 Wave-38 的 25 道固定漏题，先从冻结首位结构取预测式，分别用原谱及匹配错谱解码 16 条 beam。封存该路输出后再绑定真值，独立测已知式上限。候选在同式和实测 ±10 ppm 下按竞赛身份去重，单列主目录理论窗缺失的 7 道。作者模拟预训练集和该面板的身份及骨架暴露尚未审计，结果用于这批漏题诊断。 [核分入口](sovereign_v92/build_ttt_msms_enveda_pilot_cpu.py)
- Wave-47 v1 已受理，确认挂载 Wave-46 v2 后临时脚本退出并清理。 [离线核分作业](https://www.kaggle.com/code/zhuating/enveda-075-wave47-ttt-msms-enveda-pilot)
- Wave-47 v1 完成（8,049 秒）。25 道中有 21 道的原首位分子式与真值一致。预测式和真值式两臂各完成 50 个原谱或错谱请求，均没有生成通过分子式与实测 ±10 ppm 筛选的候选，精确召回为 0。两臂的封存输出哈希一致，下一轮单独统计过滤前的解码结果。 [核分回执](../../data/references/075-wave47-ttt-msms-enveda-pilot-2026-12-10.json)

### Wave-48 · C34 等预算分子式保留位

- `qingyu1232` 私有断网 CPU v1 已分别推送 Enveda 121 与 96 道留出。保留原 C34 热度补集，在 Morgan 粗筛中最多替换原初筛总预算的五分之一。只从冻结前五提取最多三个预测式，沿用每式内原粗排。对照相同数量的粗排尾部补位及未改动 C34。各臂在候选封存后比较前 25 与前 100 召回，并对强谱库及 Apex 保护外的列表核分固定第 5 位补入。 [Enveda 121](https://www.kaggle.com/code/qingyu1232/enveda-075-wave48-c34-formula-reserve-e180121) · [Enveda 96](https://www.kaggle.com/code/qingyu1232/enveda-075-wave48-c34-formula-reserve-e18096) · [评估入口](sovereign_v92/build_c34_formula_reserve_cpu.py)
- Enveda 121 v1 已核分（1,061 秒）。分子式保留位改变了 115 道的初筛配额，三个臂的前 25 / 前 100 召回均为 **2 / 5**，第 5 位补入均为 **−0.00053**。已知在主目录窗内但原深池漏掉的 10 道中，8 道真值分子式已由冻结前五覆盖，三个臂均只有 3 道进前 100、零道进前 25。 [Enveda 121 回执](../../data/references/075-wave48-c34-formula-reserve-e180121-2026-12-10.json)
- Enveda 96 v1 已核分（1,469 秒）。原 C34、分子式保留位、等量粗排尾部的前 25 / 前 100 召回为 **2 / 5、4 / 7、3 / 6**。8 道已知主目录窗内漏题的真值分子式均在冻结前五。分子式保留位新增 2 道进通道前 25，粗排尾部新增 1 道。三个臂固定补第 5 位均为 **−0.00069**，最终前 25 真值均无新增。 [Enveda 96 回执](../../data/references/075-wave48-c34-formula-reserve-e18096-2026-12-10.json)

### Wave-49 · TTT-MS/MS 的实测适配曝光

- `zhuating` 私有断网 CPU v1 已受理。用作者发布的 NPLIB1-Full 训练、验证和测试名单逐组比对 Enveda 217 道的规范身份和通用骨架，另列 25 道漏题及其 7 道主目录缺失子集。模拟预训练部分仅依据论文的重原子数和元素限制判断部分精确结构是否可能纳入。公开 ZIP 的 245 个 Parquet 分片都经过 Deflate，完整结构与骨架名单仍待核验。 [核查作业](https://www.kaggle.com/code/zhuating/enveda-075-wave49-ttt-msms-training-exposure) · [作者模拟语料](https://zenodo.org/records/14770232) · [核查入口](sovereign_v92/build_ttt_msms_exposure_cpu.py)
- v1 审计完成（997 秒）。作者实测训练名单去重后有 6,493 个规范结构和 1,678 个通用骨架。Enveda 217 与训练、验证、测试均无规范身份重合，训练集有 93 道骨架重合；25 道漏题中 15 道的身份和骨架均未见于实测训练，7 道主目录缺失中有 5 道。三组均在作者公布的模拟预训练分子大小和元素范围内，实际模拟语料曝光仍待核验。 [审计回执](../../data/references/075-wave49-ttt-msms-training-exposure-2026-12-10.json)

### Wave-50 · 前向谱换首预算的跨面板复验

- `qingyu1232` 私有断网 CPU v1 已受理。复用 Wave-33 封存的 391 道候选和谱分差，移除原预算规则对所有错谱校正臂都须有正提议的依赖。比较只用真谱的 10% 预算与配对真谱、错谱等预算。另在 Enveda 两面板间互换由分差分位数固定的绝对阈值，并将 Enveda 121 阈值外推到 MB110。全部提议在绑定真值前封存。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave50-native-forward-budget-transfer) · [评估入口](sovereign_v92/build_native_forward_transfer_cpu.py)
- v1 已核分（132 秒）。各面板按自身提议取前 10% 时，Enveda 121 / 96 的仅真谱臂分别为 **−0.00386 / +0.00521**，MB110 为 **−0.00682**。两 Enveda 面板互换阈值后，仅真谱臂分别为 **+0.00275 / +0.00521**，合计 9 次换首、3 道修正、1 道误降。配对样本的真谱臂为 **+0.00826 / +0.00521**，合计 8 次换首、3 道修正、0 道误降。两面板真谱增益区间均包含零，阈值外推到 MB110 的真谱臂零触发。保留为小预算离线信号。 [核分回执](../../data/references/075-wave50-native-forward-budget-transfer-2026-12-10.json)

### Wave-51 · 同式换首的骨架隔离定标

- `qingyu1232` 私有断网 CPU v1 已受理。沿用 Wave-33 原生谱分数、Wave-37 历史提议和同一冻结前五。每次用另一 Enveda 面板拟合换首的预期 MRR，剔除与评估面板重合的规范身份和通用骨架。比较原始分差、仅既有模型和名次、加入实谱分差与绝对匹配分数三臂，每面板均用相同的 10% 换首预算。匹配错谱另在共同覆盖的题目上按定额复验。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave51-native-forward-utility) · [核分入口](sovereign_v92/build_native_forward_utility_cpu.py)
- v1 已核分（172 秒）。两 Enveda 面板拆分并排除共骨架后，联合定标分别 **+0.00275 / +0.02604**，合计 **+0.01306**（22 次换首，9 道修正、3 道误降）。相同预算下仅原始谱分差 **−0.00407**，仅既有模型和名次 **+0.00384**。配对错谱在 Enveda 121 **−0.02479**，在 Enveda 96 与真谱同为 **+0.02604**。MassBank 真谱持平、Pluskal 无覆盖。开发面板观察到正收益，前向谱本身在 Enveda 96 尚未与错谱区分。 [核分回执](../../data/references/075-wave51-native-forward-utility-2026-12-10.json)

### Wave-52 · C34 深候选独立重排

- `qingyu1232` 私有断网 CPU v1 已分别受理 Enveda 121 和 96。沿用 Wave-48 的原初筛、分子式保留位和等量粗排尾部三臂，各保留前 200 个 C34 候选，在相同的候选上比较原顺序、v90 和双名次融合。以同加合物、同仪器和近质量错谱复验融合信号。所有候选名单在真值绑定前封存，分别核算通道召回及最终固定第 5 位补入的 MRR@25，保留强谱库和 Apex 保护。 [Enveda 121](https://www.kaggle.com/code/qingyu1232/enveda-075-wave52-c34-deep-rerank-e180121) · [Enveda 96](https://www.kaggle.com/code/qingyu1232/enveda-075-wave52-c34-deep-rerank-e18096) · [核分入口](sovereign_v92/build_c34_deep_rerank_cpu.py)
- Enveda 96 v1 封存完 96 道候选，随后标签绑定阶段因引用未导入的质量常量退出。改用仓库已验证的谱哈希标签绑定入口。已读回盲排并核对原始 SHA-256，失败的 Notebook 版本不能作为挂载源，已将无标签的规范身份哈希顺序压缩到同账号私有数据集，供断网独立核分。 [盲排数据](https://www.kaggle.com/datasets/qingyu1232/enveda-075-wave52-deep-seal-e18096) · [独立核分](https://www.kaggle.com/code/qingyu1232/enveda-075-wave52-c34-deep-grade-e18096)
- Enveda 96 独立核分 v3 完成（25 秒），复用了原有封存输出。固定第 5 位补入时，原 C34 深池用 v90 或名次融合均 **+0.00139**、补回 1 道。分子式保留位和等量粗排尾部经重排均 **+0.00347**、补回 2 道（骨架区间 `[−0.00106,+0.01021]`）；对应错谱均 **−0.00069**。分子式保留位的通道前 25 多 1 道，最终补回数与等预算对照相同。 [Enveda 96 核分回执](../../data/references/075-wave52-c34-deep-rerank-e18096-2026-12-10.json)
- Enveda 121 原作业仍在运行。临时脚本会在终止后核对该版本的封存输出；若重现同一标签绑定错误，将校验哈希、复用盲排做独立核分，再清理脚本。
- Enveda 121 原作业完成封存后重现同一标签绑定问题。临时脚本复用原始盲排并完成独立核分（22 秒），三个候选来源的所有第 5 位补入臂均为 **−0.00053**，零新增前 25 真值。两面板合计，保留位或等量粗排尾部联合重排 **+0.00124**，新增 2 道均来自 Enveda 96。暂保留为离线对照，初筛的按条件保留位仍单独核分。 [Enveda 121 核分回执](../../data/references/075-wave52-c34-deep-rerank-e180121-2026-12-10.json)

### Wave-53 · 外部原生质子谱的可用性

- `qingyu1232` 私有 Kaggle CPU v1 已受理。固定 GNPS2 目录中的 Xenorhabdus/Photorhabdus、Xanthones、IQAMDB、Phenolics 四组实测标准，用完整谱和索引核对 accession。沿用 Wave-33 的仪器、单档实测 eV 和碎片数条件。按规范身份和通用骨架排除比赛训练、MassSpecGym 作者公开名册及 Wave-51 四个开发面板。报告合格身份、供体错谱覆盖和无法读到的来源，核分名单不按候选可达性挑选。 [GNPS2 目录](https://library.gnps2.org/libraries) · [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave53-gnps-native-proton-panel) · [构建入口](sovereign_v92/build_gnps_native_proton_panel.py)
- v1 读取四个来源（14 秒），539 条原生质子谱通过结构、质量及初步碎片检查，均未通过采集条件检查，未进入结构与骨架排除。作者文档确认 PhenolicsDB 使用 `COLLISIONENERGY` 字段并以 eV 记录四档采集条件。v2 已受理，补读字段别名并记录每组实际取得的能量和仪器值。 [v1 回执](../../data/references/075-wave53-gnps-native-proton-panel-v1-2026-12-10.json) · [PhenolicsDB 作者文档](https://www.cooperstonelab.com/PhenolicsDB/reference/metdt_GNPS_neg.html)
- v2 完成（23 秒）。539 条均报告 `qTof`，PhenolicsDB 的 131 条能量均为带小数点但无单位的 20、40、60 或 80。另三组 398 条缺失能量，10 条有数字但无可核实单位。v2 漏认整数的小数写法，未进入结构与骨架排除。v3 已受理，仅按 PhenolicsDB 已公布的四档定义读取该来源的小数格式。 [v2 回执](../../data/references/075-wave53-gnps-native-proton-panel-v2-2026-12-10.json) · [PhenolicsDB 采集说明](https://www.cooperstonelab.com/PhenolicsDB/)
- v3 完成（368 秒）。PhenolicsDB 的 127 条谱通过实测采集条件，对应 57 个可规范化结构形式，全部命中比赛训练结构。四组均未形成要求的独立结构留出面板，未运行排序核分。 [v3 回执](../../data/references/075-wave53-gnps-native-proton-panel-v3-2026-12-10.json)

### Wave-54 · C34 初筛的采集条件保留位

- `qingyu1232` 私有断网 CPU v1 已受理。Wave-44 的 8 道初筛漏题提示可检验不同采集条件的独立提议。按加合物和碰撞能量分组复用 C34 已算出的单谱 FPNet 向量，最多替换原初筛预算的五分之一。保留热度补集、全指纹和末级先验，与原版和等量粗排尾部比较。整个 Enveda 217 面板先跑完候选再绑定真值，单列前述 8 道和最终第 5 位补入的损益。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave54-c34-scan-reserve) · [核分入口](sovereign_v92/build_c34_scan_reserve_cpu.py)
- v2 已受理，修复与 Wave-52 共用的标签绑定问题。候选名额、打分和对照口径一致。
- v2 完成（3,314 秒）。217 道中 195 道有保留位调整。8 道原初筛漏题里，按采集条件保留与等量粗排尾部都各使 1 道进入 C34 前 25。三个臂的最终第 5 位补入均零新增前 25 真值，MRR@25 同为 **−0.00061**。保留为候选截断研究证据。 [核分回执](../../data/references/075-wave54-c34-scan-reserve-2026-12-10.json)

### Wave-55 · 同式定标的实际推理特征

- `qingyu1232` 私有断网 CPU v1 已受理。剔除 0.531 推理中没有等价来源的历史 Exp355 首选特征，沿用双面板身份和骨架隔离及同预算错谱。保留 ICEBERG、GLACIER 的既有提议和同式候选原生谱匹配差，导出全 Enveda 拟合系数用于后续推理验证。导出的全量拟合系数与独立折核分分开。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave55-forward-utility-live-features) · [核分入口](sovereign_v92/build_native_forward_utility_cpu.py)
- v1 核分完成（181 秒），独立折联合定标在两个 Enveda 面板仍分别 **+0.00275 / +0.02604**，合计 **+0.01306**，22 次换首中修正 9 道、误降 3 道。相对原始分差 **+0.01713**（骨架 95% 区间 `[+0.00213,+0.03365]`），相对仅历史提议 **+0.00922**（区间跨零）。匹配真谱相对错谱 **+0.01536**（区间 `[−0.00163,+0.03378]`），MassBank 持平。已核验在 208 道可用 Enveda 题上拟合的系数哈希。 [核分回执](../../data/references/075-wave55-forward-utility-live-features-2026-12-10.json)

### Wave-56 · 0.531 同式定标推理回放

- `qingyu1232` 私有断网 T4 v1 已受理。固定 `sanpier` v1，复用已封存的 ICEBERG 2.1 权重和 Wave-55 系数，在最终前五评估同式换首。用底座实际的 ICEBERG/GLACIER 提议，保留强谱库、Apex 和已执行的 C2 换首，按可评分题的 10% 取提议。可见回放写入实际覆盖、提议和完整输出哈希，隐藏集是否提分等待正式评分。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave56-0531-forward-utility) · [推理入口](sovereign_v92/build_0531_forward_utility_notebook.py)
- 已进入运行。另用 Wave-26 已核验的候选文件、实谱和前向缓存启动私有 CPU 回放，复用 Wave-56 同一评分程序。以归档的谱库和首位保护回放，并另取首个符合采集条件的单题检验实际出分。所有分支只输出诊断。 [缓存回放](https://www.kaggle.com/code/qingyu1232/enveda-wave-58-forward-utility-cached-replay)
- T4 v1 断网可见回放完成，审计状态 `verified`。12 道有效分子均受谱库保护，零换首。读回的 400 行 ID、候选格式及文件哈希与底座核对一致。 [整链回执](../../data/references/075-wave56-0531-forward-utility-visible-2026-12-10.json)

### Wave-57 · 两档碰撞能量的同式区分

- `qingyu1232` 私有断网 CPU v1 已受理。固定 Wave-33 和 Wave-55 的前五，只取同仪器至少相差 5 eV 的两档原生质子谱。对每个候选比较实测与模拟在正确能量和交叉能量下的匹配差，并单独比较模拟谱能否区分首位和挑战者。两 Enveda 面板继续互相留出、排除共结构和骨架、固定 10% 换首预算；错谱两档必须来自同一供体且碰撞能量同向变化。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave57-forward-energy-interaction) · [核分入口](sovereign_v92/build_forward_energy_interaction_cpu.py)
- v1 完成（1,038 秒，2,062 个预测条件）。Enveda 217 同预算的基线 **+0.00845**，加入能量分差 **+0.01306**，相对基线 **+0.00461**（骨架 95% 区间 `[0,+0.01131]`）。同一供体的两档错谱对照中，联合真谱 **+0.01536**、错谱 **−0.00691**，配对差 **+0.02227**，区间 `[+0.00372,+0.04128]`。MassBank 和 Pluskal 收益持平。 [核分回执](../../data/references/075-wave57-forward-energy-interaction-2026-12-10.json)

### Wave-58 · 同式定标的真实缓存回放

- Kaggle CPU v1 完成。归档底座的 400 行哈希一致，12 道有效分子都受谱库保护，零提议。单题隔离回放临时解除保护，在 8 个候选采集条件上实际运行 ICEBERG 2.1 并成功打分。固定名额在这个单题回放中选入预测收益 **−0.14879** 的提议。回放只写诊断，未交换候选。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-wave-58-forward-utility-cached-replay) · [回放回执](../../data/references/075-wave58-forward-utility-cache-replay-2026-12-10.json)

### Wave-59 · 同式候选概率与正收益换首

- `qingyu1232` 私有断网 CPU v1 已受理。对首位、同式挑战者及真值不在可交换候选内的情况拟合联合概率，按预计的 MRR@25 净变化排序。固定 Wave-55 的前五、谱分数、模型提议和骨架独立折，比较相同 10% 定额、只接受正预测收益和对应等量对照。匹配错谱复用真谱拟合模型。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave59-forward-listwise-utility) · [核分入口](sovereign_v92/build_native_forward_listwise_cpu.py)
- v1 核分完成（125 秒），已读回并校验封存提议。只接受正收益时，两 Enveda 面板分别 **+0.01240 / +0.03125**，合计 **+0.02074**（骨架 95% 区间 `[+0.00721,+0.03604]`），14 次换首修正 9 道、零误降。相同 14 次预算的 Ridge 对照 **+0.01075**，两者差 **+0.00998**（区间 `[+0.00219,+0.02143]`）。同预算真谱相对匹配错谱 **+0.01152**（区间 `[0,+0.02609]`）。MassBank 与 Pluskal 的正收益臂零触发，外部泛化仍未验证。 [核分回执](../../data/references/075-wave59-forward-listwise-utility-2026-12-10.json)
- v2 已受理，用同一份输入回放全部独立折，并在完整 Enveda 开发面板上另拟合推理系数。接入前要求 v2 的封存提议哈希与 v1 完全一致。推理的前向模型子进程已改用 Notebook 的剩余时限，避免真实批次超过原先固定的一小时便退回底座。 [推理入口](sovereign_v92/build_0531_forward_utility_notebook.py)
- v2 完成（155 秒），全部独立折指标与 v1 相同，封存提议逐字节一致。208 道可用 Enveda 题的全量拟合系数已读回，其 SHA-256 与回执一致。 [模型导出回执](../../data/references/075-wave59-listwise-model-export-2026-12-10.json)

### Wave-60 与 Wave-61 · 候选概率模型的断网推理

- `qingyu1232` Kaggle T4 v1 已进入运行。固定 0.531 底座及 Wave-59 v2 系数，保留强谱库、Apex 和 C2 已换首，最多选可评分分子的 10%，只在预测收益为正时拟换首。 [整链作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave60-0531-forward-listwise) · [推理入口](sovereign_v92/build_0531_forward_utility_notebook.py)
- Wave-61 CPU 缓存回放完成。正常保护下 12 道有效分子零提议。隔离单题在 8 个候选采集条件上完成实际打分，此题没有正收益提议，模型保留原首位。400 行底座文件哈希一致。 [回放作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave61-forward-listwise-cached-replay) · [回放回执](../../data/references/075-wave61-forward-listwise-cache-2026-12-10.json)
- Wave-60 T4 v1 完成，实际核对 `verified`、`listwise_positive` 和 208 题拟合系数哈希。可见 12 道有效分子均受谱库保护，400 行提交文件的 ID 顺序、候选数及底座哈希一致。列为下一个窗口的首选正式评分版本。当前五次名额已使用，下一窗口北京时间 12 月 10 日 08:00。 [整链回执](../../data/references/075-wave60-0531-forward-listwise-visible-2026-12-10.json) · [正式提交记录](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions)
- 12 月 10 日 07:22（北京时间）用作业所有者读回精确 v1，44 个单元与待提交源码逐字一致，CSV 再次核对 400 个 ID、每行候选上限及 SHA-256。Kaggle 比赛接口确认 code-only、每日 5 次限制，12 月 9 日 UTC 的五次都已完成。
- Wave-60 v1 于 12 月 10 日 **08:49:32（北京时间）**正式提交，Kaggle 编号 **`59627478`**，读回状态 **`PENDING`**，公榜分数为空。当日剩余 **4** 次，先以这一份测同式重排的隐藏集效果。 [正式提交回执](../../data/references/075-wave60-0531-forward-listwise-submission-2026-12-10.json)

### Wave-62 · 候选概率模型的能量消融

- `qingyu1232` 私有断网 CPU v1 已受理。用 Wave-57 原始封存能量特征，固定 Wave-59 的候选、留出分组、骨架保护和换首预算，核对基线逐条相同后比较加入能量分差的收益。配对组在有两档采集时，原谱和错谱都用 Wave-57 同一次预测产生的分数。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave62-forward-listwise-energy) · [核分入口](sovereign_v92/build_listwise_energy_cpu.py)
- v1 完成（198 秒）。完整复现 Wave-59 的候选和选择；加入能量特征后正收益臂从 **+0.02074** 变为 **+0.01843**（16 次换首、9 道修正、1 道误降），相同 16 次预算的原模型 **+0.01997**。能量对相同预算基线的差为 **−0.00154**，95% 区间 `[−0.00971,+0.00721]`。配对真谱相对错谱 **+0.01382**，区间下界为零。当前推理继续使用 Wave-59 原模型。 [核分回执](../../data/references/075-wave62-forward-listwise-energy-2026-12-10.json)

### Wave-63 · 正负离子互补的组合回放

- 已打包 Wave-60 候选概率模型与 Wave-26 纯负离子合流的组合。两个来源 Notebook 去掉各自新增单元后共用的 43 个单元完全相同。组合运行时分别记录每阶段的输出哈希和实际换首对象，验证两路修改分开。`qingyu1232` 两个批次 T4 并发已用满，一次性临时脚本等待现有作业释放名额后发起回放。 [打包入口](sovereign_v92/build_0531_polarity_combined_notebook.py)
- Wave-56 释放名额后，组合 T4 v1 于 12 月 10 日 05:23（北京时间）受理并进入运行。一次性脚本已清理。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave63-0531-polarity-combined)
- v1 完成，直接读回并核对两路审计、组合审计与 400 行 CSV。正离子模型的权重哈希与 Wave-60 一致。可见的 12 道有效分子都受谱库保护，唯一跑到原生负离子打分的分子也未换首，组合输出与底座逐字节一致。正式评分先测单独的正离子模型，组合版本留作纯负离子增量对照。 [组合回执](../../data/references/075-wave63-0531-polarity-combined-visible-2026-12-10.json)
- 12 月 10 日 **08:55:19（北京时间）**正式提交精确 v1，编号 **`59627643`**，队伍列表读回 `PENDING`，剩余 **3** 次。实际读回的 Notebook 除加入纯负离子合流及审计的单元外与 `59627478` 相同，保留后者的正离子模型、代码及保护规则。两份隐藏集评分用于对照纯负离子合流。 [正式提交回执](../../data/references/075-wave63-0531-polarity-combined-submission-2026-12-10.json)

### Wave-64 · 纯负离子合流的整链末级核分

- `qingyu1232` 私有断网 CPU v1 已受理。固定历史 110 道 MassBank 来源留出题的推理列表、原 C34 短名单和 ICEBERG、GLACIER 实际分数。重建纯负离子谱的 v90 短名单，沿用前五共享候选交换、谱库和 Apex 保护，比较保留前向保护、单独解除该保护及打乱 v90 排名。封存所有换首先后再绑定规范身份。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave64-negative-rrf-terminal) · [核分入口](sovereign_v92/build_negative_rrf_terminal_cpu.py)
- v1 完成（57 秒）。读回验证了旧推理、C34 与前向分数哈希。110 道的纯负离子覆盖为 **0**，三个比较臂均零换首。这批数据没有提供新的负离子外部复验。 [核分回执](../../data/references/075-wave64-negative-rrf-terminal-2026-12-10.json)

### Wave-65 · 归档前向模型的连续分差

- `qingyu1232` 私有断网 CPU v1 已进入运行。固定 Wave-59 的候选、结构和骨架留出、ICEBERG/GLACIER 投票和原生谱特征。复现逐条提议后，比较加入两路已有前向模型的候选相对首位分差。等定额和正收益两种决策单列，错谱控制仅替换新增原生谱打分的实测查询，保留既有模型证据。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave65-listwise-forward-margins) · [核分入口](sovereign_v92/build_listwise_forward_margins_cpu.py)
- v1 核分完成（352 秒）。同为 14 次换首，正收益臂从 **+0.02074** 变成 **+0.01613**（修正 8 道、误降 1 道），差值 **−0.00461**，骨架 95% 区间跨零。配对真谱相对匹配错谱 **+0.00230**。继续使用 Wave-59 原有特征。 [核分回执](../../data/references/075-wave65-listwise-forward-margins-2026-12-10.json)

### Wave-66 · TTT-MS/MS 冻结候选的结构似然

- `zhuating` 私有断网 CPU v1 已受理。用作者 NPLIB1 权重和冻结的 Enveda 217 同式前五，以原首位的分子式和实测原生质子谱作为条件，对候选 SMILES 按 token 计算对数似然。复用同一查询谱的编码结果，比较实谱、`+0.213 Da` 移峰、实谱减移峰及近质量匹配错谱。所有换首提议在真值绑定前封存，比较臂使用相同 10% 换首预算。作者的模拟预训练暴露仍待核对。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave66-ttt-msms-candidate-likelihood) · [核分入口](sovereign_v92/build_ttt_msms_candidate_likelihood_cpu.py)
- v1 完成（528 秒）。208 道可用，205 道有匹配错谱。实谱以 22 次换首取得 **−0.03049**（零修正、9 道误降），移峰 **−0.02619**，实谱减移峰 **−0.05015**。配对真谱相对匹配错谱 **+0.02197**（95% 区间 `[+0.00160,+0.04500]`）。似然反映了一部分实谱信息，但当前换首会降低底座成绩。Wave-47 独立继续核对结构生成能否增加候选。 [核分回执](../../data/references/075-wave66-ttt-msms-candidate-likelihood-2026-12-10.json)

### Wave-67 · 配对错谱定标与剩余漏题归因

- `qingyu1232` 私有断网 CPU v1 已受理。固定 Wave-59 的推理特征、名单和骨架留出，在训练折增加配对约束，让真值相对同式对手在实谱下的优势高于匹配错谱。比较相同预算和正收益决策，并将尚未找回的同式前五真值按谱覆盖、挑战者选错、预计收益非正和换首预算归因。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave67-listwise-spectral-contrast) · [核分入口](sovereign_v92/build_listwise_spectral_contrast_cpu.py)
- v1 完成。正收益臂 **+0.01075**（17 次、8 道修正、3 道误降），同样 17 次时原模型 **+0.01997**，差值 **−0.00922**（骨架 95% 区间 `[−0.01869,−0.00219]`）。原模型的 50 道同式前五漏题均有原生谱打分，9 道已修正，20 道选了不同的挑战者，21 道选中真结构但预计收益非正。后续按这两类归因检验信号，正式候选保留 Wave-59。 [核分回执](../../data/references/075-wave67-listwise-spectral-contrast-2026-12-10.json)

### Wave-68 · TTT 似然对候选概率模型的增量

- `qingyu1232` 私有断网 CPU v1 已受理。复用 Wave-66 已封存的似然向量，给 Wave-59 的候选模型只增加一项相对首位的似然差。固定同式前五和骨架留出，核对原模型逐条提议一致。配对组仅替换 TTT 的实谱似然，保留其他模型的实谱特征，单独测量这路信号。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave68-listwise-ttt-likelihood) · [核分入口](sovereign_v92/build_listwise_ttt_likelihood_cpu.py)
- v1 在读取压缩似然前缺少 `zlib` 导入。已补齐固定特征的解包导入，v2 已受理，保持输入和核分口径。
- v2 完成（166 秒）。208 道可用题均读到 TTT 特征。加入似然后，正收益臂仍为 **+0.02074**，13 次换首修正 9 道、零误降。配对组用匹配错谱代替 TTT 实谱似然同分，现有结果支持保留原模型。 [核分回执](../../data/references/075-wave68-listwise-ttt-likelihood-2026-12-10.json)

### Wave-69 · 保留首位的同式候选重排

- `qingyu1232` 私有断网 CPU v1 已受理。先复现 Wave-59 的所有换首。对原模型保留首位的列表，按预计 MRR@25 收益重排第 2–5 位中的同式候选，保留跨式候选位置。比较完整重排、有限预算与只提升最优挑战者，配对实谱和错谱保持相同题数。对应 Wave-67 中选中真结构但预计换首收益非正的 21 道题，检验降低干预位置是否仍能提分。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave69-listwise-challenger-order) · [核分入口](sovereign_v92/build_listwise_challenger_order_cpu.py)
- v1 完成（220 秒）。保留原首位后再调整 20 道列表的第 2–5 位，增量 **−0.00192**；放开预算的增量 **−0.00276**。配对实谱与错谱的收益相同。正式候选沿用原有排序。 [核分回执](../../data/references/075-wave69-listwise-challenger-order-2026-12-10.json)

### Wave-70 · 独立估计原首位的可信度

- `qingyu1232` 私有断网 CPU v1 已受理。固定 Wave-59 的输入及独立骨架折，先估计原首位正确的概率，再估计原首位错误时各同式挑战者及候选缺失的概率。分别比较只使用新首位概率和同时更新挑战者概率，保留同预算错谱对照。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave70-listwise-incumbent-confidence) · [核分入口](sovereign_v92/build_listwise_incumbent_confidence_cpu.py)
- v1 完成（148 秒），换首计划通过哈希核验。两个 Enveda 骨架留出共 217 题，同样换首 14 道时，独立首位置信度的 MRR@25 增量为 **+0.00845**（6 升 2 降），Wave-59 为 **+0.02074**（9 升 0 降）。同时更换挑战者概率的 16 道换首增量为 **+0.00230**，原模型同预算为 **+0.00384**。保留 Wave-59 模型用于正式验证。 [核分回执](../../data/references/075-wave70-listwise-incumbent-confidence-2026-12-10.json)

### Wave-71 · TTT 分子式生成失败定位

- `zhuating` 私有断网 CPU v1 已受理。从 Wave-47 的固定漏题选 6 道，比较作者原解码与分子式约束解码，并保留约束解码的匹配错谱。记录公式输入超词表、空输出、结构解析、分子式匹配和 ±10 ppm 保留数，先封存结构再核对真值。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave71-ttt-formula-decoder-diagnostic) · [核分入口](sovereign_v92/build_ttt_msms_formula_diagnostic_cpu.py)
- v1 完成（1,706 秒），封存候选摘要与回执哈希一致。原解码的 48 条实谱 beam 有 12 条可解析、0 条符合给定式。作者约束只生成 1 条可解析结构，该结构符合给定式和实测 ±10 ppm、身份不匹配；48 条约束错谱 beam 均无法解析。输入公式均无超词表。此次瓶颈发生在结构解码与分子式匹配阶段，作者约束没有补回真值，原始基准正对照仍在运行。 [解码诊断回执](../../data/references/075-wave71-ttt-formula-decoder-diagnostic-2026-12-10.json)

### Wave-72 · TTT 原始留出谱正对照

- `zhuating` 私有 CPU v1 已受理，联网只取耶拿大学发布的 CANOPUS 公共原始谱。按作者 NPLIB1-Full 的名单和处理口径，固定抽取 24 个训练和验证未见的 `[M+H]+` 身份，每个身份用一条实测谱。沿用 Wave-47 的权重和分子式过滤，按真值式解码 8 条 beam，封存结构后报告同式候选覆盖和精确命中。该作业用于验证模型在作者基准上的解码表现，无比赛输入。 [原始谱来源](https://bio.informatik.uni-jena.de/data/) · [作者复现说明](https://github.com/rxn4chemistry/MultimodalAnalytical/tree/f12f4772a468b857ebc7c20718323b9a53a6be93#pre-trained-checkpoints) · [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave72-ttt-nplib1-reference-control) · [核分入口](sovereign_v92/build_ttt_msms_nplib1_control_cpu.py)
- v1 完成（3,027 秒），从 1,398 个符合条件的原始留出身份中固定抽取的 24 道全部跑完。每题 8 条 beam 下给定式候选与精确结构命中均为 **0/24**，封存候选哈希一致。作者公式拒采样默认使用 50 条 beam，因此当前小预算 CPU 回放尚未复现原基准，Enveda 的零召回不能单独归因于谱域迁移。 [正对照回执](../../data/references/075-wave72-ttt-nplib1-reference-control-2026-12-10.json) · [作者预测入口](https://github.com/rxn4chemistry/MultimodalAnalytical/blob/f12f4772a468b857ebc7c20718323b9a53a6be93/src/analytical_fm/cli/predict.py)

### Wave-73 · 正收益换首写回

- `qingyu1232` 私有断网 CPU v1 已受理。固定 Wave-59 独立折封存的全部 14 道正收益提议，从历史留出归档重建候选、实测谱和已有 ICEBERG/GLACIER 证据。接入 Wave-60 实际 Notebook 单元，启用正式重跑的写回分支，逐行比较换首位置、其余候选、行序和文件哈希。该回放专门检查写入行为，使用全开发集拟合版本和历史留出底座。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave73-0531-forward-writeback) · [回放入口](sovereign_v92/build_0531_forward_writeback_replay.py)
- v1 读取归档时退出，回放名单与原运行器的变量同名。已改用独立变量并推送 v2，Wave-60 单元和 14 道盲排名单的源哈希一致。
- v2 完成。14 道均有两路原有模型输出，ICEBERG 2.1 完成 113 个采集条件，生成 11 个正收益提议。按定额实际写回 2 次，逐行验证只有应交换的两个位置变化，最终文件与审计哈希一致。此处核对正式分支的写入行为，隐藏集收益以正式评分为准。 [写回回执](../../data/references/075-wave73-0531-forward-writeback-2026-12-10.json)

### Wave-74 与 Wave-75 · PubChem 公共快照覆盖

- 逐分子外部查询方案被自动审批拦截，理由是会将留出结构发送到外部服务。Wave-74 v1 已启动，仅下载 PubChem 官方发布的完整 CID–InChIKey 和 CID–SMILES 压缩表，记录发布元数据和文件 SHA-256，无比赛输入。随后在 Wave-75 断网环境中，以原快照缺失的 7 道和原快照命中的 4 道为对照，按原始及规范化 InChIKey 前缀提议 CID，再用竞赛身份、分子式和实测 ±10 ppm 验证。前缀过滤得到覆盖下界。一次性临时脚本在公共档案回执完整后启动断网核分。 [公共档案](https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/) · [下载作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave74-pubchem-bulk-assets) · [断网核分入口](sovereign_v92/build_pubchem_bulk_coverage_cpu.py)
- Wave-74 v1 完成，读回 12 月 9 日版两份全量档案的长度和哈希，压缩后共 8,883,519,461 字节。Wave-75 v1 于 12 月 10 日 06:17（北京时间）受理，看守脚本已清理。 [档案回执](../../data/references/075-wave74-pubchem-bulk-assets-2026-12-10.json) · [断网核分作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave75-pubchem-bulk-coverage)
- Wave-75 v1 完成（399 秒），完整扫描两份约 1.251 亿条的档案。旧目录缺失的 7 道中确认 **2 道**存在规范身份相同且进入实测 ±10 ppm 窗的结构，4 道原命中对照全部复现。两条 CID 都小于已知 11 月 28 日档案的最大 CID，尚未证实它们何时进入全量库。已证实的是全量公开库相对比赛旧索引的覆盖差异，盲排能否召回这两道仍待验证。 [断网核分回执](../../data/references/075-wave75-pubchem-bulk-coverage-2026-12-10.json)

### Wave-76 · 同式候选预测谱的可区分度

- `qingyu1232` 私有断网 CPU v1 已受理。复跑 Wave-33 的 2,102 个固定前向条件，要求原候选、谱条件及实谱和错谱分数与封存产物一致。新特征用候选两两预测谱的熵相似度，校正它们对同一实谱的分差。在 Wave-59 独立骨架折保留原特征，只多拟合这一项。配对错谱只替换新增项，保持原模型的实谱证据，再按相同换首预算核分。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave76-listwise-spectral-separation) · [核分入口](sovereign_v92/build_listwise_spectral_separation_cpu.py)
- v1 完成（1,736 秒），2,102 个条件的原谱匹配分数逐值重现。Enveda 217 同样换首 18 道时，加入可区分度特征的 MRR@25 增量为 **+0.01075**（8 升 3 降），原模型为 **+0.01997**，差 **−0.00922**（95% 骨架区间 `[−0.01905,−0.00220]`）。新增项真谱和错谱对照也未显示改善。正式验证继续使用 Wave-60 原模型。 [核分回执](../../data/references/075-wave76-listwise-spectral-separation-2026-12-10.json)

### Wave-77 · FragHub2 十二月版来源核验

- `zhuating` 私有 CPU v1 已受理，校验 Zenodo 发布的正负两份 CSV 压缩包和内部表头。该合并版含约 419 万条正离子和 133 万条负离子实测谱，来源包含 Enveda 数据。先检查逐谱原始来源、许可及采集元数据能否支持独立谱库归因，再按来源及近复制排除规则决定可进入检索的范围。本次只处理公开发布物。 [Zenodo 发布](https://zenodo.org/records/25008141) · [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave77-fraghub2-release) · [复现入口](sovereign_v92/build_fraghub2_release_cpu.py)
- v1 完成（178 秒），两份压缩包共 5,151,495,497 字节，发布 MD5 与实际 SHA-256 已封存。两表均有 `DATABASE_NAME`、`FILENAME`、`SPECTRUMID` 和采集字段；正离子样本出现 MS1 记录，后续明确按行筛选 MS2。 [来源回执](../../data/references/075-wave77-fraghub2-release-2026-12-10.json)

### Wave-78 · FragHub2 中可追溯的 MSnLib 检索

- `zhuating` 私有断网 CPU v2 已受理。按原始谱库名、单次采集 USI、实测 MS2 标志、同加合物和 ±10 ppm 过滤，复用谱库近复制屏蔽。在 217 道 Enveda 留出题上先封存实谱与移峰候选，再按固定相似度门槛核算首位或第 5 位插入。v1 跨账号挂载缺少旧底座，v2 从已校验归档只内嵌原候选身份顺序及保护标志。 [MSnLib 发布](https://zenodo.org/records/21105617) · [检索作业](https://www.kaggle.com/code/zhuating/enveda-075-wave78-fraghub2-msnlib-retrieval) · [核分入口](sovereign_v92/build_fraghub2_msnlib_retrieval_cpu.py)
- v2 完成。合并版标为 MSnLib 的 456,910 条正谱和 281,450 条负谱均未通过单次采集来源判定，零条进入打分。发布表另有 2,478,582 条谱未标谱库名。这次结果说明合并表的字段不足以核验这一条检索链。 [来源核分回执](../../data/references/075-wave78-fraghub2-msnlib-retrieval-2026-12-10.json)

### Wave-79 · 全量 PubChem 的表外候选盲排

- `qingyu1232` 私有断网 CPU v1 已受理。按 217 道留出题的冻结前五取最多三个预测式，用全量 CID–InChIKey 与 CID–SMILES 构造实测 ±10 ppm 候选，先排除旧质量窗内完全相同的 SMILES 字符串。以候选和原同式结构的 Morgan 近邻或固定 CID 哈希各保留 96 个以内，交由原 v90 权重用实谱和匹配错谱排序。去重按竞赛规范身份，封存后核算新进前 25 和第 5 位插入增量。真实式和 Wave-75 找到的 CID 均未作为提议输入。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave79-pubchem-delta-blind-rank) · [核分入口](sovereign_v92/build_pubchem_delta_blind_rank_cpu.py)
- v1 完成（1,725 秒），核验 217 条盲封结果。Morgan 近邻臂新增 7 道真结构进入前 25，第 5 位插入实际补回 2 道，MRR 增量 +0.00124。等预算 CID 哈希臂为 1 道、1 道、+0.00032。216 道配对错谱的近邻臂有 5 道新增前 25、0 道实际补回，MRR −0.00061。两道实际补回都在 E18096，E180121 的净变化为 −0.00053。保留召回证据，当前不占正式提交名额。 [核分回执](../../data/references/075-wave79-pubchem-delta-blind-rank-2026-12-10.json)

### Wave-80 与 Wave-81 · MSnLib 作者原始谱检索

- `zhuating` 私有 CPU Wave-80 v1 已受理，直接下载作者公开的 18 份 MGF，按原发布大小和 MD5 校验，并记录 SHA-256。Wave-81 使用原始单次采集类型、scan 编号及原始文件或 USI 判断是否为原生实测 MS2，按 Wave-78 的原候选、近复制屏蔽、移峰和插入门槛核分。 [作者发布](https://zenodo.org/records/21105617) · [下载作业](https://www.kaggle.com/code/zhuating/enveda-075-wave80-msnlib-direct-assets) · [断网核分入口](sovereign_v92/build_msnlib_direct_retrieval_cpu.py)
- 一次性临时脚本已启动，18 份原始文件的公有清单读回后发起 Wave-81 私有断网核分。
- Wave-80 v1 完成（1,202 秒），18 份正负离子 MGF 共 1,185,900,406 字节，与作者发布的大小及 MD5 全部一致。Wave-81 v1 已受理，临时脚本已清理。 [档案回执](../../data/references/075-wave80-msnlib-direct-assets-2026-12-10.json) · [断网检索](https://www.kaggle.com/code/zhuating/enveda-075-wave81-msnlib-direct-retrieval)
- Wave-81 v1 完成（191 秒）。保留 239,817 个原生单次 MS2 谱，质量窗内核分 7,778 个谱，217 道结构留出题中有 213 道获得候选。正确结构首位 0 题，高置信插入 0 题，MRR 维持 0.70825。v2 已受理，在揭示标签之前封存完整候选名次与被近复制规则排除的结构，追查真结构覆盖。 [v1 核分回执](../../data/references/075-wave81-msnlib-direct-retrieval-2026-12-10.json)
- v2 完成（180 秒），原提议与 v1 逐字一致。217 道留出题共 2,971 个实谱候选结构与查询配对，真结构覆盖为 **0**，近复制规则排除的真结构也为 **0**。现有加合物及质量窗下没有可供换首的真结构，停止接入此库到正式候选。 [完整覆盖回执](../../data/references/075-wave81-msnlib-direct-coverage-2026-12-10.json)

### Wave-82 · TTT 分子式填充与谱图位置编码

- `zhuating` 私有 CPU v1 已受理，只用作者公开语料。作者模型先拼接分子式与谱图 embedding 再加位置编码。Wave-72 按每四题计算分子式填充长度，作者 DataModule 从其第一个数据分片计算固定长度。本次按公开训练分折重建作者口径，保持谱图 token、权重和目标结构不变，配对比较 24 道原始留出题的每 token 结构对数似然，并复解码固定前 8 道，每题 8 条 beam。按 Wave-72 校验数据和输出哈希。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave82-ttt-formula-padding) · [复验入口](sovereign_v92/build_ttt_msms_formula_padding_cpu.py)
- v1 完成（1,601 秒）。用 14,897 条作者训练记录重建分子式长度 **14**，旧回放长度为 11 或 12。24 道中有 16 道的真结构 token 平均对数似然改善，整体变化 **+0.01642**。前 8 道共 64 条 beam，17 条可解析，给定分子式和精确结构均 **0/8**。此对照只验证填充的影响，当前生成输出不接入正式提交。 [复验回执](../../data/references/075-wave82-ttt-formula-padding-2026-12-10.json)

### Wave-83 · 碰撞能量变化下的碎片响应

- `qingyu1232` 私有断网 CPU v1 已受理。复用 Wave-57 同一仪器的两档实测谱及 2,062 个固定 ICEBERG 预测条件，将同一碎片的归一化强度变化方向作为一项新特征。固定 Wave-59 同式前五、结构和骨架隔离、预计正收益及等量换首预算。配对错谱的两档来自同一独立供体，只替换新增特征。核分先复现原能量相似度与 Wave-59 的逐条换首。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave83-listwise-fragment-response) · [核分入口](sovereign_v92/build_listwise_fragment_response_cpu.py)
- v1 完成 2,062 个预测条件，核对 E180121 单题时与封存 Wave-57 分数不一致，未进入排名核分。v2 已受理，保留原 `1e−5` 容差，逐题统计不一致范围，仅为通过对照的题加入碎片响应，并将预测谱先封存以便复算。
- v2 完成（1,718 秒），已校验预测谱、封存特征和换首计划。在 199 道有双档参考的 Enveda 题中，187 道复现原分数并计入响应，181 道还有独立同供体错谱。等量的 14 次正收益换首与 Wave-59 同为 **+0.02074**，对原模型增量 **0**，配对错谱同分。继续采用已经正式提交的 Wave-60。 [核分回执](../../data/references/075-wave83-listwise-fragment-response-2026-12-10.json)

### Wave-84 · TTT 作者默认 beam 预算

- `zhuating` 私有 T4 v1 已受理，只用作者公开 NPLIB1 原始谱。固定 Wave-72 的 24 道留出谱、Wave-82 的长度 14 及同一 checkpoint，在同一张 GPU 上分别解码 8 和作者公式拒采样默认的 50 条 beam。封存同分子式候选后再核算精确身份、Top-1 和 Top-10，区分束宽和 CPU/GPU 变化。 [Kaggle 作业](https://www.kaggle.com/code/zhuating/enveda-075-wave84-ttt-nplib1-author-beams) · [核分入口](sovereign_v92/build_ttt_msms_beam_control_gpu.py)
- v1 已完成 CUDA wheel 安装，在读取缺少 `hashes` 字段的 pip 回执时退出，未进入解码。v2 已受理，下载后计算并记录每份 wheel 的 SHA-256，再禁用索引安装到隔离目录。解码权重、样本及两档预算不变。
- v2 已在 **Tesla T4** 进入模型解码，已完成前 12 道的 8 条 beam。仍待两档预算的整组核分。
- v2 完成（708 秒），已核验两档同一 24 道名单、CUDA 版本和候选哈希。8 和 50 条 beam 分别产生 42 和 302 个可解析结构，符合给定式的题均为 **0/24**，精确身份均为 **0/24**。扩大束宽未使当前流程复现公开正对照，TTT 生成不接入正式候选。 [两档核分回执](../../data/references/075-wave84-ttt-nplib1-author-beams-2026-12-10.json)

### Wave-85 · 用候选特有碎片峰重排

- `qingyu1232` 私有断网 CPU v1 已受理。按哈希复用 Wave-83 的 2,062 组预测谱与逐题复现名单。将实谱峰的证据写成单候选相对同式候选平均预测强度的平滑对数似然比。固定 Wave-59 候选、骨架留出和等量换首，仅替换这一项额外谱证据做同供体错谱对照。无新增模型推理请求。 [Kaggle 作业](https://www.kaggle.com/code/qingyu1232/enveda-075-wave85-listwise-fragment-likelihood) · [核分入口](sovereign_v92/build_listwise_fragment_likelihood_cpu.py)

### 近期公开候选对照

- 读回 `listenj` 的两份 v1。43 个单元中 42 个逐字相同，唯一差异是 C2 的 a 臂换首上限 8→30，队内已复现的 0.531 上限为 15。另读回 `adityaraj0612` Exp495 v1，增加了 DreaMS、碎片及 DN 生成，并改变前置融合配置；三份版本均缺少可核实的独立提分回执。当前正式验证基于 Wave-60。 [C2 cap 8](https://www.kaggle.com/code/listenj/casmi26-s2cap8) · [C2 cap 30](https://www.kaggle.com/code/listenj/casmi26-s2cap30) · [Exp495](https://www.kaggle.com/code/adityaraj0612/casmi26-exp495-super-dreams-frag-dn)
- Spec2Formula 公开推理代码和 MassBank 核分材料，权重与训练先验未发布。参考模型仅支持 `[M+H]+`、前体 m/z 小于 500，并使用原生 NCE；Enveda 目前保留可直接验证的分子式来源。MS-GPT 作者当前发布使用修正的 MIST 编码器，给定式协议下 NPLIB1 Top-1/10 为 17.09%/27.59%，MassSpecGym 为 10.22%/13.21%；不能直接沿用旧版摘要或当成比赛召回率。 [Spec2Formula](https://github.com/wangrss/Spec2Formula) · [MS-GPT 作者结果](https://github.com/VIKI623/MS-GPT#results)
- 最新公开读回未提供可复核的高分替代。`guiwuer` 的两个 v1 标题分别含 `550` 和 `535`，代码正文给出的是较早的 0.509/0.505 结果或 0.515+ 目标。`banany338` 的 v6 源码已使用 3/4 模型同向与 cap 40，作者表格仍将这一组合标为待出分。 [550 v1](https://www.kaggle.com/code/guiwuer/casmi26-kz550apex-sov) · [535 v1](https://www.kaggle.com/code/guiwuer/casmi26-kz535-nlrrf) · [C2 消融](https://www.kaggle.com/code/banany338/casmi26-0-531-explained-small-experiments)
- 主办方要求最终方案提供中间产物的原训练或生成代码以及许可数据，允许合理性能误差。12 月 9 日关于 V80 与 scorer-v2 缺失历史运行记录的追问仍未获答复。Wave-60 的 44 个单元及输入名已核验，遗留公开组件的可重建证据需随最终版本逐项确认。MassSpecGym 训练的 ICEBERG 与 GLACIER 有主办方明确答复。 [12 月 7 日答复与后续](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/762314) · [MassSpecGym 权重说明](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761105)

### Wave-1 至 Wave-7 · 历史结果

- 12 月 2 日（北京时间 `12-03 08:00` 重置前）**5/5 名额已全部投出（Wave-1 2 笔 + Wave-2 3 笔 Sovereign v92 正交组合）**：① Wave-1 `59236223`（`0.511`）、`59236230`（`0.505`）验证停用 `train.parquet`-only 二阶段 `v90` 直接替换；② **Wave-2 槽位 4 `59260675`（`07i`：`NLC + Analog v1 + VT×Agree + tail4 + H1N1 + ICE+GL v2 + D2c + SDR 0.15 + xfm_bayes(v90_benchmark)`）已 `COMPLETE` 出分 `0.514`（追平队内最高）**；③ **Wave-2 槽位 3 `59262223`（`07h`：零 `Analog` / 零 `v90/v91` 干净对照锚点）已 `COMPLETE` 出分 `0.510`（较 `59260675` 与 `59190641` 低 `-0.004`，即 `Analog v1/VT×Agree + xfm_bayes(v90_benchmark)` 相对 `07h` 带来 `+0.004` 净增，同时 `07h` 所含 `NLC/tail4/H1N1/xfm_v1_v80` 相对裸 `Exp355` 存在 `-0.004` 回撤待拆因）**；④ **Wave-2 槽位 5 `59274738`（`07j-v91`：无 `H1N1` 全 5 面板正对冲 + `xfm_bayes(Scorer v91)`）已于 `23:33:05 UTC`（北京 `07:33:05`，日重置前 ~27 分钟）完成快速校验并正式提交，当前 `PENDING`**。离线 `Scorer v91` 零 GPU 五面板盲测显示 `07j + v91` 在严格零泄漏 `E180` 留出（n=217）上较 `v90_benchmark` 净增 `+0.006144`（2 升 0 降），五面板总分 `0.650423`（`+0.008652`，5/5 面板全正）。 [Wave-2 提交回执](../../data/references/075-sovereign-wave2-submissions-2026-12-02.json) · [Scorer v91 五面板对照](../../data/references/075-scorer-v91-vs-v90-5panel-2026-12-03.json)
- 12 月 2 日研究主线明细：Wave-1 精确因果归因查明 `v90-Full/v90-B` 二阶段无验证早停盲训 80/57 轮且缺外部谱库覆盖，覆写 Cell 10 `neural_candidate_features.parquet` 同时污染 Cell 12/15，并压缩了 `v1`（0.50→0.05）、`x1full`（0.375→0.10）与 `ICE+GL`（0.50→0.375）。已正式停用 `train.parquet`-only 二阶段 `v90` 直接替换，Wave-2 转向 **可归因 `V66AG (0.517)` 生物转化 Analog×VT 一致性 + `Exp378/382 (0.516)` NLC/H1N1 门控 ICE+GL v2/SDR + F1 跨式贝叶斯后置重排** 的首次正交大统一。**G2 五面板严格零泄漏消融已完成（`N=471`, `jiyujia` 4 核 CPU，`075-sovereign-v92-five-panel-ablation-2026-12-02.json`）**：① `E180X 1.1` 在 `PK64` 掉 `-0.5649`、总分 **`-0.075434`（44 破 1 修）**，**坚决禁用**（锁定 `E180X 1.0`）；② `dennis6886` `vt_tail_restore(k=4)` **置于 ICE+GL 前** 净增 **`+0.002160`**（CI `[+0.00008, +0.00557]`，置于后方则 `-0.000830`）；③ `SDR` 取 **`blend=0.15`** 净增 `+0.000446`（`blend=0.25` 触发 `max_shift>3` 回退）；④ `arm2c_xfm_tanh2_r1m2` 在 `Exp382 + tail4` 之上呈现**超加性**边际 **`+0.006589`（CI `[+0.00191, +0.01218]`，Top-1 `5 fix / 0 broken`）**，将 `H1N1` 对 `PK64` 的 `-0.0218` 回撤救回至 `-0.0013` 同时保留 `RK80 +0.0573`，五面板总冠军 **`07i`** 达 **`0.654631`（`+0.012860`，4 面板创历史新高 `0.757404 (+0.015488)`）**；⑤ 无 `H1N1` 的全 5 面板严格正对冲 **`07j`** 达 **`0.647605`（`+0.005834`, 5/5 面板全正, OOL327 `+0.00654`, 4 fix / 0 broken）**；零额外模型的 `07h`（`v1+v80` 驱动 `xfm_r1m2`）亦达 `+0.009392`（4 面板 `0.755294`）。 [Wave-1 59236223/59236230 归因](../../data/references/075-clean-v90-wave1-submissions-2026-12-02.json) · [Sovereign 5面板消融](../../data/references/075-sovereign-v92-five-panel-ablation-2026-12-02.json) · [Mega-v90 59219271](../../data/references/075-mega-v90-formal-submission-2026-12-02.json) · [Exp355 全开 0.514](../../data/references/075-exp355-producer-vt-formal-2026-12-01.json) · [复现版 0.512](../../data/references/075-v80-parent-parallel-formal-2026-12-01.json) · [VT 回退 0.512](../../data/references/075-v80-parent-checkpoint-fallback-formal-2026-12-01.json)

- **Phase-6A/B 五面板 CPU 消融全验证与 Codex #1 统一跨式更新（`0.00h` GPU，`zhuating/enveda-075-phase6a-5panel-cpu` v4，2026-12-03）**：55 组对照实测通过 `SHUF_PHYS` 洗牌物理负对照（`C2g` `-0.000463` 低于 `C2a`、`C1g` 消除 97.5% 实增、`C0c` `E217 -0.000894`）与错谱对照，证实去 `NLC` + 缺省感知 `ICE+GL` 前向物理跨式贝叶斯因子（`rho > 0`）带来全 5 面板无一例外净增：① **`D3c`**（去 `NLC` + 铁律一门控 `H1N1 s=1.0` + 双路 `0.75*v91 + 0.25*v90` + `rho=1.0`）五面板达 **`0.661867`（较 `Exp355 +0.020097`、`11 升 0 降`；较 Slot #5 `+0.011445` CI `[+0.004977, +0.018848]`）**，零泄漏 `E217=0.718151`；② **100% 全 471 题严格零泄漏 `D4b`**（纯 `v90_benchmark` + 门控 `H1N1 s=1.0` + `rho=1.0`）达 **`0.661152`（`+0.019381`、`11 升 0 降`；5 折 LOPO CV `4/5` 折选中并达 `0.657861`, `+0.016091`）**；③ 纯零泄漏 **`C1e`**（无 `H1N1`、纯 `v90_benchmark` + `rho=1.5`）达 **`0.660121`、`E217=0.718491`**。 [Phase-6A/B 五面板报告](../../data/references/075-phase6a-5panel-cpu-2026-12-03.json)
- **12 月 3 日 Wave-3（Day-3 首轮 2/5 槽位）已出分**：① Slot #1 `59282227`（`zhuating/enveda-075-sovereign-v93a-d3c-fast/1`，`D3c`）**`0.519`**；② Slot #2 `59282672`（`zhuating/enveda-075-sovereign-v93b-c1e-fast/1`，严格零泄漏 `C1e`）**`0.520`**（追平队内最高）。校准结论：**严格零泄漏 `E217` 比 `RK80/MB110` 更贴近真实 LB**，`H1N1 s=1.0` 流行度重排在真实 LB 上 `-0.001`；离线→LB 传导很弱（`D3c` 离线 `+0.0201` → LB 仅 `+0.005`）。 [Wave-3 提交回执](../../data/references/075-sovereign-wave3-submissions-2026-12-03.json)
- **12 月 6 日 Wave-4（公开底座升级，进行中）**：审计确认公开链已从 `0.514` 推进到 **0.526**——`V66AG 0.517` → 合并版 `0.521` → `banany338 0.522`（ICE/GL rank-1 lock）→ `omerfarukmerey 0.524`（弱层 STRAT，150 赞）→ `jnliang e160 / ozertuu 0.526`（6 范式全极性神经-物理融合 + 选择性重排，23 个输入全公开）。新前沿为 **DreaMS 谱嵌入**（`guiwuer` 的 `k520→k522→k523→k524→kz530→kz532→kz533→kz534` 命名序列高度疑似按 LB 递增，但 notebook 内无显式声明，按未核实处理）；`hukumjailer` 的 DreaMS-GINE / Forward-MS2 / GLACIER 模型族只有训练 kernel、无推理链，短期不可复用；榜首队伍（0.575 等）均未公开 kernel。**关键机制发现**：Kaggle 允许 `competitions submit -k <他人公开 kernel> -v <已完成版本>`，公开最优版本可零等待直提，无需本地复现排队。已据此提交 3 笔（均 `PENDING`，隐藏重跑出分中）：`59438391`（公开 0.526）、`59438417`（kz530）、`59438520`（kz532）。同时在 Kaggle T4 上运行 `kz534` 原样复现与 `0.526 底座 + 我们的 v90 跨式贝叶斯`，并排队 9 个增强变体（rank-1 硬锁、双打分器 v90+v91、DreaMS 参数扫描、**CondDP 深池**、6P+DreaMS 组合）。关键边界：公开管线产出 `frozen_candidate_evidence.parquet` 与 `effective_query_spectra.parquet`，但**不产出** ICE/GL 分数文件，故我们 v96 的 iso 物理项在公开底座上失效，当前增强等价于纯 v90 神经贝叶斯。 [Wave-4 运行回执](../../data/references/075-wave4-public0526-runs-2026-12-06.json)
- **12 月 7 日 Wave-4 实测出分与 Wave-5 修复（进行中）**：三笔直提全部 `COMPLETE`——`59438391`（公开 `jnliang e160` 原版）**`0.526`**，**打破 `0.520` 平台成为队内新高**；`59438417`（`guiwuer kz530 dreamsfuse2`）**`0.505`**；`59438520`（`guiwuer kz532 dreamsunion`）**`0.458`**。**两条负结论**：① `guiwuer` 的 `kzNNN` 编号**并不随 LB 单调递增**（`kz530=0.505` → `kz532=0.458`），此前"命名序列疑似按 LB 递增"的假设被实测否定；② DreaMS 线作为独立公开 notebook 明显弱于 `0.526` 底座。此前记录的 `guiwuer/casmi26-kz533-dreamsfuse3` 与 `kz534-dreamsppm` 两个 slug 实际不存在（`kernels.get` 权限拒绝），真实序列为 `kz530 / kz532 / kz536-e448-dreams / kz540-a526 / kz544-fptrain`。**我们 4 个「0.526 底座 + 我们的贝叶斯」变体全部 `ERROR` 的根因已定位并修复**：075 模块解包细胞写成 `for _dst, _payload in {dict}:`，**漏了 `.items()`**，实际在解包 key 字符串并抛 `ValueError: too many values to unpack`，同一细胞末尾还引用了未定义变量；修复后所有 apply 细胞统一加 `try/except`（失败则降级保留底座 `submission.csv` 并落地 `075_xfm_status.json` 诊断），末尾 `assert` 改为非致命（隐藏重跑行数不保证为 400）。另一处缺陷：`qingyu1232/enveda-075-kz534-repro` 虽 `COMPLETE` 但只产出 `baseline_submission.csv`（`execution_receipt.json`：`is_full_run=false`、`processed_molecules=12`），不可提交。已重推 `zhuating/enveda-075-pub0526-xfm-v90` v3（`0.526` 底座 + 我们的跨式贝叶斯 `C1e`）与 `qingyu1232/enveda-075-pub0526-dreams-xfm-dual` v1，并由 `/tmp/wait_submit.sh` 守护完成即自动核验提交。
- **12 月 7 日公开消融情报与策略调整**：`alexchilton/casmi26-0-526-what-moved-the-board-79-arms`（113 赞，公开全部 230 次提交历史）给出三条硬结论：① **在固定底座上做单旋钮改动，79 个臂里只有 5 个增益 >+0.002，最大 +0.006，42 个下跌，最大 -0.047**；② **"守卫叠守卫不加分"**（rank-1 锁叠在 STRAT 上得 `0.523`，比 STRAT 单独低 `0.001`；Pair23 叠在锁后 `+0.000`）；③ **逐字复制不一定同分**——`dennis6886` 的 parent-spectrum notebook（页面 0.515）在他人账号上两次得 `0.497`，因为它**按墙钟时间决定跑哪些后期阶段**。已核实 `0.526` 底座与 `dennis V12` 底座都带墙钟预算（`P5_TAIL_BUDGET_S=5400`、`FR325_BUDGET_S=2400`、`ANALOG_LOOP_CAP_S=2700` 以及以 notebook 启动时刻为基准的 `ANALOG_END_HOURS` 绝对截止），较慢的重跑会静默丢阶段。**据此调整策略**：在三条叠加我们贝叶斯的作业之外，追加一条**不加任何 075 增量的干净 `dennis6886 V12` 复现**（42 个原始细胞、无额外挂载），用于在不暴露叠加风险的前提下锁定作者声称的 `0.527`。
- **12 月 7 日 Wave-5 正式提交（2 笔，已受理）**：`59482050`（`zhuating/enveda-075-pub0526-xfm-v90` v3，公开 `0.526` 底座 + 我们的跨式贝叶斯 `C1e`；审计 `ok=true`，打分器成功挂载于 `/kaggle/input/notebooks/qingyu1232/enveda-075-scorer-v90-benchmark/v90_benchmark`，可见占位集上 12 个分子全被铁律锁定故 `changed_mols=0`，重排只在隐藏重跑时生效）与 `59482044`（`qingyu1232/enveda-075-dref12-xfm-conddp-q` v1，`dennis6886 V12` + 贝叶斯 + CondDP）。**两条运维结论**：① 此前"直提要求运行新鲜"的解释**已被推翻并撤回**——真正原因是 `zhuating` / `qingyu1232` 两个 CLI 令牌在 12-07 的所有 `CreateCodeSubmission` 一律返回 400（含我们自己的未改动 `0.526` fork 对照组），改用 **Kaggle MCP `create_code_competition_submission`**（另一个已参赛账号）后立即成功；文件来源、文件名、版本号、隐私与运行新鲜度均已逐一排除。② 变体笔记本里打包的 `xfm_bayes_post.py` 是**不支持 CondDP 的旧版**，导致两条 CondDP 变体抛 `TypeError` 并被安全包装降级为底座原列表（因此 `59482044` 实际是干净 V12 复现的测量）；已用仓库新版模块（`60295` 字节，`sha256 7726599593986117`）重新打包并推送 `qingyu1232/enveda-075-pub0526-conddp2-v90`，与 `zhuating/enveda-075-dref12-clean` 仍在跑。
- **12 月 8 日 Wave-6：公开链推进到 0.531，已提交 4 笔**。实测确认 `59482044`（`dennis6886 V12`）**`0.527` 队内新高**；`59482050`（公开 `0.526` 底座 + 我们的贝叶斯）**恰为 `0.526`，我们的跨式贝叶斯在公开底座上不迁移**。公开链的真实阶梯为：`jnliang e160` **0.526** → analog `TOP_NEIGHBOURS` 8→12 **0.527** → `sanpier` 的**神经 rank-1 交换**（在 ICEBERG/GLACIER 均无分的列表上，若四个神经打分器一致把某同式候选排在首位之前，则交换 rank 1，按一致边际取最大的若干条）**0.531**。据此提交：`59518272`（我们自己的干净 V12 复现）、`59518318`（`ozertuu` 0.531 fork v237）、`59518376`（`jnliang e167` 逐字复现，作者自验 0.531）、`59518380`（`sanpier` 原版 v1；其 v2 为仅文档版本、无输出文件，故必须用 v1）。**关键运维事实**：① `zhuating` / `qingyu1232` 两个 CLI 令牌 12-07 的所有 `CreateCodeSubmission` 一律 400（含我们自己的未改动 0.526 fork 对照组），改用 **Kaggle MCP `create_code_competition_submission`** 后全部成功；② 仅文档版本没有输出文件，API 会回 `Did not find provided Notebook Output File`，必须提交真正出分的那一版。
- **12 月 9 日 Wave-7 全部实测：0.531 是这条管线的平台期**。四条变体结果：`cap15` **0.531**、`cap25` **0.531**、`cap30` **0.531**、`arm b`（ICE-覆盖列表）**0.527**。结论有三层：① **把我们的 `Scorer v90` 加成第 5 个神经投票者不带来增益**（cap 15 隔离版与底座同分，说明要求 v90 也一致并没有筛掉任何错误交换）；② **交换次数不是杠杆**——cap 15/20/25/30 全部落在 0.531；③ **arm b 明确更差**（-0.004），印证原作者"ICE/GL 覆盖列表的首位更准"的判断，在这类列表上做交换是负收益。加上公开消融"79 个单旋钮臂只有 5 个增益 >+0.002"的统计，**0.531 之后需要的是新信号而不是调参**。队内最好保持 **0.531**（`59518380`/`59518376`/`59518318`/`59518441` 四笔独立复现）。既然公开链靠的是"神经 rank-1 交换"而不是同式组内重排，我们把 `Scorer v90` 作为**第 5 个神经投票者**注入 `sanpier` 的交换逻辑（`_C2_NEURAL` 由 4 路变 5 路，一致边际取 5 路最小值），底座仍为 `sanpier` 0.531。为避免实验被混淆，拆成两条：① `zhuating/enveda-075-sanpier0531-v90swap`（5 路投票 + `C2_CAP` 15→25）与 `qingyu1232/enveda-075-sanpier0531-v90swap-q` 副本；② `zhuating/enveda-075-sanpier0531-v90swap-cap15`（**只改投票者、cap 保持 15**，用于隔离归因）；③ `qingyu1232/enveda-075-sanpier0531-control` 为未改动的 0.531 对照组。注入细胞带 `try/except`，失败则不写入 `_v90_out`，投票者元组自动退回 4 路，行为与 0.531 完全一致。
- **Wave-7 首轮白跑与修复**：v1 两条变体跑完后从日志查出 `[075-v90] skipped: FileNotFoundError Missing inference_v90.py in /kaggle/input/notebooks/qingyu1232/enveda-075-scorer-v90-benchmark/v90_benchmark and /kaggle/working/v90_runtime` —— 仓库版模块加载打分器时在 bundle 找不到 `inference_v90.py` 就回退到 `/kaggle/working/v90_runtime`，而注入细胞当时只物化了 `xfm_bayes_post.py`。由于投票者元组是动态构造的，失败后**静默退回 4 路**，所以 v1 实际只是 0.531 对照组。修复：注入细胞同时物化 `features_v90.py` / `model_v90.py` / `inference_v90.py` 到 `/kaggle/working/v90_runtime`，以 version 2 重推。**教训**：这类"失败即降级"的安全包装会掩盖真实故障，提交前必须核对日志里出现 `[075-v90] injected` 而不是 `skipped`。另：`zhuating` 的 GPU 槽位被另一项目的 `smart-buildings-round-2-viet-*` 占满，修复版改推 `qingyu1232/enveda-075-sanpier0531-v90swap-cap15-q`（隔离版）与 `...-cap25-q`。**每日额度按队伍计 5 次**，12-08 已用完，Wave-7 需等 00:00 UTC（12-09）重置后提交。

## 保留方向

| 方向 | 证据与当前状态 |
| --- | --- |
| 三源开源 Analog v2 | 从 `train.parquet`（跳过 `enveda-180`）+ 零 NIST 清洗的 `MassBank-harmonized` + `GNPS-full` 构建 **`zhuating/enveda-075-analog-bundle-v2`**（`1,413,961` 谱 / `231,850` 供体结构 = `2.45x`、`0.00h` GPU、RSS `2.47 GB`、400 题预计单核 `14.82 min`）；五面板严格零泄漏盲测（`N=471`）`Recall@25` `38→40`、`Top-5` `33→34`、`MB110 MRR@25 +0.003535`、`vt_agree_hurt=0`、真值同时命中 VT+Analog `3→4`，Drop-in 兼容直接替换。 [Analog v2 评测回执](../../data/references/075-analog-v2-multilib-eval-2026-12-02.json) |
| Exp355 双模型 | 独立 E180121 **+0.011015**，骨架分组 95% 区间 **[+0.002717,+0.020756]**，前五 **97→102**。E18096 **+0.005241**，RIKEN80 **−0.017012**。timsTOF 限定版通过混合批次与可见输出字节一致性核验。 [E180121](../../data/references/075-e180121-exp355-terminal-fresh-2026-12-01.json) · [E18096](../../data/references/075-e18096-exp355-terminal-fresh-2026-12-01.json) · [RIKEN80](../../data/references/075-riken80-exp355-terminal-fresh-2026-12-01.json) · [原版全链](../../data/references/075-exp355-producer-full-console-2026-12-01.json) · [限定版](../../data/references/075-exp355-timstof-terminal-production-2026-12-01.json) |
| VT 分流检查点 | 两个 Enveda-180 身份隔离面板各增 **5、7** 道前五。Pluskal64 **0.822725→0.827741**，前 25 **59→64**。已提交同一规则。 [Enveda](../../data/references/075-v80-vt-checkpoint-fallback-2026-11-30.json) · [Pluskal](../../data/references/075-pluskal-v80-vt-checkpoint-2026-12-01.json) |
| 多加合物与稀有离子 | **D2c 负模式电离相容性 + 二聚体中和**严格零泄漏通过全部对照：`BioExtract-MA200` 负模式 (`[M-H]-`/`[M+CH2O2-H]-`, n=41) **0.3970→0.4201 (+0.0230, CI `[+0.0057,+0.0431]`, vs 错加合物 +0.0225)**；800 骨架二聚体精确中和+IVW 使分子式 MRR@5 **0.8372→0.8940 (+0.0568, Top-1 +79)**；**D2a `[M+Na]+` 原生 ICE+GL** 在 `MA200` (n=72) 上 **0.3595→0.4297 (+0.0702, vs 移峰 +0.0585)**，按规则仅在无 `[M+H]+` 谱时作为回退启用。**MIST-4M 4M 目录 4 核排重已完成**（E18057 零暴露 38 例、MB110 21 例）：`MB110` 锚定 RRF **0.1927→0.2286 (+0.0358, 3升0降)**，`E18057` 受盲池召回封顶；`timsTOF` 伪 `[M+NH4]+` 未过错谱对照已禁用。生产接口已封装就绪。 [目录排重](../../data/references/075-mist-aug-catalog-audit-2026-12-01.json) · [多加合物物理](../../data/references/075-multi-adduct-physics-2026-12-01.json) · [MIST 零暴露](../../data/references/075-mist-4m-zero-exposure-rank-2026-12-01.json) |
| 正交合流与后置拓扑 | 四面板正交合流（N=361）`unified_timstof_h_na` 汇总 `0.740564 (+0.009273)`。**`59219271`（`0.481`, `7.96h`）三项生产缺陷已彻底定案修复**：① B3 `PhysSlot-Bayes` 绕过 `vt_core.merge` 且在含强谱库命中的 `notrestpos` 上产生 `5/12` 首位篡改并使 ICE+GL 暴增至 33 候选/题触发 `1500s` 双超时，已停用归档，恢复原 `vt_core.merge (fill=[3,8])` 与同式组 `ice_candidates`；② 关闭破坏 `CUSTOM (0.25,0.75)` 与 `V2` 的 `apply_lib_gated_custom`，新增 `--site1-preserve-v2` 严格锁定 `submission_V2.csv` 原版字节；③ `D2c` 负模式门控收紧为全扫描纯负模式分子专属。**F1 五面板严格零泄漏后置跨分子式贝叶斯重排（`arm2c_xfm_tanh2_r1m2`，`N=471` / 421 独立骨架，`v90_benchmark` 盲测+独立核分）取得全正突破**：审计确认 `BioExtract-MA200` 源自 `train.parquet fold_identity==0`（已被全量二阶段 `v90-Full`/`v90-B` 见过），严格改在五面板零泄漏基准定标；闭式零漂移规则（`library_max < 0.80` 且非 `apex_hit` 才触发，公式组边缘化 `2*tanh(z/2)`、`lam=1.0` 全 5 折 LOPO 一致收敛、`r1_margin=log(2)`，100% 保持 Cell 29 同式 `ICE+GL+v90` 顺序、零额外 GPU 耗时）在 `vtchk_v90s2_e1` 上五面板 **`0.638387→0.642221 (+0.003834`, CI95 `[+0.000843,+0.007579]`, Top-1 +2 零破坏, 5/5 面板全非负: E180121 `+0.006474` / E18096 `+0.001736` / Pluskal64 `+0.005307` / RIKEN80 `+0.000041` / MB110 `+0.004663`, 真减错谱 `+0.009916`)**，四面板 `N=361` 创历史新高 **`0.747455`**（较 `stock` **`+0.016164`**）；在 `vtchk_exp355` 上亦增 **`+0.004649`**（Top-1 3 升 0 降）；同期审计确认 `VTchk` 开启后 `e004` Top-60 池外补召回因有限 60 池 Gumbel-Max 净得 `-0.000013`，明确不启用池外项、仅备战 Wave-2 生产接入 `arm2c_xfm_tanh2_r1m2`。 [MA200](../../data/references/075-bioextract-ma200-build-2026-12-01.json) · [四面板合流](../../data/references/075-unified-ps-vtchk-exp355-2026-12-01.json) · [59219271 回执](../../data/references/075-mega-v90-formal-submission-2026-12-02.json) · [五面板后置重排](../../data/references/075-ma200-e2e-and-outsider-rescue-2026-12-02.json) |
| 新一代 `Scorer v90` | 查明公开 `v80` 存在 48.5 万条加合物错拼塌缩、`float16` 0.5 Da 截断与 3.9 Da 傅里叶欠分辨等 5 大硬伤。**零泄漏骨架留出对照（N=2,000）取得跨越式突破**：加合物覆盖率 `80.43%→99.92%`，总 MRR@25 **`0.5171→0.7512（+0.2341）`**、天然产物 **`0.4109→0.6601（+0.2492）`**。**C3 四面板双位点盲测独立核分（N=361）已全部通过错谱对照（-0.3267/-0.3526）**：仅用 51.7% 数据且剔除 116k 骨架的残缺零泄漏 `v90` 已在位点 1（主列表）全池净增 **`+0.0072`（CI `[+0.0031,+0.0116]`）**、`leader_safe 0.45/0.70` 净增 **`+0.0225`（Top-1 +13，CI `[+0.0092,+0.0359]`）**，库外 `E18096` 最高 **`+0.0814`（Top-1 +14）**；位点 2（`VT` 47.7M 虚拟库 Top-40）**`v90` 单模型全场第一 `0.6816→0.7192（+0.0376`，E180121 `+0.1027`）**，400 题 CPU 仅 4 分钟 / GPU < 30 秒。**E1 终局联合四面板核分（N=361，独立盲测+错谱对照）确认采用 `0.25*v90 + 0.375*ICE + 0.375*GL`（权重和严格 1.00 保护 2-异构体首位 `tie_eps`）**：四面板汇总 **`0.743874`**（超 `vtchk+Exp355` **`+0.001958`**, 较 `stock 0.731291` 高 **`+0.012583`**，且消除 Exp355 在 RIKEN80 上的回撤；叠加 F1 `arm2c_xfm_tanh2_r1m2` 后达 **`0.747455`**）。**位点 3（MB110 C34 深池 355k 裸 `v90` 补召回）已完成严审并明确否定**（无先验 Gumbel-Max 极值假阳性）。**两路 100% 纯 `train.parquet` 全量训练均已 `COMPLETE` 并上线 Wave-1 正式对照（`59236223` / `59236230`）**：`zhuating/enveda-075-scorer-v90-full-train/1`（20.4M 参数，80/80 ep 全量 EMA 重训）骨架留出总 MRR@25 **`0.7783`**（天然产物 **`0.7118`**，E180 类 **`0.8447`**，CUDA 400 题 `5.60s`）；`qingyu1232/enveda-075-scorer-v90b-full-train/1`（28.9M 加宽加深 448d/6L/64 难负样本，57 ep 全量重训，已桥接 `zhuating/enveda-075-scorer-v90b-full-weights`）总 MRR@25 **`0.7823`**（天然产物 **`0.7461`**、Top-1 `63.2%`，与 `v90-Full` 形成天然产物/E180 强互补，CUDA 400 题 `5.71s`）。 [接口审计](../../data/references/075-scorer-v90-interface-audit-2026-12-01.json) · [零泄漏对照](../../data/references/075-scorer-v90-benchmark-2026-12-01.json) · [C3 双位点核分](../../data/references/075-scorer-v90-eval-2026-12-01.json) · [E1 终局联合](../../data/references/075-mega-v90-terminal-joint-2026-12-01.json) · [全量双模型训练](../../data/references/075-scorer-v90-full-train-2026-12-02.json) · [Wave-1 对照](../../data/references/075-clean-v90-wave1-submissions-2026-12-02.json) · [Site 3 深池否定](../../data/references/075-scorer-v90-deep-c34-rescue-2026-12-01.json) |

## 可复用结论

- **排序是主要瓶颈。** E18057 的 56 道漏题有 **50** 道真值在 10 ppm 池内，**48** 道在百位之后。MB110 的 52 道可审计漏题有 **42** 道真值在深池，冻结前五式覆盖 36 道独立漏题中的 **23** 道。 [E18057](../../data/references/075-e18057-native-retrieval-gap-v2-2026-11-30.json) · [MB110](../../data/references/075-mb110-c34-deep-oracle-2026-11-30.json) · [多式上限](../../data/references/075-mb110-mist-aug-headroom-2026-12-01.json)
- **争取前排增益。** 固定前 20 时，任一新找回结构排在第 21 位只增加该题 **0.0476** 的倒数排名。缩小当前公榜 **0.047** 的差距需要补召回后把真值排到更靠前的位置。
- **谱库按来源验证。** MassSpecGym 的 1,335 道来源留出题 **0.250319→0.303191**。 [谱库核分](../../data/references/075-harmonized-msg-peaks-2026-11-30.json)
- **碎片证据的迁移。** MassBank53 多槽补位 **0.217984→0.237046**，前五 **14→18**。[MassBank](../../data/references/075-mb110-fragment-rescue-budget-2026-12-01.json)

Kaggle 断网运行。可见占位集用于流程验证。结构评估按规范身份和通用骨架分组留出，谱库评估另隔离采集来源与近复制。

[结案归档](../../archive/research-archive.md) · [远端操作](../../ops/remote-workflow.md)
