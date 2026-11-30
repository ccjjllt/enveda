# 同分子式取代位点迁移

FOAM 从给定分子式的种子开始，用图遗传算法搜索，迭代调用 ICEBERG 模拟器选择候选。在该论文已知分子式的 MassSpecGym 对照中，DiffMS 加 FOAM 使前十命中率从 4.25% 增到 10.28%，首位命中率从 2.30% 降到 1.50%。作者在补充方法 S1.4.2 说明，随文公开的 MassSpecGym 检查点用 NIST20 训练的 ICEBERG 给缺失碰撞能量的谱回填标签，涉及约 47% 的谱。本实验只在 CPU 上检查保式操作覆盖，无须该模型。后续若使用前向谱预测，须核对具体检查点及其能量标注来源。[FOAM 原论文及补充方法](https://arxiv.org/html/2602.07709v1) · [作者代码与权重说明](https://github.com/coleygroup/foam#models) · [开放 ICEBERG 训练和权重](https://github.com/coleygroup/ms-pred#pretrained-iceberg-21-model-weights-on-massspecgym)

主办方要求公开权重符合其训练数据的许可，对部分早已发布的 GNPS 资源给过限定例外。没有找到针对上述 FOAM 伪标签流程的特批。本项目保留禁用商业 NIST 本体及衍生权重的边界。本次不接入 FOAM 随文权重；其他 ICEBERG 2.1 版本须独立核对权重 SHA-256、所用谱训练集和 CE 教师来源。[主办方关于衍生权重的答复](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/742193#3526290) · [GNPS 限定情形](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745832#3534580)

本仓已有 GEMS 单次保式键编辑先例。它从 MassBank 110 题的 505 个 PubChem 候选式各取最多两个种子，枚举 1,217,664 个不同组内结构。四个漏题真结构在生成池中可达，每式四个追加名额只保留 U109；保留原同式尾有 63 题命中，换成生成候选有 60 题命中。U109 已被其他分支排到整线第 1。本次从两批**最终融合名单的全部种子**启动，限定局部取代位点和 64 个新身份，计分以最终名单漏答为分母。因此比较的是另一种预算和种子选择；一条编辑可达本身已有先例。[GEMS 原实验](https://www.kaggle.com/code/jiyujia/enveda-075b-massbank-gems-one-edit/output) · [U109 整线复核](https://www.kaggle.com/code/jiyujia/enveda-075b-gems-fusion/output)

- 输入为冻结的天然产物 60 题和 MassBank 110 题的原前 25 位。每个种子提供自身分子式。盲测只断开一个非环单键，把终端甲基或通过杂原子连接的取代基移到距离 1–3 键的另一个带氢碳；两碳要有相同杂化，环碳须在同一环。用 RDKit 检查价态、单组分和精确分子式。
- 每个种子最多尝试 48 次键迁移。多种子共同产生的候选优先，其后按原种子顺序轮流取数。按比赛身份合并重复并排除原名单，每题最多封存 64 个新结构。之前的单步规则从 71 万母体扩增质量窗内衍生物，本次从已预测的种子检验位置异构体。
- 独立作业读取封存结果后才读答案。按面板分别统计原有命中、原前 25 漏题、漏题中已有真分子式的题，以及按新名单前 4 / 16 / 64 的补中。输出是候选可达性；没有谱评分、补位成功率或公榜分。作者的保式遗传搜索还包括种群选择、交叉、反复变异和谱模拟，该 CPU 试验不执行这些步骤。

11 月 28 日独立计分。NP60 原前 25 漏 12 题，12 题都有同式种子，3,767 个新提案补中 0 题。MassBank 原前 25 漏 52 题，其中 42 题有同式种子，6,767 个新提案补中 U036 一题。U036 由原第 1 候选编辑得到，冻结新名单排第 3，限 4 / 16 / 64 个均命中。它原各分支都漏，在既有 C34 跨式深池排第 36；与旧 GEMS 四个候选分支漏题的编号没有交集。它解释了小名额的提名机会，前向分及最终排序增量尚未经验证。[独立计分 v1](https://www.kaggle.com/code/jiyujia/enveda-075-isomer-site-edit-score/versions/1) · [原深池逐题分析](../../../data/references/075-c39-depth-routing-2026-11-25.json)

[盲测 v1](https://www.kaggle.com/code/jiyujia/enveda-075-isomer-site-edit/versions/1) · [运行及独立计分回执](../../../data/references/075-positional-edit-2026-11-28.json)

已知真结构的回溯诊断用真分子式选原名单中靠前的两个同式种子，并对每条找到的路径正向重放。NP60 的 12 道漏题中确认 1 个一步编辑命中。MassBank 的 52 道漏题中有 42 题具备同式种子，确认 U036 一步可达，U063 从原第 8 位种子出发两步可达。1 个目标图超出支持范围，已检查搜索均未达到枚举上限。这项诊断只能说明所检查的结构间存在这些路径。要用于盲推理，仍需在无标签时选出种子和中间体。[逐题诊断](../../../data/references/075-two-hop-diagnostic-2026-11-28.json)

11 月 30 日复核 GEMS 原稿，作者计划发表后公开代码和训练检查点。三轮编辑在已知分子式、初始名单排除真结构的条件下，报告 NPLIB1 和 MassSpecGym 首位 **29.64% / 30.22%**。当前历史算子已包括 Type B 的附着氢迁移和重原子键级调整，NP60 的一步见证、MassBank U036 的一步见证和 U063 的首步均为 Type B。CASMI 42 目前有 **23/42** 道前 25 命中，**19** 道漏题中 **14** 道的真式在实测 C34 首式，**9** 道的真结构已在该式的合格目录中。先前 CONGENER 在这 42 道改动两份名单，前 25 命中保持 **23**。未发现 CASMI 42 的直接 Type B 盲测。新增随机编辑枚举只能估计候选覆盖，现有结果支持将资源用于有谱证据的结构排序，暂缓本轮枚举。 [GEMS 原稿与复现声明](https://arxiv.org/html/2610.23617#S6) · [Type B 路径回执](../../../data/references/075-two-hop-diagnostic-2026-11-28.json) · [CASMI 分子式深度](../../../data/references/075-casmi2022-c34-formula-depth-2026-11-30.json) · [CASMI CONGENER 对照](../../../data/references/075-casmi2022-congener-2026-11-29.json)
