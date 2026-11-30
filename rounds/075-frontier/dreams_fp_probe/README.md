# 用 DreaMS 谱表示预测原生指纹位

一位参赛者在 11 月 22 日记录了自己的 G14（DreaMS PubChem 通道）公榜 0.420，同一研究的 G15 为 0.399。作者暂未公开相应代码或模型，不能据此判断我们管线的边际收益。DreaMS 作者发表的 4096 位 Morgan 模型用于基准比较，作者说明未发布该预测头。[参赛者记录](https://raw.githubusercontent.com/NoName7n11/Enveda_CASMI_2026-results/main/README.md) · [DreaMS 指纹模型说明](https://github.com/pluskal-lab/DreaMS/issues/15)

本实验采用官方 GeMS 自监督骨干经 MoNA 约 25,000 张谱对比微调的嵌入检查点。作者明确区分 NIST20 的评测用途。Kaggle 归档中的 Enveda-180 参考表示为 1,153,785 × 1,024、单精度；历史核验在九个跨行组位置复编码，最小余弦大于 0.9999999。初始训练仅取质子化正离子 H+ 的 Enveda-180 谱。网络基座所用全部外部谱与面板的潜在重叠仍不可逐条验证。[DreaMS 原论文](https://doi.org/10.1038/s41587-025-02663-3) · [作者检查点](https://zenodo.org/records/10997887) · [参考表示归档](https://www.kaggle.com/datasets/hengck23/hengck23-dreams-enveda-casmi26/versions/2) · [九条回算](https://www.kaggle.com/code/jiyujia/enveda-075b-dreams-asset-audit/versions/2)

- 训练 8,192 个 Enveda 结构，每个最多四张谱。去除与 110 道 MassBank 验证题相同的比赛身份、相同非立体通用 Murcko 骨架（无环一并成组），以及 Morgan Tanimoto ≥0.80 的近邻。历史验证结构只交给训练排除器。原始训练指纹取自公开 FPNet A 的结构特征及同一组位坐标。Ridge 固定正则系数 1，预测概率截断到 [0.02,0.98]，减去训练位流行度的对数几率。
- 用 110 题真实冻结的 PubChem C34 各 100 个候选，不读取测试答案进行推理。保持公开 C34 的分子式槽；比较原 C34、原生 FPNet A、DreaMS 指纹头、两模型式内百分位等权、替换成同加合物近质量错配谱的等权对照。固定四个原各来源以外的额外提名，终榜只在库匹配弱于 0.90 时允许同式前五的一次反转。首要终点是弱库、有可用谱子集上 PubChem 分支前 25 MRR 差值，另报原终榜名次与首位得失。
- 早先的 DreaMS 最近邻 Morgan 和 DreaMS→有限官能团实验已经实测；这里预测原 FPNet 的完整筛选位向量，正常对照保留原 FPNet A 的光谱预测和原候选库。[旧官能团实验](https://www.kaggle.com/code/jiyujia/enveda-075b-dreams-class-recall/versions/2) · [本次运行回执](../../../data/references/075-dreams-native-fp-2026-11-28.json)

11 月 28 日，8,192 个结构和 28,632 张谱训练得到 1,024 → 10,226 位的模型。训练结构与 110 个验证身份之间的最近 Morgan Tanimoto 上界为 0.42169。冻结 C34 并经独立计分，110 题的公开 C34、FPNet A、DreaMS、等权、错配谱等权分支 MRR@25 分别为 0.247368 / 0.130123 / 0.073598 / 0.094141 / 0.084321。等权相对 A 下降 0.035981；按原同式反转写入终榜，0.336852 降至 0.298518（0 升首、7 丢首）。纯 DreaMS 在原各来源均漏的 45 题中，分支前 25 覆盖 4 个真结构；每题四个来源外提名命中 U016（第 1，旧 A 未入四名）和 U063（第 2，旧 A 原第 3）。停止全局重排；单个新提名仍需要与独立谱分及其他完整面板复核。[三阶段回执](../../../data/references/075-dreams-native-fp-2026-11-28.json)

### 第五位补位的历史预测谱复核

沿用已封存的五组提名。每题每组保留已选的前四个来源外身份，候选使用 C34 深 100 去重时选定的原 SMILES。原库分低于 0.90、GLACIER 使用原实测谱的题才可动第 5 位。在同分子式挑战者中按提名顺序选择首个 ICEBERG 和 GLACIER 均严格胜过第 5 位者。每次比较的四个分数必须出自同一轮运行，两个模型的实测谱数组也须与原整线逐字节一致。某个更早的同式提名缺分时，记录可行名次区间。

四组历史缓存按固定顺序使用深 50、原整线、FR 等预算前向、E2 分子式前向。原深 100 的预测谱作业只导出了名次和汇总。历史按真值选分子式才补算的物理预测、以及仅针对已知可达真结构的图编辑验证均未进入缓存池。本次 Kaggle CPU 作业在读取答案前先写出全部 110 题的候选、谱校验、分数来源和决策，再独立按规范化身份计分。没有增加预测请求。[原始盲提名](https://www.kaggle.com/code/jiyujia/enveda-075-dreams-fp-probe-mb110/versions/1) · [缓存复核](https://www.kaggle.com/code/jiyujia/enveda-075-dreams-existing-rank5-cache/versions/1)

四个提名乘 110 题，纯 DreaMS 的 440 个名额中有 210 个符合原第五位的分子式，81 个具备完整成对缓存。可以确定 60 题的首个双胜者或无需替换，其中 10 题确实换位。其余 50 题的具体输出可能随缺失预测改变。按比赛身份计算，109 题真结构名次已确定；相对于原 MRR@25 **0.336852**，可确认新增 **0**，最好情形 **0.338670**，最多增加一个第五。原 C34、纯 A、等权及错配谱对照的真结构名次在 110 题全可确定，均与原榜相等。

| 题目 | 纯 DreaMS 的来源外提名名次 | 成对缓存与原第五 | 冻结规则下的结果 |
| --- | ---: | --- | --- |
| U016 | 1 | 同式 C18H24N4O3。原第五在深 50、原整线和 FR 前向均有双分；三个缓存都缺真提名的两项分数。 | 仍可能未命中或得到第 5。 |
| U063 | 2 | 深 50 中真提名的 ICE／GL 为 0.43719／0.42372，原第五为 0.22313／0.19898。真式 C24H30F3N7O2、原第五 C29H35N3O3S。 | 分子式条件不成立。历史深 50 另一个异式插首规则已能找回此题。 |

[全 110 题四组缓存的逐候选分数及冻结决策](../../../data/references/075-dreams-cached-rank5-blind-2026-11-28.json.gz) · [独立计分与逐题可行名次](../../../data/references/075-dreams-cached-rank5-2026-11-28.json) · [U063 的历史异式插首](https://www.kaggle.com/code/jiyujia/enveda-075b-massbank-pubchem50-novel-leader/output)
