# 同身份的跨来源实测谱支持

此前的 120 题实验用 FLARE 或跨碰撞能量一致性重排独立实测库匹配，原库 MRR@25 为 0.80700。这里检验两个不同来源库里有实测谱支持的候选，能否在单个谱匹配不确定时改善判断。[历史独立谱方法](../panel/independent_spectra.py) · [历史结果](https://www.kaggle.com/code/jiyujia/enveda-075b-independent-ce-agreement/versions/1)

- 从比赛训练集整组取 Enveda 天然产物样例的 timsTOF 谱，覆盖质子化正离子和去质子化负离子；同身份的多张谱构成一题。只保留至少四个有效碎片的谱。参考库排除所有 Enveda 来源、tims 系列及未知仪器。候选根据查询加合物、实测前体的 10 ppm 加 0.002 Da 窗和推断中性质量产生。真身份只用于组成查询题和最终评价。
- 控制组使用公开 0.511 notebook 的 APEX 余弦算法和至少四个匹配峰，产物离子容差为 0.015 Da。同身份取最强实测匹配。它测量公开管线的库检索环节；正式的多分支融合成绩需另行验证。[公开源码 v1](https://www.kaggle.com/code/koushikrudra/lb-0-511-casmi-v80/versions/1)
- 在原前五中，挑战者须与原首位分差不大于 0.08、两来源谱匹配均至少 0.72，两个支持谱要具有同一加合物且通过互相的近复制排查。达到条件后按两个来源的均分决定是否换首；主臂保护原余弦 ≥0.90 的首位。近复制排查在删除母峰和微弱峰后按高余弦和峰覆盖判断。GNPS、MoNA、MassBank、MS-DIAL、Spectraverse 为避免互相转载造成虚假支持，合并为一个来源组；来源标签和排重仍无法追溯每次原始采集。
- 先封存预测，再计全部可用题、至少一张独立正确参考谱、同时存在同式候选、双来源支持以及高置信库首位各层的 MRR@25 和首位得失。它专门衡量参考库中的已知结构。

[CPU 运行](https://www.kaggle.com/code/jiyujia/enveda-075-np-cross-source-library/versions/1) · [计分回执](../../../data/references/075-cross-source-library-2026-11-28.json)

首批天然产物可用 234 个身份、831 张实测谱，233 题有独立正确参考谱，195 题还含同式竞争结构。单谱最佳匹配为 0.933382，双来源保护规则为 0.937656（变更 3 题、2 升首、0 丢首）。独立复核采用冻结规则，从 RIKEN 的最大可识别仪器家族按哈希抽至多 640 个结构，剔除全部天然产物样例的规范结构和通用骨架；参考库排除 RIKEN、Enveda 和相同仪器家族。每个身份每种加合物最多三张谱，分散选择碰撞能量。RIKEN 队列覆盖一般化合物，不能全部认定为天然产物。[复制回执](../../../data/references/075-riken-library-replication-2026-11-28.json)

Koushik 第 15 格在构造参考峰元组时丢弃来源标识。现有输入 A 已提供 source_library、source_id、instrument_type、adduct 和实测 precursor_mz，198,581 条中 194,652 条来自同一 GNPS 子库。输入 B 的数据卡列出 61 个贡献机构、source_institution、authors、真实前体和加合物；原代码读取其中六列并用精确质量加减质子近似前体。产品化验证可以先保留这些现成字段，合并同机构、同 accession 或近复制峰，测量实际前五候选获得双来源的数量。A 的输入强度已平方根处理，APEX 再取平方根，分数校准也须在原链路重新测量。[参考库 A](https://www.kaggle.com/datasets/taeyangg4/casmi26-extlib-gnps-full) · [参考库 B](https://www.kaggle.com/datasets/samartalwar/casmi-2026-spectral-library-massbankharmonized)

RIKEN 独立复核已完成。640 个预抽身份中可用 619 个、2,293 张 FT 家族谱，覆盖 491 个通用骨架。400 题有计分候选，其中 233 题至少两个；有正确独立参考的 299 题中，146 题另有同式候选。全体 MRR@25 为 0.446260，有正确参考的子集为 0.923863。没有候选取得两个不同来源的 ≥0.72 支持，两个变体均零换首；基线 ≥0.90 的 107 题亦无变动。首批的 2 题升首没有在此来源复现，这一复制检验揭示了有效支持的覆盖限制。[独立 Kaggle CPU v1](https://www.kaggle.com/code/jiyujia/enveda-075-riken-cross-source-library/versions/1)

同一 RIKEN FT 队列另行封存 619 题、2,293 张实测谱。盲排序仅挂载匿名谱和冻结的原 A/B/Fold0 指纹模型与主库。初始名单按实测中性前体 ±10 ppm 窗内的指纹点积生成。重复首位使用作者 UNIQ 的原同榜标准化分差和零阈值处理，实测库证据固定为空，再用同源独立标签计首位归属、得失和骨架配对 MRR@25。RIKEN 谱来自竞赛训练集，冻结模型的预训练曝光仍待核实。[实验入口](riken_fp_uniq.py) · [Kaggle 回执](../../../data/references/075-riken-fp-uniq-2026-11-28.json)

11 月 28 日另在同一批 234 个天然产物和 619 个 RIKEN 标准品上比较谱熵匹配。保留旧版的候选、参比筛选、0.015 Da 容差、至少四个匹配峰和一对一峰分配，先复现每题的原余弦前 25，再换成统一归一化强度或按单谱熵加权的 Jensen–Shannon 相似度。预定规则保留原余弦 ≥0.90 的名单，其余题用加权谱熵排序。NP234 首位 2 得 1 失，MRR 变化 +0.000155；RIKEN619 首位 4 得 1 失，MRR 变化 +0.002309。两批按骨架重采样的 95% 区间均跨零。训练文件仅用于检索许可的参比谱。[谱熵原论文](https://doi.org/10.1038/s41592-021-01331-z) · [Kaggle 回执](../../../data/references/075-entropy-reference-rank-2026-11-28.json)

11 月 29 日启动同一候选池的双扫描对照。原双来源规则对每张参比保留查询扫描的最高分，两个来源可由同一张查询谱支持。新对照固定同加合物下观测能量跨度最大的两张查询谱，要求各匹配一张不同且经近复制排除的参比，仍保护原余弦 ≥0.90 的首位。错配臂只替换高能量谱，保持加合物、实测能量与候选池，错配谱来自前体相近的另一通用骨架。训练档字段可确认谱不同，采集编号无法核实。 [Kaggle 回执](../../../data/references/075-library-scan-repeatability-2026-11-29.json)

RIKEN 619 按仪器、加合物及原始单位复核，得到 235 个包含两档不同单值设置的查询，其中 234 个为 NCE、1 个为 eV。冻结原候选与 ≥0.90 首位保护后，2 题同时具备可比较挑战者及同单位、同高能量设置的错配谱。全体实测双谱与错谱臂均零换首，MRR@25 为 0.446260。带 HCD 后缀的原始 NCE 另按同模式、同档位检验。 [原始能量盲评分](../../../data/references/075-riken-native-energy-repeatability-2026-11-29.json) · [逐题名次](../../../data/references/075-riken-native-energy-repeatability-2026-11-29.csv)

读到严格核验的原始字面后，单独检验 `35HCD` 等明确标为 NCE 的单值记录。匹配原仪器字段、加合物和精确高档设置，沿用原候选和 ≥0.90 锁定。得到 **211** 个 HCD 成对查询，其中 **190** 个在原严格模式下没有成对；**9** 个不同泛骨架新增可比挑战者与同档错谱，达到预定盲评条件。实测谱和错谱两臂均零换首、零重复参比支持。619 题 MRR@25 **0.446260**，9 道适用题均为 **0.500000**。这一规则退出生产候选。 [Thermo HCD 能量设置](https://docs.thermofisher.com/r/Orbitrap-ID-X-Method-Editor-Help/2912190859v1en-US2912274187) · [独立计分](../../../data/references/075-riken-hcd-source-modes-2026-11-29.json)

NP234 迁移队列从同一冻结训练源复原历史去重规则。从 209 个质子化身份中剔除与 WHUF 共用非空通用骨架的 11 题，剩余 **198 题、537 张 timsTOF 实测谱**。其中 132 题的 373 张谱具有一致的单值实测碰撞能量记录。独立标签作业用相同来源重放并逐字节核对匿名谱。该队列用于训练集来源的方法迁移开发，另按作者的 CANOPUS compact 分折统计结构重叠。[Kaggle 封存回执](../../../data/references/075-np234-transfer-freeze-2026-11-28.json) · [CANOPUS 重叠回执](../../../data/references/075-np234-transfer-canopus-exposure-2026-11-28.json) · [作者数据规范](https://raw.githubusercontent.com/coleygroup/MIST/48e339be6535546c87ba4f6b81a0f787c2e4ac40/docs/data.md)

同一 SHA 的 CANOPUS compact 训练、验证和测试折分别含 **6,810、401、819** 张谱，对应 **6,092、399、714** 个连接键。直接用 compact 谱名联接源表时匹配为零。剥离谱名末尾的 `_collision <label>` 后，三折逐谱恢复全部匹配，分折和连接键均一致。NP234 重叠直接用 compact 数组的连接键，源表提供结构等价核对。[Compact 发布诊断](../../../data/references/075-canopus-compact-release-audit-2026-11-28.json) · [逐谱恢复回执](../../../data/references/075-whuf-catalog-mist-noaug-2026-11-28.json)
