# LOTS 分子式索引的断网推理可行性

## 数据权限和运行约束

比赛允许使用自由、公开且参赛者可同等取得的外部数据。主办方明确要求能够从允许的数据和代码重建中间产物，允许符合其余赛规的 CC BY-NC 数据。正式 CPU 和 GPU 提交均限 9 小时，断网输出 `submission.csv`。Kaggle 的通用文档给出 4 核 CPU、T4 约 29 GB 主存和 `/kaggle/working` 20 GB 持久输出。数据集文档另列每集 200 GB、私有汇总 200 GB 和最多 50 个顶层文件。当前比赛允许挂载的输入总体积、镜像实际剩余空间与远程卷读取吞吐仍待实测。 [比赛规则](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules) · [代码要求](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview/code-requirements) · [主办方复现答复](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760376#3557917) · [Notebook 资源](https://www.kaggle.com/docs/notebooks) · [Datasets 资源](https://www.kaggle.com/docs/datasets)

LOTS 作者将编译库以 CC BY 4.0 发布，声明原源各依其条款。Enamine 书面允许原发布，使用时要署名并保留 REAL™ 商标声明。ZINC 官方条款允许分享筛选结果，大段再分发需要书面许可。LOTS 合并后无原源逐行标记。全库镜像和可恢复大量结构的全量索引都应等相关权利范围明确后再分发。当前匿名分子式实验保留出处和已封存的源字节摘要。 [LOTS 作者数据卡](https://huggingface.co/datasets/EarthMetabolomeInitiative/lots-of-smiles/blob/main/README.md) · [固定版本 DOI](https://doi.org/10.5281/zenodo.20799971) · [ZINC 条款](https://wiki.docking.org/index.php/Terms_And_Conditions)

## 直接扫描的成本

固定源 48.31 GB 压缩、824.82 GB 解码、152.61 亿行。读取九个分卷的全库字节级匹配实测约 35 分钟。各分卷属于同一 Zstandard 流，解码窗口 2 GiB，不能从某个公式直接定位。精确式与回退解析在 256 MiB 字节有序开头已检出约 454 万行。该截面不代表完整库的公式分布。用实测三进程 6,117 结构/秒估算，9 小时至多解析 1.98 亿行。如果原推理仍占 4.5–5.5 小时，余时至多解析 7,710–9,910 万行，需另预留指纹粗排后计算、写出与运行波动。全库保存每个结构的 4,096 位密集 Morgan 指纹就需约 7.81 TB，实际还要存结构和索引。 [全库核对](../../../data/references/075-e180-los-membership-2026-11-28.json) · [精确式前缀](../../../data/references/075-e180-los-exact-formula-th-prefix-2026-11-28.json) · [Morgan 吞吐](../../../data/references/075-e180-los-morgan-parser-2026-11-28.json) · [隐藏重跑历史](../../../ops/remote-workflow.md)

## 两阶段索引

1. 离线对许可清楚的来源先制作完整分子式分块。可立即验证作者自产、CC BY 4.0 的 MOLSMARTS 成员，和既有已版本化的 PubChem CID 结构检索。对 LOTS 筛选结果，预先固定由公开训练谱、公布的 adduct/schema 和物理质量范围决定的化学域。分子式保留规则不读取独立评估结构、占位测试或隐藏测试标签。在标准品和骨架留出数据上冻结式预算、测窗口覆盖与长尾损失。 [MOLSMARTS 作者发布](https://data.mendeley.com/datasets/drwnzfbzns/1) · [PubChem 来源说明](https://pubchem.ncbi.nlm.nih.gov/docs/downloads)
2. 按 Hill 分子式分区，在公式内按源序号写入独立压缩 Zstandard 帧。索引保存公式、范围、候选数、字节偏移、帧哈希和发布清单。将原始结构与排序所用的有序稀疏 Morgan 坐标分文件，避免为所有候选加载 SMILES。用现有 RDKit 钉住公式、片段、同位素筛选和同一指纹语义。构建时分成多个各自小于持久输出限额的作业，运行时通过版本化只读输入直接按 offset 读取。全量字节数、原始来源可用性和 Kaggle 断网挂载均应以实测确认。
3. 断网 Notebook 现场由隐藏谱产生查找式，先测 FIDDLE 与 C34 各前 2 式并集，必要时增加候选式和质量窗回退。每式先用现有有符号 Morgan 点积保持有序候选，再运行全 FPNet 精排。预算计入每题的真实候选数和当前推理时间，对超预算的公式单列损失，并保持现有提交可执行。用独立盲测计算首位、前五、前二十五与 MRR@25，监测公式漏检、原本命中损失和新增候选是否进入有效名次。E18057 的 42 个可达漏题中，前 2 式并集覆盖 40 个，前 5 式并集覆盖 41 个。这项已知结构可达性数据用于定义工程对照。 [公式可达性](../../../data/references/075-e180-los-formula-reachability-2026-11-28.json)

## 最小 Kaggle 实测

在 FIDDLE/C34 前五式固定并集内，仅以已封存公式先验重新排序。按原每题两路前二式去重后的名额分配，42 个已有 LOTS 真结构见证的漏题共用 113 槽，真式覆盖从 **40 降至 39**，95% 配对区间 **[−0.07143, 0]**。固定每题 2 槽为 **36→38**，固定 5 槽为 **40→41**，两项区间均含零。沿用原两路优先配额，暂不把这项公式排序接到物理候选。 [独立计分](../../../data/references/075-e180-los-prior-fixed-union-2026-11-28.json)

[探测入口](los_mount_index_probe.py) 将封存的 75,295 行工程样本写成 256 行一帧的双成员索引，独立断网 CPU 作业挂载后从只读输入按分子式偏移读取。比较 57 题、四臂的有序短名单与原 Morgan 结果是否逐字节相同，记录压缩字节、指纹读量、结构页读量及耗时。这个样本验证数据布局和同分排序，后续需用首个真实全量分片的多段无截断范围测候选规模、压缩率和资源。当前小样本的精排已经为零新增，隐藏集收益仍未验证。 [工程样本封存](../../../data/references/075-e180-los-prefix-candidates-2026-11-28.json) · [样本精排](../../../data/references/075-e180-los-full-fingerprint-2026-11-28.json)

训练分子式对照先在私有 CPU 仅读取正式训练表，按独立 InChIKey connectivity 数冻结三个白名单。全局取前 256、全局取前 1,024，以及 0–1,600 Da 每 25 Da 取前 16。固定每式 500 和 2,000 个实体两档容量。冻结读取 2,539,608 条训练谱，耗时 53.635 秒，得到 275,293 个合规结构连接键、50,746 个合规中性式。三个白名单在训练端分别覆盖 43,525、93,840 和 25,218 个结构连接键。第二个断网作业用 NP60、MB110 的冻结 C34 提案和 E18057 的冻结 FIDDLE/C34 提案计分，按来源和通用 Murcko 骨架汇总，另单列 E18057 的 42 个 LOTS 见证漏题。 [对照入口](los_training_formula_envelope.py) · [运行回执](../../../data/references/075-los-training-formula-envelope-2026-11-29.json)

独立计分耗时 24.033 秒。NP60、MB110 和 E18057 各含 44、88 和 57 个不同通用 Murcko 骨架。NP60、MB110 的 C34 前五式原覆盖 **47/60、96/110**，用所有训练式筛后为 **35/60、61/110**，用训练全局前 1,024 式筛后为 **0/60、5/110**。E18057 的两路前二、前五式并集原覆盖 **55/57、56/57**，全局前 1,024 式两档都降至 **40/57**。42 个已见证的原榜漏题中，原覆盖 **40/42、41/42**，全局前 1,024 式均为 **32/42**，前 256 式均为 **17/42**，质量分层均为 **5/42**。因此训练频率白名单不适合作为隐藏集的硬门槛。 [独立计分与分来源汇总](../../../data/references/075-los-training-formula-envelope-2026-11-29.json)

每式封顶 2,000 行时，全局 1,024 式最多保留 204.8 万行，4,096 位密集 Morgan 约 1.05 GB，按既有 6,117 结构/秒约需 5.6 分钟生成指纹。已完成的物理分片 0 与该白名单相交的 8 式已有 **29,600,989** 条原生解析候选，封顶后整个交集最多保留 16,000 条。公式覆盖、留存真结构与隐藏端总耗时需要分别测量。 [公式候选及容量实测](../../../data/references/075-los-training-formula-envelope-2026-11-29.json) · [Kaggle 只读帧索引探测](../../../data/references/075-e180-los-mount-index-probe-2026-11-28.json)

首个严格物理区间的等预算试验使用 FIDDLE 实测与 C34 各前五式的同一并集。均匀分配与前二式双配额各用至多 1,000 个候选，沿用原 Morgan 堆、10 ppm 和保前 20 补 5。已复核独立评分 `/2` 的封签和 57 行逐题结果。42 道有全库见证的漏题中，首区间确认 1 道的真结构字面且在原质量窗内，它在进入公式 Morgan 堆前被截断。两种配额均无新增真值，MRR@25 增量为 **0**。以原始字面确认的 1 道属于覆盖下界。 [Kaggle 独立评分](https://www.kaggle.com/code/jiyujia/enveda-075-los-r0p0-formula-quota-compare-score/versions/2) · [封签和漏斗](../../../data/references/075-e180-los-formula-quota-2026-11-28.json)

第二个互斥公式分片已完成原字节采集。Kaggle CPU 用 **113.49** 分钟复核九卷的 **152.61 亿**原始记录，封存 **97,907,426** 条原生公式匹配行和 **11,196,214** 条待严格复核行，压缩共 **1,455,795,388** 字节。独立逐题对账在原生分片内确认分到此处的 **11/11** 道原榜漏题。前两片的逐题名单及 SHA-256 均已核对，分别找到 **12** 和 **11** 题，合计不重叠的 **23/42**。首个连续四分一区间在 Kaggle 用 **57.30** 分钟严格解析 **27,275,910** 行，封存 **25,353,710** 条合格记录。原生公式与 RDKit 重算无不符，精确绑定该封签的 Morgan 粗排已在 Kaggle 运行。 [采集封签](../../../data/references/075-e180-los-full-formula-shard1-2026-11-28.json) · [独立见证](../../../data/references/075-e180-los-capture-witness-shard1-2026-11-28.json) · [严格解析](../../../data/references/075-e180-los-rdkit-shard1-part0-2026-11-28.json)

分片 2 的九个压缩分卷及全源 **152.61 亿**行均经校验。Kaggle 用 **108.30** 分钟封存 **91,486,064** 条原生公式匹配与 **9,442,661** 条待判记录，对应 54 个预置公式。独立见证用 **275.796 秒**核实分配在本片的 **8/8** 道漏题均有原生精确字面。前 3 片共见证 **31** 道互不重叠的原榜漏题，其中 **30** 道也见于 PubChem。两来源对 56 道原榜漏题合起来至少覆盖 **52** 道。 [分片 2](../../../data/references/075-e180-los-full-formula-shard2-2026-11-28.json) · [分片 2 见证](../../../data/references/075-e180-los-capture-witness-shard2-2026-11-28.json) · [PubChem 见证](../../../data/references/075-e180-los-pubchem-origin-witness-2026-11-29.json)

第四片已从原受理版本读回并核验封签。对应 172 个预置公式，**112.17 分钟**扫描封存 **88,221,583** 条原生公式匹配和 **15,460,942** 条待判记录。四个全源采集分片均已封存。限流后读回原版本，分片 0 第三区间保留 **21,687,953** 条严格结构，分片 1 首区间已完成 **25,353,710** 条 Morgan 粗排。复用分片 1 候选堆生成短名单并完成全指纹精排。独立评分的四臂粗排均为 0 个正确身份，融合保持原有 **1/57** 个前 25 和 MRR@25 **0.004386**。 [第四片封签](../../../data/references/075-e180-los-full-formula-shard3-2026-11-28.json) · [精确版本回读](../../../data/references/075-lots-readback-after-429-2026-11-29.json) · [分片 1 首段评分](../../../data/references/075-e180-los-shard1-part0-independent-score-2026-11-29.json)

分片 0 首区间的匿名身份审计对 **52,460** 个不同字面生成官方身份键。各公式堆合计 **54,712** 个位置折叠为 **48,512** 个身份，重复比例 **11.33%**。6,200 个重复位置中，6,186 个是同一去立体结构的不同异构字面。只从原堆按身份去重并重新分配相同上限，每臂多覆盖 **637–971** 个有效候选位置，尚无真值名次增益证据。 [身份占位审计](../../../data/references/075-e180-los-heap-identity-pressure-2026-11-29.json)

分片 0 的全源字节采集已封存。Kaggle CPU 在 **113.1 分钟**内核验九个分卷与 **152.61 亿**原始记录，保留 **82,492,498** 个原生公式匹配行和 **10,838,083** 个待严格解析行。两条输出压缩后合计 **1.27 GB**。前四分之一的 **23,332,645** 行已开始断网 RDKit 解析，独立真结构见证也已启动。这里的行数尚未按官方规范身份去重。 [分片 0 采集封签](../../../data/references/075-e180-los-full-formula-shard0-2026-11-28.json) · [独立见证](../../../data/references/075-e180-los-capture-witness-shard0-2026-11-28.json)

分片 0 的独立见证已完成。在 42 个全库见证的 E18057 原榜漏题中，有 **12** 道按冻结公式分配到该分片，实物候选表中 **12/12** 找到作者确切的真结构字面。其余 30 道的式分配在别的分片。分片 2 已获 Kaggle 接受。分片 0 的首段正在严格解析。 [分片 0 逐题见证](../../../data/references/075-e180-los-capture-witness-shard0-2026-11-28.json) · [分片 2 运行](../../../data/references/075-e180-los-full-formula-shard2-2026-11-28.json)

首段严格解析已核对原库序号与两路输入摘要，**23,332,645** 条输入得到 **21,884,712** 条严格合格结构。其中 **21,689,643** 条原生公式全部与 RDKit 重算一致，待判另接受 **195,069** 条。三个 CPU 工作进程用 **45.22** 分钟，输出压缩 **293.38 MB**。首段 Morgan 榜已进入远端运行，整片跟随器已按源码摘要接续第二段的提前调度版本。四段无缝覆盖 **93,330,581** 行，Morgan 堆合并后按原有每臂 1,000 槽分配，再做全指纹精排和独立评分。 [首段解析](../../../data/references/075-e180-los-rdkit-shard0-part0-2026-11-28.json) · [提前调度回执](../../../data/references/075-e180-los-rdkit-shard0-part1-2026-11-29.json) · [整片运行](../../../data/references/075-e180-los-shard0-full-rank-2026-11-29.json) · [配对计分入口](los_shard_rank_comparison.py)

第二段 **23,332,645** 行已在 Kaggle 用 **48.54** 分钟解析并封存 **21,243,731** 条合格结构，原生公式与 RDKit 重算仍无不符。已核对第二段原料封签的 SHA-256 和排序作业采用的输入，前两段累计 **43,128,443** 条合格记录，分别进入 Morgan 粗排。 [第二段解析](../../../data/references/075-e180-los-rdkit-shard0-part1-2026-11-29.json) · [排序回执](../../../data/references/075-e180-los-shard0-full-rank-2026-11-29.json)

分片 0 首段的 Morgan 粗排及短名单合并已完成。三个 CPU 工作进程用 **57.42** 分钟处理 **21,884,712** 条结构，计算 **23,437,141** 次谱权重点积，合并封签与该公式堆一致。四臂仍按每题 1,000 个候选上限，三臂各有 **35,466** 个题内候选，C34 质量臂有 **25,675** 个。全指纹精排用 **201.47** 秒处理 **43,196** 个不同字面候选和 **45,154** 个题–候选对，全部算出 10,226 位分数。57 题的独立评分已封存。目录、FIDDLE、错谱 FIDDLE、C34 质量四臂的前五分子式分别覆盖 **53、54、53、54** 题，但各自的 Morgan 短名单按官方身份命中均为 **0**。原榜前 25 命中仍为 **1/57**，固定前 20 补尾的 MRR@25 均为 **0.004386**。同区间真结构见证与公式配额计分将区分物理候选缺失和粗排截断。 [首段粗排、短名单与精排封签](../../../data/references/075-e180-los-rank-resolved-shard0-part0-2026-11-28.json)

完整区间的挂载探测使用同区间的封存公式堆与四臂名单双重校验。沿物理源行序复用原字面去重和同分规则，只在结构可能进堆时读取对应 SMILES 帧。单列指纹和结构取数及解压、加权分数和分配耗时。探测入口已打包核对，实物规模的运行时间仍待 Kaggle 测量。 [挂载探测入口](los_mount_index_probe.py)

在 Kaggle 的 **75,295** 条既有合格样本中，解析与 Morgan 合并执行使 RDKit 调用从 **150,590** 次降至 **75,295** 次，耗时从 **14.91** 降至 **9.49** 秒，公式堆和四臂短名单逐字节相同。此样本含已接受的待决来源记录，但完整两路解析与拒绝样本的吞吐还需物理范围测量。 [单次解析配对回执](../../../data/references/075-e180-los-fused-resolution-rank-2026-11-29.json)

MOLSMARTS 的完整公开成员已扫描和独立计分。实测中位窗及扩展窗各筛到 **1,120** 个题–候选结构对，E18057 新增真结构 **0/57**。后续索引重点转向已有真结构见证的候选来源。 [封存与逐题评分](../../../data/references/075-e18057-molsmarts-windows-2026-11-28.json)

LOTS 合并时去掉来源标记。PubChem 单源的独立审计在 Kaggle CPU 用 **716.524 秒**完整核验 NCBI 的 CID、InChIKey 和 SMILES 批量表及 SHA-256。经比赛归一化核验，**52/57** 题在该来源找到真结构，原榜前 25 漏掉的 **56** 题中找到 **51** 题，已有 LOTS 真结构见证的 **42** 道漏题中找到 **41** 题。79 条提名 CID 均与提交用结构身份匹配。这是已证实的源覆盖下界。 [Kaggle 审计](https://www.kaggle.com/code/jiyujia/enveda-075-los-pubchem-origin-witness/versions/1) · [封存回执](../../../data/references/075-e180-los-pubchem-origin-witness-2026-11-29.json) · [NCBI 批量数据说明](https://pubchem.ncbi.nlm.nih.gov/docs/downloads)

PubChem 单源盲测位于私有 Kaggle。采集用 **127.90 秒**完整扫描 **125,069,300** 条 CID 记录，对 E18057 的 334 个封存分子式得到 **829,890** 条原生公式匹配和 **570,728** 条待严格解析记录。已从官方输出复核两路文件封签、原始压缩包 **1,491,082,107** 字节和 SHA-256。严格解析已受理，只挂载这份采集和固定 RDKit 包。采集与解析均不挂载覆盖审计或标签，并保存真实 CID。解析后由一次 Morgan 粗排生成公式堆和短名单，再做完整 FPNet 精排和独立计分。 [Kaggle 采集](https://www.kaggle.com/code/jiyujia/enveda-075-pubchem-e18057-direct-capture/versions/1) · [Kaggle 解析](https://www.kaggle.com/code/jiyujia/enveda-075-pubchem-e18057-direct-resolve/versions/1) · [完整回执](../../../data/references/075-e18057-pubchem-direct-rank-2026-11-29.json)

原 C34 的 **57/57** 个真实中性分子式质量均在原始查询中心 **±10 ppm** 内。对 **51** 道 PubChem 已见证却被原榜漏掉的题，理论质量相对查询中心为 **−3.9544 到 +5.1626 ppm**，也全部在窗内。原 C34 每题已给满 25 个候选，融合前和物理重排后的 C34 名单均只命中同一题。沿用原质量窗，后续区分旧三层索引中的实际存储覆盖、全局主库键排除和候选排序截断。 [原质量窗审计](../../../data/references/075-e18057-c34-pubchem-native-window-audit-2026-11-29.json) · [原版逐阶段计分](../../../data/references/075-e18057-real-stage-replay-2026-11-28.json)

原 C34 的 `fz_top`、`pc` 和 `promotion_evidence` 均在全局主库键排除后生成，`best_pool_fz` 只记录主库指纹点积上界。已有存档不足以恢复被全局门排除的候选。若后续对照需要定位这一门的损失，可复用 E18057 封存的 57 组 FPNet 向量，在原三层索引、质量窗和候选预算内重放，同次保存全局主库排除和仅逐题名单去重两臂。断网 CPU 回放与原 GPU 的浮点分数差异先用原臂测量。 [固定向量](../../../data/references/075-e18057-c34-query-cache-2026-11-28.json) · [原版评分](../../../data/references/075-e18057-real-stage-replay-2026-11-28.json)

已经验证原采集包与新增断网包均可生成和编译，原运行源码摘要逐字节相同。断网模式仅挂载冻结的原始快照与盲分子式提案，从挂载文件流式核验封签、字节数和 SHA-256，并在同一扫描器上重建两路候选。严格解析使用独立断网 slug 接收这两路结果。此次盲测优先完成现有采集和计分，断网重建入口留待已有归档输出。 [断网采集入口](los_pubchem_direct_capture.py) · [断网解析入口](los_pubchem_direct_resolve.py)

主评分封存后，一项独立诊断将把 51 道已见证漏题的确切 PubChem CID 与严格候选、Morgan 公式堆、各臂短名单和已评分名次逐题对账。它仅读冻结产物，无需重算指纹。记录确切 CID 的覆盖下界，同时保留比赛结构身份的正式评分。 [诊断入口](los_pubchem_direct_funnel.py) · [调度回执](../../../data/references/075-e18057-pubchem-direct-funnel-2026-11-29.json)

严格解析用正式 RDKit **2026.03.3** 处理全部 **1,400,618** 条双路输入，耗时 **176.53 秒**。原生道 **829,890** 条全部通过，公式重算差异为零，待判道另有 **26,574** 条通过。合格候选共 **856,464** 条，组成 **16,854,443** 字节的有序压缩 TSV。Morgan 粗排处理了全部候选，**139.16 秒**完成 **947,431** 次谱加权点积。三臂各产生 57,000 个题–候选对，C34 质量臂为 56,000 个。全指纹精排已封存，耗时 **394.50 秒**，对 **83,877** 个不同 SMILES 全部生成 **10,226** 位指纹，完成 **88,038** 次谱–结构评分。已独立核验前后封签与候选来源，后续以独立评分核定真值名次。 [严格解析](https://www.kaggle.com/code/jiyujia/enveda-075-pubchem-e18057-direct-resolve/versions/1) · [Morgan 粗排](https://www.kaggle.com/code/jiyujia/enveda-075-los-morgan-parallel-full-2531cf479c27/versions/1) · [全指纹精排](https://www.kaggle.com/code/jiyujia/enveda-075-pubchem-e18057-full-fingerprint/versions/1) · [封存摘要](../../../data/references/075-e18057-pubchem-direct-rank-2026-11-29.json)

已打包同源全指纹对照。它在同一份完整严格候选和每题原分子式提案上直接计算冻结 FPNet 的 **10,226** 位分数，保留原 CID 同分规则与官方身份去重。若现有独立评分与 CID 诊断确认至少一题的真结构在严格池、真式在该臂，而原粗排未召回该身份，后台将使用私有断网 CPU 比较两条路径的前 25 和原榜前 20 保护下的 MRR。 [完整候选对照入口](los_pubchem_full_source_fingerprint.py) · [调度回执](../../../data/references/075-e18057-pubchem-full-source-fingerprint-2026-11-29.json)

NP60 在 E18057 出分前选作第二盲面板。其 60 个匿名查询和 98 张谱均绑定原 **0.511** 复现归档，原榜 MRR@25 **0.431564**、前 25 命中 **48/60**。已有向量仅来自 FPNet A。新增 CPU 入口沿用原 C34 的 A/B 与半权重 Fold0，输出 **60×10,226** 位向量及相对原位 `f·z` 的逐题误差。分子式提案沿用原 C34 顺序与独立 COCONUT 提名，对后者无质子化谱的 **13** 题保留弃权。两个盲输入包均已编译和核对挂载，等 E18057 独立计分确认有原榜漏题被召回后依序封存。下一轮切片可挂载原 PubChem 完整快照。 [三模型缓存](los_np60_fpnet_cache.py) · [盲式提案](los_np60_pubchem_formula_proposals.py) · [调度回执](../../../data/references/075-np60-pubchem-transfer-inputs-2026-11-29.json)

在原 FIDDLE/C34 前五式并集内，使用拟合公式先验重新排序。对 42 个已有 LOTS 见证的原榜漏题，按原前二并集的逐题名额共分配 **113** 槽，真式 **40→39**。统一每题两个槽时为 **36→38**，统一五槽时为 **40→41**。此处只计真式位置，主要原预算继续使用原顺序。 [等预算公式计分](../../../data/references/075-e180-los-prior-fixed-union-2026-11-28.json)
