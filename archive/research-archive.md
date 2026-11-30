# 已停止的研究

2026-11-30 更新。当前实验和正式分数见 [075 当前研究](../rounds/075-frontier/progress.md)，版本、输入和逐题证据见 [机器回执](../data/references/)。

## 基线沿革

- 001–067 从早期 GLACIER 和扩库的 **0.323**，推进到 065a N-1c 的 **0.488**。随机留出与公榜多次反号，停用旧 TPU、硬负例重训和简化面板。
- 068a N-1c `LAM=0.35` 为 **0.492**（`58412029`），源码仍在。069–074 的 kNN **0.492**、ICE **0.491**、对齐 **0.490**，严格门无动作，放宽后误提候选。
- 075 公开方案锚点为 Taeyang **0.495**、goodpjw **0.498**、Pablo **0.506**、Koushik **0.511**。有条件 NPX、VT 去填槽和 C41 组合正式仅 **0.505**，停止该组合。作者 VTLP **0.509** 和母体谱 **0.512** 的部分中间产物生成规则未公开。 [组合回执](../data/references/075-v80-guarded-npx-v4-formal-submission-2026-11-29.json) · [0.512 核验](../data/references/075-public-0512-parent-spectrum-evidence-2026-11-30.json)

## 放弃原因

| 方向 | 实测结果与处置 |
| --- | --- |
| 早期异构体换首与跨式重排 | 075c/d 有结构曝光或输入不等量，整线 **0.492→0.381**。同式定采集差谱在 MB110 **0.336852→0.314124**，丢 5 个正确首位。前 10/25 或跨式操作在来源之间反号，保留原候选保护。 [异构体](../data/references/075-isomer-contrast-2026-11-28.json) · [范围对照](../data/references/075-c39-depth-routing-2026-11-25.json) |
| 早期首式扩池、负离子与四臂训练 | 旧 E180121 追加 15 个真结构，14 个整线已命中，实际 **0.576114→0.576750**；负离子难负例逐题持平。四臂在 17 题同为 **0.454927**。固定前五和独立结构留出继续沿用。 [早期整线](../data/references/075-e180-full-compare-2026-11-23.json) · [负离子](../data/references/075-negative-hard-comparison-2026-11-24.json) · [四臂](../data/references/075-np-four-arm-2026-11-24.json) |
| MSAlign、DreaMS、指纹降权与物理替代分 | NP60 的 MSAlign **0.44521→0.40776**；DreaMS 全表 **0.336852→0.298518**，丢 7 个正确首位；MB110 同式指纹降权分支 **0.130123→0.091743**。绝对碎片覆盖跨来源反号，EvidenceRank 在 MB110 丢 5 个正确首位。停用直接改榜；保留共用的指纹归一化和对照读档。 [DreaMS](../data/references/075-dreams-native-fp-2026-11-28.json) · [EvidenceRank](../data/references/075-mb110-evidence-rank-assignment-2026-11-29.json) |
| 位点先验、同二聚体与双母体闭合 | 小目录的位点代理有改进，真实谱预筛将两面板真命中 **7→3**；同式前五应用在 E180、MB101 分别降低 **0.008264、0.007426**。同位二聚体在 172 题与 WHUF41 零前 25，酰胺／酯闭合在 64 个旧漏题和 2 个新题无可用母体对。 [位点](../data/references/075-vt-site-transfer-2026-11-28.json) · [二聚体](../data/references/075-whuf42-dimer-rescore-2026-11-28.json) · [闭合](../data/references/075-two-parent-condensation-2026-11-28.json) |
| MS-GPT、MSFlow 与 DualLGD | MS-GPT 两臂各 4,700 次采样，短名单零真结构。MSFlow 的 WHUF 四题盲式及真式臂均 **0/4**，质量合格候选分别 **0/12、0/16**。DualLGD 停在权重下载，由于编码器来源未封闭，未获得独立效果分。 [MS-GPT](../data/references/075-ms-gpt-assets-2026-11-25.json) · [MSFlow 真式](../data/references/075-msflow-whuf-oracle-formula-2026-11-28.json) · [DualLGD](../data/references/075-duallgd-release-2026-11-29.json) |
| UltraMS、MVP、MetGenX 与 SELECT-MS/MS | UltraMS 同池 MB110 **0.247368→0.031869**、E180121 **0.761517→0.146644**。MVP 的 E180121 保首融合 **0.738561**，MetGenX 同口径 **0.748773**，SELECT-MS/MS **0.748432**，均低于 **0.761517**。停止赛用替换，共用候选和评分助手留用。 [UltraMS](../data/references/075-ultrams-e180121-open-transfer-2026-11-29.json) · [MVP](../data/references/075-mvp-e180121-consensus-2026-11-29.json) · [SELECT-MS/MS](../data/references/075-selective-msms-e180121-2026-11-29.json) |
| MS2DeepScore 与其他公开谱图嵌入 | MS2DeepScore 的 E18057 同池前 25 **0.008772→0.000975**，深池 **0.000797**，均只命中 1/57。ChemEmbed 在 E180121 的质量窗零覆盖且训练含 NIST。ANN-SoLo、ScaledMIST 的固定迁移留作对照，未成为可用赛用排序。 [MS2DeepScore](../data/references/075-e18057-ms2ds-measured-analog-2026-11-29.json) · [ChemEmbed](../data/references/075-e180121-chemembed-reference-reach-2026-11-30.json) · [ANN-SoLo](../data/references/075-e180121-annsolo-shortlist-score-2026-11-30.json) · [ScaledMIST 补位](../data/references/075-mist-msg-fixed-pool-rescue-score-2026-11-30.json) |
| 天然产物目录与人工碎片模式 | COCONUT 2026、NP-MRD 对旧质量索引零新增，WineDB **174/174** 已在训练，THEOBROMA **0/63**。CIeaD 的 2,102 个身份覆盖 E180121 和 MB110 的 72 个漏题为零，实验室 ZIP 许可未核实。DeepMet 在 E180121 旧 C41 的 13 个漏题零覆盖。六种 MassBank 人工模式在 121 题中仅触发一次，保护后无新增。 [THEOBROMA](../data/references/075-theobroma-overlap-2026-11-24.json) · [CIeaD](../data/references/075-ciead-catalog-reachability-score-2026-11-30.json) · [DeepMet](../data/references/075-deepmet-e180121-reach-score-2026-11-30.json) · [碎片模式](../data/references/075-e180121-massbank-motif-score-2026-11-30.json) |
| 深池补位、空峰扣除及峰频降权 | MB110 两种 MaxSim 深池重排远低于 C34。E18057 的空峰扣除提高部分前百覆盖，四路均一得一失，锁前 20 后 **0.004386** 持平；峰频降权和实谱相对错谱提名也未补回。E180121 分能量 FPNet 的唯一深池真结构未进前 25，MB110 的 C43 丢弃候选单槽未补回。保留候选池及共用模型入口。 [空峰](../data/references/075-e18057-c34-peak-residual-score-2026-11-30.json) · [错谱补位](../data/references/075-e18057-native-ranklift-tail-score-2026-11-30.json) · [分能量](../data/references/075-e180121-c34-split-fpnet-score-2026-11-30.json) · [C43](../data/references/075-mb110-v80-c43-restore-score-2026-11-30.json) |
| 来源分类换首、合成谱预训练 | 留一来源的分类器在 MB110 **0.306334→0.243001**，25 次交换丢 12 个正确首位。FRIGID、GLACIER 的等预算合成预训练接实谱适配，MassBank＋CASMI 均低于原榜 **0.293896**。停止这些配置。 [来源分类](../data/references/075-v80-source-head-loso-2026-11-28.json) · [FRIGID](../data/references/075-frigid-native-latefit-chain-2026-11-30.json) · [GLACIER](../data/references/075-glacier-matched-latefit-chain-2026-11-30.json) |

## 清理与恢复

- **2026-11-30** 的预清理标签为 `pre-cleanup-2026-11-30`，快照为 `248644dd7ff50bc23fe4e7314870977dddd503bf`（基于 `ddb8e61`）。旧日志可用 `git show pre-cleanup-2026-11-30:rounds/075-frontier/progress.md` 查阅。清理范围为独立失败的生成、异构体、母体拼接和公开模型探针，外加已停止的目录与排序叶脚本。共删除 **64** 个跟踪文件。需要逐路径核查时可运行 `git diff --name-only --diff-filter=D pre-cleanup-2026-11-30 -- rounds/075-frontier`。
- 同批忽略产物为 `artifacts/075-frontier/` 中旧级联、旧 VT/NPF、被替代的 C41 生产包和 MSFlow 构包。另清理研究目录 Python 字节码，以及 `/private/tmp` 中 CIeaD ZIP、THEOBROMA 环境和缓存、WHUF 二聚体工作目录、MSFlow 与 DualLGD 的公开源码克隆。共移除 **18** 组运行包、**14** 个缓存目录、**6** 组临时产物，清理前分配空间约 **405 MiB**，实测可用空间增加约 **402 MiB**。这些本地产物无法从标签恢复，版本和证据见上表。原始比赛数据、机器回执及在跑作业所用输入保留。
- 11 月 16–26 日的标签为 `pre-cleanup-2026-11-16`、`pre-cleanup-069-2026-11-16`、`cleanup-070-dead-2026-11-17`、`pre-cleanup-2026-11-19`、`pre-cleanup-2026-11-26`（`b7c85d7`）。11 月 26 日移除 170 个旧跟踪路径；未跟踪缓存清理使系统可用空间增加约 6.07 GiB。
