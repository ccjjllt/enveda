# SIRIUS 原生加合物碎片树

私有 Kaggle CPU 作业仅挂载 SIRIUS 官方 Linux 软件包、E18057 匿名实测谱和固定分子式名单。6.5.4 的 **6** 次 CLI 均在碎片树计算前要求登录，返回码虽为 0，实际产出 **0** 棵树。源码显示工作流前统一检查 CLI 登录和许可。 [6.5.4 官方发行](https://github.com/sirius-ms/sirius/releases/tag/v6.5.4) · [运行回执](../../../data/references/075-e18057-sirius-native-formula-smoke-2026-11-29.json) · [CLI 源码](https://github.com/sirius-ms/sirius/blob/v6.5.4/sirius_cli/src/main/java/de/unijena/bioinf/ms/frontend/Run.java)

旧版用官方 4.9.3 Linux headless 原包，Kaggle 得到 **150,358,867** 字节并封存实测 SHA-256。此版本的官方 `formula` CLI 入口可直接构建本地工作流，命令明确关闭数据库和同位素选项。重跑继续使用 6.5.4 的同一匿名谱与 22 个候选槽，核对相同输入封签。 [4.9.3 官方发行](https://github.com/sirius-ms/sirius/releases/tag/v4.9.3) · [4.9.3 CLI 源码](https://github.com/sirius-ms/sirius/blob/v4.9.3/sirius_cli/src/main/java/de/unijena/bioinf/ms/frontend/Run.java) · [旧版软件包回执](../../../data/references/075-sirius-493-release-2026-11-29.json) · [旧版复验回执](../../../data/references/075-e18057-sirius-native-formula-smoke-493-2026-11-29.json)

4.9.3 首版在六题均返回退出码 0，输出 **0** 棵树。日志显示后续候选被当成未匹配的位置参数。发行标签的 CLI 定义与发布包字节码确认白名单逐项解析，为每个候选重复一次 `--formulas` 即可传入完整名单。发布依赖也确认 `none` 数据库模式和六种原生离子的组成，导出源码逐化合物写出 `formula_candidates.tsv`。重跑保留同一份匿名输入、22 个公式槽与导出核验。原暂存的逗号名单版本经 Kaggle API 确认尚未受理，已更换本地派发脚本。 [4.9.3 参数定义](https://github.com/sirius-ms/sirius/blob/v4.9.3/sirius_cli/src/main/java/de/unijena/bioinf/ms/frontend/subtools/sirius/SiriusOptions.java#L133-L166) · [导出源码](https://github.com/sirius-ms/sirius/blob/v4.9.3/sirius_cli/src/main/java/de/unijena/bioinf/projectspace/summaries/FormulaSummaryWriter.java#L70-L104) · [修复回执](../../../data/references/075-e18057-sirius-native-formula-smoke-493-2026-11-29.json)

修正版 `/2` 在 Kaggle 断网完成。六种原生加合物均返回合法树分数，计 **17/22** 个候选式，拒绝行 **0**。按加合物分别为 `[M+K]+` **2/2**、`[M+NH4]+` **4/4**、`[M+Na]+` **3/4**、`[M-2H2O+H]+` **1/3**、`[M-H2O+H]+` **3/4**、`[M-H2O-H]-` **4/5**。已独立读取同一版本并核对匿名输入、结果及封签的 SHA-256。六题验证不含结构标签。 [逐题回执](../../../data/references/075-e18057-sirius-native-formula-smoke-493-2026-11-29.json)

在 57 道题的 201 张谱中，以谱数和字典序选每题主加合物，逐题对齐冻结公式榜。每种主加合物按固定散列选一题，合计六题。每题合并 FIDDLE、C34、公式先验三个原榜各自前两式，按原来源顺序去重。批量写入该题主加合物下的所有匿名谱，前体取最接近组内中位数的一次实测，谱峰保留原质量与强度，仅剔除无效数值和零强度。`.ms` 输入只有 MS2；同位素评分和筛选均关闭。 [输入格式](https://v6.docs.sirius-ms.io/io/#sirius-ms-format) · [固定公式全榜回执](../../../data/references/075-e18057-complete-formula-head-2026-11-28.json)

逐题留存请求候选、未返回候选、导出加合物、原 `TreeScore` 和输入输出 SHA-256。接受的行必须来自固定白名单，导出加合物须保持原离子电荷与净原子变化，导出前体分子式须等于中性式加该变化。回执中的覆盖只表示 CLI 碎片树可运行。 [复验入口](sirius_native_formula_smoke.py) · [运行回执](../../../data/references/075-e18057-sirius-native-formula-smoke-2026-11-29.json)

覆盖成立后，在全 57 题冻结 FIDDLE 与 C34 各前两式的合并名单。同名次优先 FIDDLE，重复分子式只占一个槽。原次序、实测谱树分和错谱树分共享候选与调用预算；只重排有树分的槽。实测谱与错谱的直接比较使用两边共同有分的槽，并报告有至少两个共同得分槽的题数。错谱供体匹配原加合物和扫描数，使用中位中性质量差 10 Da 内最近的其他身份。仅替换碎片峰，保留目标的实测前体。骨架隔离在独立计分时复核。报告各原加合物的覆盖、首式及前二式命中和 MRR；公式名额对 LOTS 已见证漏题的覆盖随后用物理候选名单独立评分。

57 题的匿名预测包已使用 `/2` 的真实输入、结果和封签字节构建并验证摘要。独立计分包单独挂载结构标签和 LOTS 见证。后台在首段实物候选精排受理后接续提交。 [匿名预测与独立计分入口](sirius_native_formula_eval.py) · [运行回执](../../../data/references/075-e18057-sirius-native-formula-eval-2026-11-29.json)
