# 比赛规则、数据与远端工作流

更新于 2026-12-01。历史实验及恢复方式见 [研究归档](../archive/research-archive.md)。

## 比赛与数据要点

- 每个分子最多提交 25 个有序 SMILES，以分号分隔。**MRR@25** 使用 RDKit `2026.03.3` 去立体与互变异构归一化后，按 `InChIKey14` 与重原子组成匹配。
- **运行约束**：纯 code 赛（`is_kernels_submissions_only=true`），提交已 `COMPLETE` 的断网 Notebook 版本。比赛给 CPU 和 GPU 版本各 9 小时上限。最高已验证的 0.511 复现采用 T4×2。每日 5 次提交（北京 08:00 重置），最多选 2 个最终提交。合队截止 2026-12-07 23:59 UTC，最终截止 2026-12-14 23:59 UTC。[比赛规则](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/) · [正式复现回执](../data/references/075-public-0511-submission-2026-11-28.json)
- **外部数据边界**：允许 CC-BY-NC 及更宽松开源资源与公开预训练模型（MIST/MassSpecGym、DreaMS、GLACIER/ICEBERG、CFM-ID 4、ChEBI/LIPID MAPS、COCONUT、Enveda-180、GNPS-NIST14-MATCHES）。**严禁 NIST 本体及其衍生权重**。主办方要求参赛者能用代码和许可数据重建中间产物，并保留从排行榜移除不可复现成绩的权利。[中间产物复现说明](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/760376#3557917) · [排行榜处理说明](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/752541#3545027)
- **本地数据（`data/raw/`，不入 Git）**：`train.parquet`（2.8 GB，2,539,608 行 / 275,810 结构）、`test.parquet`（4.6 MB，1,213 谱 / 400 分子，实为训练集 1:1 占位副本）、`sample_submission.csv`（43 KB）。隐藏测试约 400 分子 / 1,500 谱 / 10 类 adduct。

## 算力与操作流程

- 正式推理使用 Kaggle 断网 GPU。`jiyujia` 用于已绑定其私有输入的推理。用户已授权 `ccjjllt`、`qingyu1232` 和 `zhuating` 的 GPU。后两个账号已加入团队并各自完成一轮 Tesla T4 训练。按剩余配额、并发和所需产物的实际读取权限安排算力。跨账号挂载用精确版本逐项核验权限，认证只在进程内生效。[四账号配额核验](../data/references/075-kaggle-gpu-availability-2026-11-30.json) · [qingyu1232 指纹训练回执](../data/references/075-native-sccf-retrieval-2026-11-29.json) · [zhuating 难负样本训练回执](../data/references/075-native-hard-pairs-m060-2026-11-29.json) · [Colab 操作](../AGENTS.md)
- 用私有断网作业验证完整推理，核对正式版本为 `COMPLETE`，并检查可见 `submission.csv` 的 400 行、ID 和每行 1–25 个候选。若使用 `COMMIT_MODE='fast'`，确认可见输出符合预期且 `IS_RERUN` 进入完整推理。用 `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k <owner>/<slug> -v <version> -f submission.csv -m "..."` 手动提交。 [提交预检](../data/references/075-v80-c34-submission-readiness-2026-12-01.json)
- 隐藏评测按提交版本的硬件配置从头重跑。该管线历史约 4.5–5.5 小时。可见输入是训练集副本，可见回放用于校验流程与输出。 [Kaggle 隐藏重跑说明](https://www.kaggle.com/code-competition-debugging)
- 凭据仅在进程内切换。使用 Kaggle Python SDK 时，在启动解释器前设置 `KAGGLE_API_TOKEN`，因为模块导入时会初始化默认客户端。长作业可用 `/private/tmp` 的一次性脚本记录精确版本和终态，完成后删除脚本和临时日志。
