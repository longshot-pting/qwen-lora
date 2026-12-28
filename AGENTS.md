# 项目 Agent 约定

适用于本仓库及其子目录。用户当前任务中的明确要求优先于本文；历史实验不因新增规则而批量改名、移动或重跑。

## 项目入口

- 本项目使用 Qwen3.5-4B 和 ms-swift 进行数采手套质检训练与评测。先阅读 `README.md` 中与当前任务相关的实验说明。
- 优先复用 `scripts/submit_baige_train.sh`、对应版本的 `run_*` 入口和配置文件；本地 Python 使用 `.venv/bin/python`。
- 任务名和路径的配置入口包括 `scripts/current_training_dataset.sh`、`scripts/v4_training_config.sh`、`scripts/v5_training_config.sh`，评测另见对应版本的 Python 入口。新增实验时同步更新提交入口、执行入口和说明，避免各处默认值不一致。

## 训练与评测命名

- 沿用项目已有规范：`ei-<姓名全拼>-<模型>-<模式>-<YYYYMMDD>-<实验标识>`。本项目责任人标识为 `songlinze`，模型标识为 `qwen35`。
- 名称只用小写字母、数字和中划线，以字母开头、字母或数字结尾；新任务名控制在 63 个字符以内。实验标识必须包含数据版本及能区分本次实验的关键配置，过长时优先省略样本数量。
- 正式微调用 `sft`；评测及显存探测沿用现有入口的 `test`，分别以 `closedloop`、`teacher`、`memory` 等后缀区分。已有 `eval` 名称保留。
- 新实验日期使用创建日的八位日期。沿用已有实验进行续跑时保留原任务目录；独立重试使用 `-retry1`、`-retry2` 等后缀，改变数据、模型或超参数时使用独立实验名及目录。
- 示例：训练 `ei-songlinze-qwen35-sft-20261208-v5-full-3ep`；闭环评测 `ei-songlinze-qwen35-test-20261208-v5-full-epoch2-closedloop`；显存探测 `ei-songlinze-qwen35-test-20261208-v5-full-memory`。
- 本地详细规范见 `doc/训练任务命名规范-v1.md`（该文件被 Git 忽略，缺失时按本文执行）。

## Checkpoint 与产物位置

本文使用 `QWNE_CHECKPOINT` 表示正式训练 checkpoint 的根目录，固定为：

```bash
QWNE_CHECKPOINT=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/
```

- 现有脚本使用 `QWEN_CHECKPOINT_ROOT` 配置同一目录；`QWNE_CHECKPOINT` 为本文的路径名称约定，脚本执行仍使用已有的 `QWEN_CHECKPOINT_ROOT`。
- 每次训练写入 `<QWEN_CHECKPOINT_ROOT>/<训练任务名>/`；允许 ms-swift 在其下创建 `v<版本>-<时间戳>/checkpoint-<step>/`。训练日志、训练参数、数据摘要及 Prompt 源码快照随实验保存在该训练目录中。
- 评测结果和显存探测写入 `<仓库>/output/<任务名>/`；数据集及冻结的验证输入写入 `<仓库>/data/<数据版本>/`；持久技术说明写入 `doc/`。
- 临时脚本、提交预览和可重建中间文件写入 `<仓库>/tmp/<任务名>/`，短期进程临时文件可用 `/tmp`。新增预检产物也放在该临时目录，入口默认路径应同步配置。
- 新正式训练不得将 checkpoint 写入仓库 `output/`、`tmp/`、`/tmp` 或工作目录根部。修改输出路径时检查提交脚本和容器内入口最终生效的路径。
- 评测固定到明确的 checkpoint 绝对路径及 step，记录对应数据版本和 Prompt 合约；不要用含糊的“最新 checkpoint”替代实验选定的权重。
- checkpoint 保存频率与保留数量以该实验已确定的配置为准。新实验必须明确设置并记录保存策略；清理时不得自行推断只保留最终步，应保留仍用于评测、对照或续训的权重及配套状态。

## 执行与可复现性

- 提交前使用已有的 `DRY_RUN=1` 和 CPU preflight 核对任务名、数据版本、checkpoint、输出目录与 GPU 配置；依任务需要运行对应的数据校验或显存探测。
- 改动训练配置或评测方法时更新相关记录。区分命令预览、已提交、运行中和已完成，结果以实际日志与产物为依据。
- 保留数据划分、Prompt 合约与源码快照。闭环评测使用模型自身历史；教师历史评测使用独立名称和目录，报告中明确评测方式。
- 新实验写入独立目录；只有明确续跑且输入与协议兼容时才复用已有结果目录。

## 清理约定

- 清理前区分可重建临时文件和正式产物，检查目录是否仍被任务使用。不要仅根据文件日期、`preflight`、`retry` 或失败状态判断可删除性。
- 可清理项目范围内已不用的缓存、提交预览和经核对有原始来源的重复预检输入；保留正式评测的预测原文、逐 episode 记录、指标、日志、报告、发布凭据和复现快照。
- 不删除运行中任务的文件或锁文件，不把正式评测的 `inputs/` 当普通缓存清理。checkpoint 的清理与普通临时文件清理分开处理。
- 批量清理记录删除路径、大小、理由及必要校验信息，保存到 `doc/artifact_cleanup_<日期>.json`；该文件按现有 `.gitignore` 规则保留在本地。
