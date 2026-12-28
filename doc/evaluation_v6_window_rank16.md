# v6 窗口级闭环评测

2026-12-09 已核验正式评测完成：256 个 episode 全部成功，888 条参考请求有效，无截断。统一窗口口径的对照结果见 [v6 与 v5-rank16 评测报告](evaluation_v6_vs_v5_rank16_20261209.md)。训练已经完成 3 epochs / 1407 steps，训练指标见 [训练记录](training_v6_window_rank16.md)。

本次评测固定最终 checkpoint-1407，与 v5-rank16 最终权重的比较口径一致。验证 loss 最低点在 step 900，但该步没有保存 checkpoint；保留的第二轮权重为 step 938，不能把 step 900 的 loss 当成 step 938 的验证结果。本次没有自动换用第二轮权重。

```text
/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/
  ei-songlinze-qwen35-sft-20261208-v6-window-rank16/
    v0-20261208-083458/checkpoint-1407
```

## 数据一致性与计分

冻结输入位于 `data/fine_label_v6_eval_20261209/`，源集合为 `data/fine_label_v5_eval_20261203/`。使用完全相同的 256 个验证 episode、664 个主窗口和 224 条计数参考。其中跨版本子集 180 个 episode / 624 条，补充子集 76 个 episode / 264 条。四卡按完整 episode 划分为 63、64、64、65 个，episode 内串行。

逐条验证 v6 验证样本等于对 v5 冻结样本的既定转换，并与训练时的 val.jsonl 哈希匹配。episode ID、主窗口核心边界、图片路径与顺序保持一致。目标改为五项 `window_checks`，正类证据保留原文并附 `subtask_index`；计数目标、observed_actions、count_locations、final_omission 保持原值。评测 manifest 沿用 v5 的中性边界元数据，不能用其中旧协议名称判断模型输出格式；输出合约由 bundle.json 固定。

主窗口先移除教师历史，再填入模型此前生成的 observed_actions；动作仍按 L2 描述。计数使用模型输出的定位和恢复、原始三视角视频及相同的 4/2/1 FPS 策略。因此 224 条冻结计数样本用于确定参考目标，闭环计数实际选帧可以随模型定位变化，与 v5 的行为一致。

五项异常按窗口各计一次，输出各项正类 precision、recall（检出率）、F1、四类混淆矩阵、整体一致率与 macro F1。unknown 和 not_applicable 独立计分，非法输出和依赖失败导致未执行的后续窗口保留在分母中。遗漏只在最后一个窗口计分；计数另报 observed_count 和 verdict。标签真值仍是冻结的教师标注，证据语义没有用字符串匹配计分。

窗口标签不会扩散为各个 L2 的标签。计数筛选需要判断某个 L2 是否存在错物体证据时，只使用模型明确给出的正类证据位置；没有正类证据的位置在内部计数接口中使用 unknown 占位，不导出为 L2 预测、不参与计分。`result.json` 的 `aggregated_window_labels` 是五项窗口标签按 `1 > unknown > 0 > not_applicable` 的聚合；遗漏、未完成动作和计数仍分别保留，没有将历史 unfinished_actions 回填到当前窗口。

**v6 窗口级 F1 不能直接与旧报告中的逐 L2 F1 作差。** 正式比较需要把保存的 v5/v5-rank16 逐 L2 预测用同一优先级聚合后，在相同的 664 个窗口上重新计分；计数和最终遗漏可沿原粒度比较。

## 执行与产物

入口使用与 v5 相同的 BF16、每图 512 tokens、65536 序列上限、16384 patch 视觉分批、temperature=0、max_new_tokens=8192，以及四个独立 GPU worker。模型、冻结输入、训练 Prompt 和代码哈希写入计划；续跑时拒绝配置或源文件漂移。原始调用、输入、模型文本、逐 episode 结果、失败状态和结构化预测均保留。

```bash
# 数据已经准备好；仅首次创建新目录时执行，不覆盖已有 bundle。
# .venv/bin/python scripts/v6_episode_evaluation.py prepare

# CPU 预检；不加载模型、不提交作业。
bash scripts/run_v6_episode_evaluation.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v6

# 以下命令会真正提交四卡 GPU 评测；该默认目录已有完成产物，不应重复启动。
bash scripts/submit_baige_train.sh eval-v6

# 已有四卡环境时运行；或续跑已建立计划的同一实验。
bash scripts/run_v6_episode_evaluation.sh run
bash scripts/run_v6_episode_evaluation.sh resume
# 云端续跑：
BAIGE_EVAL_ACTION=resume bash scripts/submit_baige_train.sh eval-v6

# 完成后仅在 CPU 重合并已有结果。
bash scripts/run_v6_episode_evaluation.sh merge
```

正式输出：`output/ei-songlinze-qwen35-test-20261209-v6-window-rank16-closedloop/`。预检在 `tmp/<任务名>/preflight/`，提交预览在 `tmp/<任务名>/submission_preview.json`。正式结果包含 `episode_plan.json`、`inputs/`、`evaluation_sources/`、`episodes/<id>/{calls.jsonl,result.json,evaluation.json}`、`predictions.jsonl`、`metrics.json`、`metrics.csv`、`semantic_review.html`。

模型格式错误会停止该 episode 并提交已验证前缀和未执行行；基础设施错误不提交该 episode，续跑时重新执行未提交的 episode。已提交 episode 校验 calls/result 哈希后复用。运行锁避免同一目录被两个协调进程同时写入。

CPU 回归覆盖窗口正类证据、非核心索引拒绝、格式错误、动作历史回填、正常计数与恢复、无效输出分母、基础设施错误不提交，以及 precision/recall/F1。已有 v4 闭环、计数观察协议和窗口聚合测试同时通过。GPU 推理的实际吞吐、截断率和异常检出效果需正式评测后报告。
