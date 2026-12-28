# v5-rank16 最终模型：Astra 教师历史固定输入评测

## 评测定义

协议：`qwen_v5_teacher_history_fixed_inputs_v1`。

- 模型：v5-rank16 的最终 `checkpoint-1407`，rank 16 / alpha 64；从已有 v5 固定 bundle 读取并校验模型、训练步数和输入快照。
- 全量验证：256 个 episode、888 条样本，其中主窗口 664 条、计数复核 224 条。另汇总 180 个跨版本 episode 及其余 76 个 episode。
- 输入：直接使用训练时哈希一致的 `val.jsonl` 的 `messages[:-1]` 和 `images`，保留 Astra 教师历史。当前样本的 assistant 答案仅作评分，不传给模型。
- 计数：直接使用训练时归档的计数图片和 observation-only Prompt，不运行模型定位、恢复或重新取帧。verdict 由 observed_count 和要求次数按现有规则派生。
- 四张卡各加载一份相同模型，按 episode 分配任务；各样本独立，不传播新生成的动作历史。单条格式错误不会阻止后续样本；基础设施错误终止任务。
- BF16、非 thinking、每图 512 tokens、序列上限 65536、视觉分批上限 16384 patches、temperature=0、最大输出 8192 tokens。

本轮继续使用训练时拼图输入，不使用原生视频。这是与 Astra 的标签一致性评测，不是闭环能力或人工真值准确率评测。相对闭环评测同时消除了模型历史误差和计数定位差异，因此计数提升不能全部解释为历史收益。

## 预检、运行与提交

在仓库根目录执行：

```bash
# CPU 预检，生成 teacher_plan.json；不加载模型或提交任务。
bash scripts/run_v5_teacher_evaluation.sh preflight

# 百舸提交预览，不提交。
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5-rank16-teacher

# 提交一机四卡任务。
bash scripts/submit_baige_train.sh eval-v5-rank16-teacher

# 已分配四卡的环境中直接运行。
bash scripts/run_v5_teacher_evaluation.sh run
```

默认输出：`output/ei-songlinze-qwen35-test-20261204-2300episodes-v5-rank16-teacher/`，与既有闭环结果分离。CPU 预检会在该目录固定计划；随后 `run` 会校验并使用该计划。

本地可设置 `EVAL_OUTPUT`、`EVAL_BUNDLE_DIR`、`EVAL_DEVICES`、`EVAL_MAX_NEW_TOKENS`。提交百舸使用 `BAIGE_EVAL_OUTPUT`、`BAIGE_EVAL_BUNDLE_DIR`；路径必须为绝对路径。修改已固定的最大输出长度、输入或 checkpoint，需要使用新的输出目录。

```bash
# 续跑已有目录：完整提交的 episode 不重复执行；中断 episode 重跑。
BAIGE_EVAL_ACTION=resume bash scripts/submit_baige_train.sh eval-v5-rank16-teacher

# 本地续跑或仅合并。
bash scripts/run_v5_teacher_evaluation.sh resume
bash scripts/run_v5_teacher_evaluation.sh merge
```

## 交付与复核

- `teacher_plan.json`：checkpoint 内容哈希、验证输入哈希、四个 shard、样本数及协议。
- `teacher.worker0.log` 至 `teacher.worker3.log`：逐卡日志。
- `episodes/<id>/calls.jsonl`：实际输入、原始输出、格式状态。
- `episodes/<id>/evaluation.json`：完整 episode 提交记录，用于安全续跑。
- `predictions.jsonl`、`metrics.json`、`metrics.csv`：完整结果与各维度一致率、异常 precision/recall、macro-F1。
- `semantic_review.html`、`semantic_review.jsonl`：理由、动作及图片复核。页面明确标记教师历史固定输入。

无效输出保留在指标分母。理由不通过字符串匹配评判，仍需语义与图像审查。该运行不复用闭环生成结果。
