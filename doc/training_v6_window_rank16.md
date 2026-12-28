# v6：窗口级聚合标签，原始证据监督

v6 使用窗口级五项质检标签替代逐 L2 五项标签，其余训练设置对齐已完成的 v5-rank16 拼图实验。从相同 Qwen3.5-4B 基座重新创建 LoRA，不从 v5 adapter 续训。数据为 `data/fine_label_v6_window_checks`；划分、图像、教师 observed_actions 历史和计数采样沿用 v5。训练 2300 个 episode / 7493 条，四卡清单 7496 行；验证 256 个 episode / 888 条。

五项标签独立按 `1 > unknown > 0 > not_applicable` 聚合，只覆盖 JUDGE 核心片段。异常证据每条附原 subtask_index，expected / observed 文本及条目顺序完整保留。observed_actions、count_locations、final_omission 和独立计数请求保留。

## 训练设置与路径

| 设置 | v6（与 v5-rank16 对齐） |
|---|---|
| 基座 | Qwen3.5-4B |
| LoRA | rank 16、alpha 64、all-linear |
| 训练资源 | 单机四卡 A800 80GB、BF16 |
| batch | 每卡 1、梯度累积 4、有效 batch 16 |
| 优化 | AdamW、学习率 1e-4、cosine、5% warmup、weight decay 0.1 |
| 随机种子 | seed / data_seed 42 |
| 训练长度 | 3 epochs，预计 1407 步 |
| 视觉 | 冻结 ViT 与 aligner、每图 512 tokens、视觉分批 16384 patches |
| 序列 | 上限 65536、packing=false、超长样本删除策略；预检须确保无超限 |
| Loss | assistant token 交叉熵，ignore_empty_think，无字段加权 |
| 验证及保存 | 每 100 步验证，每轮保存，保留 3 个 checkpoint |

训练名：`ei-songlinze-qwen35-sft-20261208-v6-window-rank16`。

checkpoint、日志、训练参数和源码快照保存在 `QWEN_CHECKPOINT_ROOT/<训练名>/`；预期逐轮保存 step 469、938、1407，不自动删去前两轮权重。

显存探测名：`ei-songlinze-qwen35-test-20261208-v6-window-rank16-memory`，输出在仓库 `output/<探测名>/`。复用 v5 的 16 条显存探测样本，仅转换对应主窗口目标和提示词；探测不保存 checkpoint、不运行验证。

## 数据与入口

```bash
# 首次导出或续做中断的 CPU 校验；已完成的数据集不可覆盖。不调用教师模型。
.venv/bin/python scripts/v6_dataset.py prepare
.venv/bin/python scripts/v6_dataset.py check

# CPU 检查及命令预览，不提交 GPU 作业。
DRY_RUN=1 bash scripts/run_v6_experiment.sh train
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v6
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v6

# 单独执行以下命令才会提交对应作业。
bash scripts/submit_baige_train.sh probe-v6
bash scripts/submit_baige_train.sh train-v6
```

预检检查全部主窗口转换、原始证据和历史保留、原计数请求保留、数据划分与四卡 padding、图像路径存在，以及 tokenizer 文本长度加每图 512 token / 2048 包装预算的序列上界。summary.json 固定产物哈希；prompt_contract.json 固定新模板、转换和训练入口源码。训练启动前再次校验，并将数据摘要、验证报告、Prompt 合约及源码归档到训练目录。

新数据与模板的支持范围是 SFT 及训练过程的 teacher-forced 验证 loss/token accuracy。eval-v5 生成式评测仍解析旧协议；v6 使用新建的 eval-v6 窗口级闭环入口，详见 [评测说明](evaluation_v6_window_rank16.md)。

2026-12-08 配置验证完成，未提交 GPU 作业：全量 8381 条样本及 170877 张复用图像检查通过，最大保守序列预算 40453 tokens。实际 ms-swift CPU 编码抽查 val 第 331 条（68 张图的计数请求）为 33730 tokens，第 373 条（19 张图的窗口请求）为 13033 tokens。四项聚合测试、四项 v6 训练入口/归档/参数对齐测试和六项已有教师历史评测回归测试通过。本地训练命令、训练与探测提交预览、编码检查记录位于 `tmp/ei-songlinze-qwen35-sft-20261208-v6-window-rank16/`。

## Prompt 原文变化

完整新模板：[qwen_window_checks_v1.md](../scripts/prompts/qwen_window_checks_v1.md)。逐行原文对照：[v6_prompt_changes.diff](v6_prompt_changes.diff)。

1. 判定范围：

旧：`Judge each JUDGE subtask once.`（原模板的 JUDGE 带反引号）

新：`Return one set of five checks for the union of the JUDGE core subtasks in this window. Use subtask indexes to locate positive evidence; do not output a check row for every subtask.`（JUDGE 带反引号）

2. 五项输出和聚合语义：

旧：`For every judged subtask return five independent checks...`

新：`Return window_checks with exactly five independent checks...`，并明确 `Priority is 1 > unknown > 0 > not_applicable.`，解释每个分支的适用条件。

3. 证据定位：

旧：`a nonempty list of objects with exactly expected and observed`；位置由外层逐 L2 行给出。

新：`a nonempty list of objects with exactly subtask_index, expected, and observed`；位置移至每条证据，非异常项仅有 label。

4. 顺序错误：由逐 L2 正类行改为窗口任一核心动作参与倒序即判 1，仍要求对每个受影响 L2 给证据、使用截至该片段的已观察进展，不凭未来动作解释较早判断。

5. 未完成动作：最终核心中的未完成动作设置 `window_checks.wrong_execution.label=1` 并提供带 subtask_index 的证据；历史窗口的 unfinished_actions 继续单独报告，供 episode 汇总处理。

6. JSON 示例及顶层字段：`subtask_checks: [...]` 改为 `window_checks: {...}`。count_locations、observed_actions、final_omission 的字段和语义保持原样。所有原始物体判定、可见性允许条件、SOP 执行错误定义、输入采样、核心/上下文边界和英文输出要求均保留。

## L2 7 的 not_applicable 示例

episode 2294446 的最终窗口覆盖 L2 5、6、7。L2 6（38.37–50.70 秒）完成折袜；L2 7（50.70–52.07 秒）是收尾片段。原始 observed_actions 只列 L2 5、6，末尾采样图显示双手已不再接触袜子。因此物体错误、可见性、顺序、执行四项 not_applicable 与“无新的适用操作”相符；extra_action=0 表示未见额外操作。非异常标注没有原始文字理由，此解释来自动作记录和采样画面，并非教师额外提供的理由。它不是因模糊或遮挡而被置为 unknown。


## 2026-12-09 完成训练后的指标

实际完成 3 epochs / 1407 steps，耗时 33449.5 秒（9 小时 17 分 30 秒）。checkpoint-469、938、1407 均已保存。可训练参数约 3246 万，占总参数 0.7101%。下表训练指标为每轮 469 个 step 日志的算术平均，不是按 token 数加权的总体指标。

| 轮次 | 平均训练 loss | 平均训练 token accuracy | 平均 grad norm |
|---|---:|---:|---:|
| 1 | 0.479669 | 86.63% | 1.0315 |
| 2 | 0.336708 | 89.59% | 0.8882 |
| 3 | 0.254438 | 91.70% | 1.0093 |

| 验证 step | 验证 loss | 验证 token accuracy |
|---|---:|---:|
| 100 | 0.485693 | 86.31% |
| 400 | 0.400724 | 88.07% |
| 800 | 0.368631 | 88.73% |
| 900（最低 loss） | 0.364240 | 88.87% |
| 1000 | 0.376705 | 88.86% |
| 1407（最终） | 0.372964 | 88.95% |

训练平均 loss 从第一轮到第三轮下降 46.96%。验证 loss 在第二轮末附近最低，第三轮回升后稳定，最终比最低值高 2.40%；训练仍改善而验证不再改善，出现轻微过拟合迹象。token accuracy 仍小幅上升，说明预测对错比例和错误 token 的置信度变化并不完全同步。这里的 accuracy 是教师强制解码下的 token 准确率，不能据此断言异常 F1 或幻觉减少。

学习率峰值为 1e-4，cosine 衰减到 0。记录的 grad norm 范围 0.6602–3.0639，训练 loss/token_acc/grad_norm 均为有限数。四卡峰值 allocated 显存 24.21–24.76 GiB，峰值 reserved 显存 25.38–26.13 GiB。未见数值发散。

v6 改变了输出目标和 token 构成，因此 loss/token accuracy 不应与 v5-rank16 原值直接用于判断质检能力优劣；需要生成式评测，并统一窗口级计分口径。当前评测固定最终 checkpoint-1407，第二轮 checkpoint-938 保留供后续对照；step 900 没有保存权重，不能将其验证 loss 归给 checkpoint-938。

[训练曲线](../output/v6_training_analysis_20261209/training_curves.png)、[完整数值与来源哈希](../output/v6_training_analysis_20261209/summary.json)、[逐次验证 CSV](../output/v6_training_analysis_20261209/validation.csv)。数据来自训练目录的 trainer_state.json、logging.jsonl 及四卡显存日志；可通过 `.venv/bin/python scripts/analyze_v6_training.py` 重建。
