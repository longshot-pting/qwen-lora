# v4 最终 checkpoint 验证集闭环评测

使用已完成的 `ei-songlinze-qwen35-sft-20261130-1000episodes-v4 / v0-20261130-041308 / checkpoint-591`，在原验证集 219 个 episode 上做生成评测。四张 A800 80GB 各加载一份基座和 LoRA，episode 间并行，episode 内严格串行。

本入口读取训练任务保存的 `training_dataset_summary.json`，按其中 SHA256 从当前数据或 `manual_review_backups` 找回当时的文件，复制到本次输出的 `inputs/`。当前数据目录后来更新过英文提示词、答案和部分标签，因此不能直接用当前 `val.jsonl` 代替这次 checkpoint 的验证版本。

## 执行口径

- 主窗口沿用冻结验证集的严格切窗、图片和提示词。首次调用清空动作历史，后续窗口只注入该模型此前通过校验的 `observed_actions`，每个 episode 重新清空。参考答案和参考历史只用于评分；推理前完整删除参考历史段落。
- 加载 checkpoint 同目录保存的 `qwen_prompt_sources/`，检查其 Prompt 契约，保持主窗口及计数提示词与训练版本一致。
- 最多 4 个核心片段，每窗含上下文严格小于 80 秒。全部 219 个 episode 对应 571 个主窗口、310 个参考计数复核样本，共 881 行评分参考。
- 计数位置来自模型输出。未定位时调用现有 1 FPS 视觉恢复流程，再按模型位置从原视频取帧复核。不会读取教师计数位置；实际计数图可能与参考图片不同。恢复调用和无对应参考行的计数动作也完整保存。
- 每张卡一个独立进程，BF16、每图最多 512 tokens、上下文加输出最多 65536 tokens、每次最多生成 8192 tokens、temperature=0、关闭 thinking。
- 格式错误中止该 episode，保留已通过校验的前缀；后续未运行参考行仍计入分母。基础设施错误会使任务失败，续跑时重做未提交完成标记的 episode。
- `metrics.json/csv` 提供五项子任务标签、最终遗漏及逐动作计数的一致率、macro F1、异常 precision/recall。它们衡量教师标签一致性；描述、理由和证据的语义质量通过复核材料判断，不按文字字符串匹配评分。

## 提交百舸

在项目根目录执行：

```bash
# 仅预览任务参数，不提交。
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v4

# 正式提交：使用现有百舸队列、镜像和 PFS 配置，申请四张卡。
bash scripts/submit_baige_train.sh eval-v4
```

默认任务名和输出目录：

```text
ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop
output/ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop/
```

如果在百舸网页手动建任务，配置与训练任务相同的镜像和 PFS 挂载，选择单节点四卡，启动命令为：

```bash
set -euo pipefail
cd /mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/glove_quality_check_qwen
export EVAL_OUTPUT="$PWD/output/ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop"
mkdir -p "$EVAL_OUTPUT"
bash scripts/run_v4_episode_evaluation.sh 2>&1 | tee -a "$EVAL_OUTPUT/eval.log"
```

外层执行脚本需启用 `set -euo pipefail`，以便正确传递管道中推理程序的失败状态。运行使用共享项目的 `.venv/bin/python`；可以用 `PYTHON_BIN` 指定同样已装好 ms-swift、PyTorch 和 PEFT 的环境。无需重新训练或合并 LoRA。

## CPU 预检与已有四卡环境

```bash
# 不加载模型、不申请 GPU；校验 checkpoint 契约、冻结数据、219 条 episode、
# 主窗口边界、图片和源视频的可访问性，并生成四卡分片。
# 此目录仅用于预检，与正式输出分开。
EVAL_OUTPUT="$PWD/output/v4_episode_evaluation_preflight_local" \
  bash scripts/run_v4_episode_evaluation.sh plan

# 已有四卡机器直接运行。
bash scripts/run_v4_episode_evaluation.sh
```

可设置 `EVAL_OUTPUT`、`EVAL_DEVICES=0,1,2,3`、`EVAL_MAX_NEW_TOKENS`、`ADAPTER`、`MODEL_ID`。默认 checkpoint 已固定为本次最终 checkpoint-591，未使用 `v4-en`。主窗口图片按训练时完整性清单核对大小；所有媒体的大小与修改时间、输入文件哈希、模型权重和运行代码哈希都会写入计划，工作进程、合并和续跑时再次校验。

## 查看结果

| 文件 | 内容 |
|---|---|
| `semantic_review.html` | 可按 episode、主窗口/计数、标签差异、异常参考、格式错误和截断筛选；并排查看模型/参考答案、实际输入与图片 |
| `semantic_review.jsonl` | 全部 881 个参考样本的模型输出、参考答案、标签差异、实际输入及待填写的人工复核字段 |
| `metrics.json` / `metrics.csv` | 生成结果的结构化标签一致性、异常 precision/recall、无效输出及 episode 状态统计 |
| `predictions.jsonl` | 按原验证行号合并的 881 条结果，未运行行保留原因 |
| `episodes/<id>/result.json` | 单个 episode 各窗口、模型动作历史、计数位置、计数结果和最终聚合结果 |
| `episodes/<id>/calls.jsonl` | 每次实际调用的完整 Prompt、图片路径、原始输出、耗时、finish_reason，包含恢复调用 |
| `episodes/<id>/inputs/` | 模型计数定位/恢复流程重新生成的实际输入图 |
| `episodes/<id>/evaluation.json` | episode 完成标记及提交结果，用于断点续跑 |
| `episode_plan.json` / `validation_episode_ids.json` | 固定配置、来源哈希、媒体记录、四卡分片及完整 episode 清单 |
| `v4.worker0.log` … `v4.worker3.log` / `eval.log` | 工作进程和整体日志 |

网页可直接在共享文件系统上打开；也可以在有访问权限的开发机通过现有端口转发方式查看：

```bash
.venv/bin/python -m http.server 8000 --bind 127.0.0.1 \
  --directory output/ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop
```

然后打开 `http://127.0.0.1:8000/semantic_review.html`。`review_assets/` 中是指向实际图片目录的符号链接，保留原 PFS 图片即可，不会复制整套媒体。整个输出目录脱离原 PFS 后，图片链接需要同步对应媒体才能使用。

建议先看失败/截断调用及标签差异，再查看标签一致但动作描述或理由可能不符合画面的样本。重点检查跨窗口顺序和遗漏判断、证据是否指向可见动作、计数动作定位与计数解释。人工复核字段保存在 JSONL 中，HTML 页面用于浏览。

## 中断后续跑或重新汇总

在四卡环境下沿用原输出目录：

```bash
bash scripts/run_v4_episode_evaluation.sh resume

# 所有 episode 已完成，只重新生成指标和复核报告（无需 GPU）。
bash scripts/run_v4_episode_evaluation.sh merge
```

百舸重新提交续跑任务时，可以换新任务名，并明确指向原输出目录：

```bash
BAIGE_JOB_NAME=ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop-retry1 \
BAIGE_EVAL_ACTION=resume \
BAIGE_EVAL_OUTPUT="$PWD/output/ei-songlinze-qwen35-test-20261130-1000episodes-v4-closedloop" \
  bash scripts/submit_baige_train.sh eval-v4
```

确认原任务已经停止后再续跑。已提交完成标记的 episode（包括格式无效的模型输出）视为本轮已有结果；尚未完成的 episode 从头重做。修改代码、输入或生成设置后需要使用新的输出目录，避免混合不同条件下的结果。
