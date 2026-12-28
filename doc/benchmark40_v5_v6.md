# 四版 Qwen 的 40 条人工 benchmark 数据

数据目录：`data/benchmark_object_sop_visible_l2_40_20261209/`。
来源：同级 `glove_sop_nonsense_quality_check/benchmark_object_sop_visible_l2_40/`。
本轮将数据转换为闭环推理输入，不调用标注 API。数据准备完成与 GPU 评测完成分别记录。

2026-12-09 转换完成并通过 CPU 校验：40 条 episode、232 个原始 L2、235 个有效子任务、95 个主窗口，最长窗口为 78.0667 秒；生成 2200 张图片和 95 个原生视频描述文件。最长视频输入在 CPU 上实际解码为 `[158, 3, 512, 512]`，胸部画面 PTS 与目标采样时刻的最大偏差为 0.00667 秒。切窗及窗口标签转换的 10 项已有测试通过。校验记录位于 `tmp/ei-songlinze-qwen35-test-20261209-bench40-v5-v6-closedloop/data_preflight.json`。尚未提交 GPU 评测。

## 数据与真值

- `episodes.jsonl`：40 条 episode 的 SOP、中性边界、有效子任务与原 L2 的映射、三路视频绝对路径、由 SOP 提取的计数动作。
- `ground_truth.jsonl`：episode 级物体正确性、SOP 正确性、可见性及端到端人工真值。`fail` 表示错误正类。没有逐 L2 或窗口级人工真值。
- `source/`：原始名单、人工复核说明、中性标注、视频清单与来源报告快照。原标注的动作描述只在此保留，不进入模型输入。
- `windows.jsonl`：共享的 strict80/core4 窗口。最多 4 个核心子任务，前后各 4 秒上下文且受视频边界限制，含上下文严格小于 80 秒。超长 L2 使用已有 `strict_windows.py` 拆分，保留父 L2 和分片编号；不创造分片标签。
- `inputs/{v5-rank16,v5-video,v5-full,v6}.jsonl`：每条含一条 user message、窗口元数据和媒体引用。没有 assistant 答案。`{{OBSERVED_ACTIONS_HANDOFF}}` 必须在运行时填入本模型此前生成的动作，首窗填 `[]`；后续窗不能始终填空历史。
- `media/`：三视角 2 FPS 拼图及首尾姿态图，复用原 benchmark 的 FFmpeg 抽帧和拼图函数。每张采样拼图最多四个时刻，每个时刻从上到下为 HEAD、左腕、右腕。`sampling.json` 保存全精度采样时间。该目录的 `prompt.txt` 是媒体渲染入口的空模板产物；实际 Prompt 以 `inputs/` 为准。
- `clips/`：视频版 `.clip.json` 描述文件，以内容 SHA-256 命名。采样为拼图采样点加首尾姿态时刻后排序去重，复用训练时原生视频转换函数。模型运行时再读取原始三路视频并组帧，不提前转码。
- `dataset.json`、`media_integrity.json`、`conversion_sources/`：数据摘要、文件与原始视频 SHA-256、转换源码及 Prompt 快照。
- `models.json`：四张卡与四版 checkpoint 的固定对应关系、checkpoint 元数据和权重 SHA-256、独立结果目录。此文件是计划清单，不是白鸽提交凭据。

计数动作只从 SOP 提取。计数定位、恢复、动作片段和密集采样必须由本轮模型输出产生，不使用历史 Astra 定位或计数结论。计数复核沿用 v5 的 4/2/1 FPS 策略；60 秒以内用 4 FPS，超过 60 秒用 2 FPS，超过 120 秒用 1 FPS。

## 模型与资源计划

统一任务名：`ei-songlinze-qwen35-test-20261209-bench40-v5-v6-closedloop`，单机四卡，每张卡一个独立模型进程，分别遍历全部 40 条 episode。沿用每图 512 tokens、65536 序列上限及冻结 ViT 每批 16384 patch 的限制。

| GPU | 模型 | 固定 checkpoint | 输入/输出协议 |
|---|---|---|---|
| 0 | v5-rank16 | `ei-songlinze-qwen35-sft-20261203-2300episodes-v5-rank16/v0-20261203-032711/checkpoint-1407` | 拼图 / `subtask_checks_v2` |
| 1 | v5-video | `ei-songlinze-qwen35-sft-20261205-v5-video-rank16-retry2/v0-20261205-142100/checkpoint-1407` | 原生视频 / `subtask_checks_v2` |
| 2 | v5-full | `ei-songlinze-qwen35-sft-20261207-v5-full-3ep/v0-20261207-144808/checkpoint-938` | 拼图 / `subtask_checks_v2` |
| 3 | v6 | `ei-songlinze-qwen35-sft-20261208-v6-window-rank16/v0-20261208-083458/checkpoint-1407` | 拼图 / `window_checks_v1` |

checkpoint 路径均相对于 `QWEN_CHECKPOINT_ROOT`；`models.json` 保存完整绝对路径。结果计划放在 `output/<统一任务名>/<模型>/`，人工真值统一在 episode 层计分。

专用入口为 `scripts/benchmark40_evaluation.py` 和 `scripts/run_benchmark40_evaluation.sh`，白鸽提交模式为 `eval-bench40`。原 `eval-v5-*` 和 `eval-v6` 入口继续绑定原 256 条验证集。

## 调度与执行

2026-12-09 已接入调度和计分，CPU 全量预检与四卡提交预览通过，尚未提交 GPU 评测。11 项新增测试覆盖四版真实闭环函数、模型历史、错误计数、定位恢复、无效输出、失败隔离、续跑及计分；原生视频和 v6 闭环的 15 项已有测试通过。真实 Swift `transformers` 模式还对最长主窗口做了空历史输入编码：v5 拼图 26559 tokens，v6 拼图 26448 tokens，原生视频 23989 tokens；加默认 8192 输出预算均低于 65536。视频网格为 `[79,32,32]`。该检查不代表 GPU 生成、显存峰值或效果指标已经测得。记录见 `tmp/<任务名>/inference_encoding.json`。

```bash
# CPU 预检，不启动模型生成；记录数据、checkpoint、源码和依赖版本。
bash scripts/run_benchmark40_evaluation.sh preflight

# 单任务、四张 A800 的提交预览。
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-bench40

# 正式提交。
bash scripts/submit_baige_train.sh eval-bench40

# 中断后续跑：沿用原输出目录，跳过已提交完成记录的 episode。
BAIGE_EVAL_ACTION=resume bash scripts/submit_baige_train.sh eval-bench40

# 已有结果仅重新聚合计分，不调用模型。
bash scripts/run_benchmark40_evaluation.sh merge
```

每个子进程只看到分配给它的一张 GPU，完整遍历 40 条 episode；episode 内串行传递自身的累计动作历史。v5-full 直接加载 step 938 的完整模型；三版 LoRA 加载对应基座与 adapter。视频版共用 v5 的闭环历史、计数定位和恢复流程，仅转换视觉传输；v6 不将窗口标签广播成 L2 标签。

单模型进程失败时，其他三个进程继续执行。全部进程结束后生成对照报告，未完成模型标记为 incomplete，任务以非零状态退出。`resume` 跳过已提交的 episode，在独立 `attempt-NNNN` 目录重试未提交的 episode，保留之前的调用、图片和失败回复。格式无效的模型输出保存有效前缀，记录为 `invalid_model_output`，不自动用教师答案或重试覆盖。

运行目录固定 `plan.json`，包含输入快照、checkpoint、代码及库版本。改变权重、输入、生成长度或协议必须使用新输出目录；修改实现后也不能混用旧结果。运行中使用文件锁防止两个调度器同时写入同一目录。

可设置 `EVAL_OUTPUT`、`EVAL_BUNDLE_DIR`、`EVAL_DEVICES`、`EVAL_MAX_NEW_TOKENS`。白鸽透传 `BAIGE_EVAL_OUTPUT` 和 `BAIGE_EVAL_BUNDLE_DIR`；生成长度默认 8192。结果位于 `output/<任务名>/<模型>/`，不写入 benchmark 数据目录。

## 计分定义与产物

计分单位是整个 episode，错误正类是 `fail`。先聚合模型全部有效 L2 或窗口判断，再分别对照人工物体、SOP、可见性三项标签。不同类别的错误不能互相替代：人工 SOP 为 fail、模型仅报可见性 fail，SOP 仍是漏检。源 benchmark 不提供人工逐 L2 标签，也没有结构化的全部错误事件清单，因此不计算 L2 定位准确率，不声称自动验证原因文字或具体错误事件一致性。

| 人工维度 | 模型聚合来源 |
|---|---|
| 物体正确性 | `object_error` |
| 可见性 | `object_visible`，1 表示可见性不合格 |
| SOP 正确性 | `wrong_order`、`wrong_execution`、`extra_action`，加末窗遗漏、未完成动作、计数复核 |
| 端到端 | 上述任一维度报错即 fail |

聚合优先级为错误 > 不确定 > 正常。任一有效 L2/窗口出现正类，即认为该 episode 检出了该维度的错误；全部适用判断正常才报 pass。计数动作由模型自行定位及复核，观察值由程序与 SOP 要求比较产生 pass/fail/uncertain。需要计数但缺少有效结论时，SOP 至少为 uncertain。未完成或格式无效的 episode 在没有已验证错误证据的维度上为 uncertain，不把缺失当成正常。

每个维度报告 TP、FP、FN、TN、错误类 Precision/Recall/F1、Accuracy、覆盖率、不确定/缺失数量、完整混淆矩阵和对应 episode ID。全部 40 条始终保留在 Accuracy 分母，所有人工 fail 始终保留在 Recall 分母；不确定/缺失的人工正例进入 FN，人工负例不算 TN。Precision 的分母为模型实际报错的 TP+FP。另报告三项人工标签同时判对的 episode 数与比例。端到端指标作为补充，主要比较三个维度各自的检出效果。

- `<模型>/episodes/<episode>/attempt-NNNN/calls.jsonl`：每次实际输入、媒体路径、原始模型输出、结束原因及耗时。
- 同目录 `result.json`、`accepted_counts.json`、`episode_prediction.json`：有效结构化结果、计数及 episode 汇总；`evaluation.json` 为带哈希的完成记录。
- `<模型>/episode_predictions.jsonl`、`metrics.json`：逐 episode 的聚合判断与该模型人工真值指标。
- 根目录 `comparison.json`、`comparison.csv`：四模型对照及完整性状态。
- 根目录 `review.html`：人工标签、模型判定、错误证据与位置的逐条复核页面。
- `tmp/<任务名>/evaluation_preflight.json`、`submission_preview.json`：CPU 预检与提交预览，均不代表已提交。

## 重建与校验

```bash
# 首次生成；目标已存在时拒绝覆盖。更改转换规则请使用新的 --output。
source scripts/activate_ffmpeg.sh
.venv/bin/python scripts/prepare_benchmark40.py prepare

# 校验冻结数据、逐模型输入、窗口覆盖、图片、视频描述文件和原始视频哈希。
.venv/bin/python scripts/prepare_benchmark40.py check
```

转换时核对 v5 与 v6 训练/验证 episode 无重叠；v5-video 复用 v5 的 episode 划分。校验会重建窗口规划，检查核心子任务无遗漏、无重复，核对 v6 Prompt 迁移与训练模板一致，确认输入只含 user message，并验证媒体占位符和采样时刻。`prepare` 成功后自动执行同一校验。
