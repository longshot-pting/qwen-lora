# v5-video merger：两套闭环评测

训练已完成3轮、1407步。本轮评测统一选最终checkpoint，与原v5-video的最终步选点方式一致：

```text
/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger/v0-20261212-061202/checkpoint-1407
```

## 验证集

复用原v5-video的 `data/fine_label_v5_eval_20261203` 冻结参考和 `data/v5_native_video_rank16/val.jsonl`，256个episode、888条参考（664主窗口、224计数），其中180个跨版本episode。初始化逐行核对Prompt、assistant参考、相机及采样描述，四卡按完整episode分片，每卡同一模型独立副本。

使用原生三视角512×512、每时间组256视觉tokens、主窗2FPS、模型定位后的计数4/2/1FPS。非thinking、temperature=0、max_new_tokens8192、max_length65536、视觉分块16384 patches。动作历史来自当前模型，参考assistant答案只用于评分。计数和主阶段沿用v5分开统计协议。

```bash
bash scripts/run_v5_video_merger_evaluation.sh validation preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5-video-merger

# 正式GPU提交：
bash scripts/submit_baige_train.sh eval-v5-video-merger
```

重试输出：`output/ei-songlinze-qwen35-test-20261213-v5-merger-closedloop-retry1/`。原目录的计划与当前模型、代码或推理配置指纹不一致，失败后保留；重试生成独立计划。输出保留 `episode_plan.json`、冻结 `inputs/`、每episode原始调用、`predictions.jsonl`、`metrics.json`及语义复核页。它衡量与冻结教师标签的一致性，不是人工真值。

## 人工40条benchmark

直接复用 `data/benchmark_object_sop_visible_l2_40_20261209`，源为用户指定的相邻仓库 `benchmark_object_sop_visible_l2_40/`。预检核对原始人工标签、边界和视频清单，以及冻结数据、媒体哈希。40个episode、95个窗口和三项人工真值与原v5-video完全相同；不重建输入、不重跑其他模型。

四卡改为同一merger模型的四个副本，按完整episode分片。沿用原benchmark的原生视频transport、动态计数定位/恢复、SOP计数聚合、unknown计分及错误类定义。分别报告物体、SOP、可见性和端到端P/R/F1，不能仅凭episode判错推断命中了人工具体原因。

```bash
bash scripts/run_v5_video_merger_evaluation.sh benchmark preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-bench40-v5-video-merger

# 正式GPU提交：
bash scripts/submit_baige_train.sh eval-bench40-v5-video-merger
```

输出：`output/ei-songlinze-qwen35-test-20261213-v5-video-merger-bench40/`。包含各episode attempt的原始调用/结构化输出、模型 `metrics.json`、`comparison.csv/json`、`review.html` 和复用原v5-video结果的 `baseline_comparison.json`。原结果不覆盖。

## 加载、续跑及验证

公共 `load_engine` 检查adapter的 `modules_to_save`。仅对完整merger模型，在PEFT加载之前将基座merger置FP32，随后为merger启用与训练相同的BF16计算。CPU测试验证非BF16可表示的FP32更新仍逐位保持、视觉特征与参考一致，并完成真实PEFT原生视频生成。推理不导入训练插件，不修改Swift训练准备钩子。

两套入口支持 `run/resume/merge`。本地续跑：

```bash
bash scripts/run_v5_video_merger_evaluation.sh validation resume
bash scripts/run_v5_video_merger_evaluation.sh benchmark resume
```

百舸续跑设置 `BAIGE_EVAL_ACTION=resume`、`BAIGE_EVAL_OUTPUT=<原结果绝对路径>`，并用 `BAIGE_JOB_NAME=<独立retry名称>` 提交对应模式。显式切换checkpoint或输入协议必须使用独立目录。评测固定checkpoint路径、权重哈希、代码、输入及软件版本，配置变化时拒绝混用旧计划。

当前已完成两套CPU数据预检、完整merger加载/生成集成测试及提交预览。尚未提交GPU评测，暂无新模型闭环指标。
