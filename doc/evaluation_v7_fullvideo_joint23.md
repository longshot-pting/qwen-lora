# v7 全视频验证集评测（2026-12-10）

评测使用已成功完成三轮训练的最终 `checkpoint-756`。四张 GPU 各加载一份模型，按完整 episode 分片。正式评测已完成，256 条 episode 均为 completed；实际结果及与 v5-video 的逐项对照见 [结果报告](../output/v7_vs_v5_video_20261210/report.md)。下文保留准备时的 CPU 校验与执行协议。

固定权重：

```text
/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261209-v7-full2fps-joint23-r2-retry1/v0-20261209-134429/checkpoint-756
```

训练验证总 loss 在 step 500 最低，但该步未保存 checkpoint。第二轮保存的是 checkpoint-504。此次先使用最终权重，对齐 v6 最终权重的选择方式，不把 step 500 的指标归给 checkpoint-504。

## 数据与对照口径

冻结包为 `data/fine_label_v7_eval_20261210/`。复用 v6 的全部 256 个验证 episode、原视频、SOP、中性 L2 时间边界，以及完全相同的 224 条计数参考。跨版本子集 180 条，补充子集 76 条；不使用 40 条人工 benchmark 替代本验证集。

v7 输入来自训练时冻结的 r2 验证数据：整段 2 FPS、四时刻三视角拼图，首尾附端点图。每个 episode 一次主请求，六项分类标签按 `[4,4,4,4,4,3]` 分组。输入中去除 assistant 答案和分类目标，不包含教师 observed_actions 或前窗历史。

v6 原来有 664 个主窗口，v7 只有 256 个全视频主请求。因此不能直接比较旧报告的窗口级 F1。新入口将 v6 已保存的窗口预测按 `1 > unknown > 0 > not_applicable` 聚合到 episode；双方均将历史 `unfinished_actions` 归入 `wrong_execution`。漏步骤独立计分。v7 标签与原冻结教师标签的聚合结果逐项一致，未重新标注。

输出六项的混淆矩阵、多数类基线、准确率、macro-F1、错误正类 precision/recall/F1、预测类别分布，并对全部验证集和两个子集分别统计。计数保持原动作粒度，另报 observed_count 与 verdict。错误理由保留供人工阅读，不用文本相似度充当判定正确率。

## 推理与计数

加载 LoRA 前注册与成功训练快照一致的 v7 插件，检查 adapter 内确有 `quality_head.weight [23,2560]` 和 bias `[23]`。分类头读取训练所用的最后一个输入 token 状态，每组 softmax 后取 argmax，保存全部类别概率。unknown 是独立类别，不施加置信度阈值。

分类通过 ms-swift 4.1.3 的 `_infer(..., pre_infer_hook=...)` 接入真实编码输入；该版本公开的 `infer` 不接受这个 hook。分类前向不缓存，随后语言头自回归输出错误 evidence 与 count_locations。分类结果不写入语言提示词，因此两头可能不一致；另存 `head_evidence_disagreement`。语言输出错误不抹去已经得到的六项分类；截断和格式错误保留原文与状态，后续不能执行的计数仍在分母中。

计数复核继续使用 v6 的归档提示词、数量提取与解析程序、4/2/1 FPS 采样、三视角拼图、判定逻辑。片段由 v7 自己的 `count_locations` 定位，不能用 224 条参考中的教师定位替换。错物体筛选只使用分类为错物体且语言证据明确指向的 L2，不把全视频标签扩散到所有 L2。

**与 v6 的动作候选恢复差异：** v7 没有 observed_actions。原 `count_location_candidates` 只会对有动作描述支持的缺失定位发起恢复。这里传入空动作历史，既不捏造动作描述也不扩大恢复候选到所有 L2，因此没有定位的计数项记为 uncertain。密集计数本身的提示词、采样与判定不变，但端到端计数定位/恢复能力并非完全相同。`count_locations`、`count_reviewed_action_ids`、计数结论和原始调用全部留档，便于区分定位失败与观察次数错误。

四卡独立 worker，BF16、每图 512 tokens、视觉分批 16384 patches、上下文上限 131072、temperature=0、生成上限 8192。验证样本中最大完整训练序列为 104154 tokens（含参考答案），其加 8192 仍小于上限；不截断视频输入。正式 GPU 评测已完成全部 256 条验证 episode。

## 执行

```bash
# 冻结包已准备；不要再次覆盖创建。
# .venv/bin/python scripts/v7_episode_evaluation.py prepare

bash scripts/run_v7_episode_evaluation.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v7

# 正式提交命令：
bash scripts/submit_baige_train.sh eval-v7

# 同一实验发生中断时使用 resume，不改 checkpoint、协议或数据。
BAIGE_EVAL_ACTION=resume bash scripts/submit_baige_train.sh eval-v7
# 只在 CPU 上重新合并已提交的逐 episode 产物：
bash scripts/run_v7_episode_evaluation.sh merge
```

正式目录：`output/ei-songlinze-qwen35-test-20261210-v7-joint23-final-closedloop/`。

预检、测试和提交预览放在 `tmp/ei-songlinze-qwen35-test-20261210-v7-joint23-final-closedloop/`。正式目录保存 `episode_plan.json`、源码快照、冻结参考、逐 episode `calls.jsonl/result.json/evaluation.json`、`predictions.jsonl`、`metrics.json` 和 `semantic_review.html`。缺失预测保留在分母；基础设施故障不写 episode 完成标记，续跑重试。恢复时核对 checkpoint、数据、代码、原始媒体和 v6 对照结果，拒绝漂移。

## CPU 验证记录

8 项评测回归测试通过，覆盖输入去除教师答案、全部冻结文本目标校验、非法定位拒绝、历史未完成动作聚合、计数桥接、缺失预测保留分母、语言失败后保留分类、基础设施错误不提交，以及真实 Swift 多模态编码与小型 Qwen/LoRA 保存加载后的分类加自回归生成。测试使用真实 tokenizer 和图像处理器，未加载生产 4B 权重，也没有使用 GPU。

256 条实际验证输入全部通过分类前缀一致性校验，11,162 张拼图 SHA-256 与渲染归档一致。最长纯输入为 104096 tokens；分片为 64 / 64 / 64 / 64 个 episode。256 条合成完美预测和 224 条计数参考的完整 merge smoke 通过，合成结果未冒充实际 v7 指标。提交预览确认四卡、最终 checkpoint-756 和独立输出目录。

预检日志、`preflight/cpu_input_audit.json`、`tests.log`、`merge_smoke_report.json`、`submission_preview.json` 均在上述临时任务目录。共享 ffmpeg/ffprobe 运行时亦已检查可执行。

## 与 v5-video 的实际结果对照

使用 v5-video 最终 checkpoint-1407 的已归档闭环评测；验证输入和 manifest 的 SHA-256 与本轮冻结参考一致。主阶段按 episode 聚合原始逐 L2 输出，双方将历史未完成动作纳入 wrong_execution，计数复核独立统计。v5-video 的 2172863 在后续计数恢复时失败，但主窗口输出完整有效，主阶段保留；未执行计数仍留在分母。

主阶段六项错误 micro-P/R/F1：v5-video 为 61.05% / 33.53% / 43.28%，v7 为 42.47% / 17.92% / 25.20%。计数动作级错误 P/R/F1：v5-video 为 39.66% / 46.00% / 42.59%，v7 为 29.33% / 44.00% / 35.20%。计数聚合到有参考的 137 条 episode 后，F1 为 45.65% → 52.83%；这一宽松口径不要求命中真正出错的 action_id，需与动作级结果同时阅读。

复现命令为 `.venv/bin/python scripts/compare_v7_v5_video.py`。完整逐项表、两个子集、混淆矩阵、计数聚合归因及提交哈希核对位于 `output/v7_vs_v5_video_20261210/`。评分衡量与冻结 Astra 标签的一致性，不是人工真值准确率。
