# v7 全视频人工 benchmark（2026-12-10）

本轮复用 `data/benchmark_object_sop_visible_l2_40_20261209/` 的全部 40 条人工复核视频和真值，使用 v7 最终 `checkpoint-756`。不重新标注、不读取教师动作历史。单机四张 A800 80GB，各加载一个 v7 副本，按 episode 分片。

固定 checkpoint：

```text
/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261209-v7-full2fps-joint23-r2-retry1/v0-20261209-134429/checkpoint-756
```

主阶段与 v7 训练及验证集推理一致：整段视频一次性输入，2 FPS，四时刻三视角拼图，保留首尾图；每张完整拼图最多 512 个视觉 tokens，上下文上限 131072，生成上限 8192，BF16、temperature=0、视觉编码分批 16384 patches。23 维分类输出按 `[4,4,4,4,4,3]` 分组取 argmax，语言头输出错误 expected/observed 和计数所在子任务索引。没有 observed_actions、前窗历史或逐窗主阶段调用。

最长视频约 268.43 秒。23 条视频涉及独立计数，共 40 个动作；片段完全由模型定位，复核使用原 v7 的 4/2/1 FPS 流程和归档提示词，没有参考定位或计数结论。缺失定位且没有动作描述支持时不进行候选恢复，结果为 uncertain。

## 数据与评分

新冻结包为 `data/benchmark40_v7_fullvideo_20261210/`。`inputs.jsonl` 只含 episode ID、单条 user message 和拼图路径；`episodes.jsonl` 只含 SOP、中性时间边界、视频路径等原 benchmark 元信息。人工真值单独保存在 `ground_truth.jsonl`，不会传入模型。`count_inputs.jsonl` 复用已有窗口输入作为计数流程的中性时间区间，不用于主阶段推理。

沿用 `benchmark40_metrics.score`：物体错误、SOP 错误、可见性错误分别计算 P/R/F1，再报端到端错误。SOP 汇总 wrong_order、wrong_execution、extra_action、final_omission 和独立计数 verdict；任一 fail 即 fail，否则存在不确定或缺失则 uncertain。人工 benchmark 没有六个分类项或每个计数动作的独立真值，因此不声称可以分别衡量它们的 P/R/F1。

主阶段分类即使后续语言或计数失败也保留。原始六项分类、主阶段三项聚合、最终含计数聚合、计数定位及观察值均保存。不确定、失败和缺失 episode 保留在分母。已有四版模型的人工 benchmark 结果只读取并复核，不重新运行或改写。

## 执行与产物

```bash
bash scripts/run_v7_benchmark40.sh prepare
bash scripts/run_v7_benchmark40.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-bench40-v7
bash scripts/submit_baige_train.sh eval-bench40-v7

# 中断后在原输出目录续跑；已提交的 episode 不重复推理。
BAIGE_EVAL_ACTION=resume bash scripts/submit_baige_train.sh eval-bench40-v7
# CPU 合并
bash scripts/run_v7_benchmark40.sh merge
```

任务名：`ei-songlinze-qwen35-test-20261210-v7-bench40-full2fps`。正式输出放在同名 `output/`，预检、测试、提交预览和凭据放在同名 `tmp/`。

准备过程复用 v7 原始渲染器、采样计划和全视频 Prompt 构造器。CPU 预检逐一核对图片 SHA-256、原视频 SHA-256、实际 Swift 输入 token 长度、分类所用前缀与训练前缀的一致性、训练/验证集无重叠、checkpoint 结构。执行计划冻结源码、权重、输入及媒体；resume 拒绝漂移。每个失败尝试保留在独立 attempt 目录，只有可计分结果写入提交标记。

正式结果包含 `metrics.json`、`episode_predictions.jsonl`、与已有四版模型并列的 `comparison.json/csv`、`review.html` 及逐 episode 原始调用。源码快照和冻结参考随评测目录保存。状态以提交凭据和实际日志为准。

## 实际结果：与 v5-video 比较

双方完成 40/40 条 episode，80 个 episode 提交标记及原始文件哈希均已核对，重建聚合后与官方指标一致。以下错误正类 P/R/F1 均以百分数表示。

| 维度 | v5-video P / R / F1 | v7 P / R / F1 | F1 变化（百分点） |
|---|---:|---:|---:|
| 物体错误 | 80.00 / 36.36 / 50.00 | 80.00 / 36.36 / 50.00 | 0.00 |
| SOP 错误（含计数） | 62.50 / 62.50 / 62.50 | 50.00 / 56.25 / 52.94 | -9.56 |
| 可见性错误 | 100.00 / 61.11 / 75.86 | 100.00 / 33.33 / 50.00 | -25.86 |
| 端到端任一错误 | 100.00 / 67.74 / 80.77 | 95.83 / 74.19 / 83.64 | +2.87 |

三类错误 micro-F1 为 64.94% → 51.35%，三项全部正确为 14/40 → 11/40。可见性少检出 5 条；SOP 少检出 1 条、误报增加 3 条。端到端多检出 2 条、误报增加 1 条，但 v7 的 23 个端到端真阳性中有 7 条只在人工标为正常的其他类别报错；v5-video 为 0 条。因此端到端提高不代表类别判断整体改善。

计数阶段对总 SOP 判断的贡献：v5-video 在主阶段 TP/FP=2/3 的基础上新增 8/3，最终为 10/6；v7 从 2/5 新增 7/4，最终为 9/9。v5-video 实际密集复核 38/40 个计数动作，v7 为 40/40。这里的 TP/FP 按总 SOP 人工标签计算，不是独立计数动作真值。

详细结果位于 [报告](../output/v7_vs_v5_video_benchmark40_20261210/report.md) 和同目录的 `summary.json`、`comparison.csv`。CPU 复现：`.venv/bin/python scripts/analyze_v7_benchmark40.py`。本实验同时改变视觉输入表示、时域范围和监督方式，不能只归因于分类头；40 条样本的差异也不足以证明稳定泛化结论。
