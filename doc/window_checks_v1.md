# 窗口级标签数据：保留原始异常证据

本次将 v5 拼图数据中的五项 L2 质检标签聚合为窗口级标签，不重新标注、不调用教师模型，不改写原始证据。数据导出入口为 `scripts/aggregate_window_labels.py`，默认输出为 `data/fine_label_v5_window_checks_v1`。

```bash
.venv/bin/python scripts/aggregate_window_labels.py \
  --source data/fine_label_v5_20261202_count_fps421 \
  --output data/fine_label_v5_window_checks_v1
```

输出目录必须不存在，避免覆盖已生成数据。导出先写临时目录，完整校验后再发布到目标目录。图像复用源数据中的绝对路径，使用本数据集时必须保留源媒体。

## 聚合规则

只聚合当前窗口的核心 L2；相邻上下文不参与聚合。每个类别独立按以下顺序取值：

1. 任一核心片段为 `1`，窗口为 `1`。
2. 没有 `1`，但存在 `unknown`，窗口为 `unknown`。
3. 无上述情况且存在 `0`，窗口为 `0`。
4. 全部为 `not_applicable`，窗口为 `not_applicable`。

主窗口的 `subtask_checks` 列表替换为 `window_checks` 对象，包含 object_error、object_visible、wrong_order、wrong_execution、extra_action 五项。各项保留 `label` 字段，仅正类包含 `evidence`。

每条 evidence 增加原始 `subtask_index`；`expected` 和 `observed` 逐字符串原样保留，原顺序和条目数量保留。同一句证据来自不同 L2 时分别保留，不推断它们是否属于同一事件。索引仍是重切后子任务编号，可由 manifest 的 core_l2_mapping 找回原始 L2。

`observed_actions`、`count_locations`、`final_omission` 以及输入教师历史保持原样。计数复核的完整 JSONL 行原样复制。输入主窗口提示词同步替换质检输出规则和示例；SOP、时间边界、视觉判断规则、媒体和历史保持原有内容。

最终窗口的 unfinished_actions 仍引用此前子任务：不能把历史未完成动作机械地标为最终核心窗口的执行错误。后续 episode 汇总应结合该字段处理历史执行错误。遗漏继续由 final_omission 表达，计数继续单独复核。

## 导出结果与校验

保留训练 2300 个 episode / 7493 条样本、验证 256 个 episode / 888 条样本；train_4gpu 为 7496 行。主窗口分别为 5767 / 664 条。

导出时逐条检查核心 L2 对齐、标签取值、正类证据、训练验证 episode 不重叠、媒体路径不变和证据字符串一致。共保留训练证据 2320 条、验证证据 325 条。summary.json 记录标签分布、源数据和产物哈希、转换脚本哈希。

单元测试：

```bash
.venv/bin/python -m unittest discover -s tests -p test_window_label_aggregation.py -v
```

## 训练与评测接入状态

当前交付为独立的数据集和提示词转换。现有训练预检、推理解析和闭环评测仍使用 subtask_checks_v2，尚不支持 window_checks_v1；不能直接用现有 train-v5 / eval-v5 入口指向新数据。没有修改已有默认入口或提交训练任务，也没有把原协议的 prompt_contract / validation_report 复制成新协议的验证凭据。

后续接入需要新增窗口级协议校验与评分；对比实验应在统一的窗口级、episode 级口径下评估，L2 定位另行衡量。
