# Qwen3.5-4B 600episodes-v3 训练记录

[飞书实验记录](https://ucn81zkkano6.feishu.cn/wiki/Iyo9wF2IZiTxRIkSmXpc7YrknSE#doxcnC5qRMsqSgYNEGLkmGIFnmg)。

记录日期：2026-11-24。正式训练任务 ei-songlinze-qwen35-sft-20261123-600episodes-v3 已于 2026-11-23 完成，3 epochs、351 steps，最终 checkpoint-351 也是已记录验证 loss 最低的 checkpoint；训练及验证总耗时 2 小时 39 分 17 秒。

指标口径：本报告记录实际训练配置、在线训练指标及固定导出验证输入上的 teacher-forced 指标。尚未纳入 v3 的 baseline/微调模型生成对比、异常 precision/recall 或自主回填历史的 episode 评测。

## 方法与 v2 的关键差异

从原始 Qwen3.5-4B 重新进行 LoRA SFT，使用 Qwen 独立维护的 subtask_checks_v2 prompt，将视频窗口缩短为最多 4 个核心 subtask、含上下文严格小于 80 秒，并将每张完整拼图的视觉 token 上限增至 512。主阶段监督五项检查及阳性 expected/observed 证据、observed_actions、计数定位和最终遗漏，移除 last_action、动作 time_s 与主阶段 wrong_count；计数继续使用独立单动作复核。

| **设计项** | **v2** | **v3** |
| --- | --- | --- |
| 主窗口 | 最多 8 个核心 L2；120 秒限制 | 最多 4 个核心 subtask；含上下文严格小于 80 秒 |
| 每张完整拼图视觉 token 上限 | 256 | 512 |
| 主阶段输出 | 逐 L2 标签、独立错误事件、动作及 last_action | 逐 subtask 五项检查；阳性 expected/observed；仅 observed_actions 交接 |
| 训练 / 验证请求数 | 1,367 / 291 | 1,868 / 403 |
| 优化步数 | 258 | 351 |

### v2/v3 训练 prompt 与输出协议的具体差异

[飞书对应章节](https://ucn81zkkano6.feishu.cn/wiki/Iyo9wF2IZiTxRIkSmXpc7YrknSE#doxcnMtH6nD6k7U7CNccZBrqkRe)。核对日期：2026-11-25。对比依据为两次训练实际使用的 train.jsonl / val.jsonl，而不是当前 Astra 模板。v2 与 v3 的主阶段 prompt 和监督输出协议均有变化。

| 对比项 | 600episodes-v2 | 600episodes-v3 |
| --- | --- | --- |
| 主阶段输出协议 | l2_labels + error_events；逐 L2 输出 object/sop 标签及 reasons。 | Protocol: subtask_checks_v2；逐 subtask 输出 subtask_checks。训练版本 v3 与协议版本 v2 是两套编号。 |
| 检查项 | 六项：object_error、object_visible、wrong_order、wrong_execution、wrong_count、extra_action。 | 五项：移除主阶段 wrong_count；其余五项仍独立判断。计数能力仍由第二阶段复核。 |
| 阳性证据 | 同一阳性标签同时需要行内 reason 和匹配的独立 error_event；事件带 dimension、error_type、sop_step、anchor、evidence_start_s/end_s、expected、observed、reversed_sop_steps。 | 阳性检查写成 {label: 1, evidence: [{expected, observed}]}；非阳性只输出 label。删除独立 reasons/error_events、证据时间和倒序步骤列表等字段。 |
| 历史与动作交接 | observed_actions 条目为 l2_index/time_s/action/sop_step/status，另输出 last_action（最后窗口为 null）。 | observed_actions 条目为 subtask_index/action/sop_step/status；移除 time_s、last_action，按列表顺序保留实际动作先后。 |
| 计数定位 | count_locations 使用 action_id + l2_indexes；计数相关 L2 的 wrong_count=unknown，其余为 not_applicable。 | count_locations 使用 action_id + subtask_indexes；第一阶段只定位，不输出 wrong_count，也不声称精确次数。 |
| 遗漏与未完成动作 | 仅最后窗口输出 final_omission；unfinished_actions 用 l2_index 定位较早窗口中未完成的动作。 | 保留末窗遗漏判断及未完成动作回填机制，定位字段改为 subtask_index。 |
| 窗口输入与采样文案 | 最多 8 个核心 L2、120 秒限制；主 prompt 集中列出采样时间戳。 | 最多 4 个核心 subtask、含上下文严格小于 80 秒；主 prompt 说明采样间隔，精确时间戳随图片给出；明确时间片段不一定与 SOP 步骤一一对应。 |
| 独立计数复核 prompt | 单动作复核；按 SOP 定义完整周期，允许以手腕、工具柄等连续轨迹作运动代理；输出 counts/verdict/observed_count/evidence。 | 核心计数规则与输出结构沿用。实际 734 对计数请求的文字差异仅为增加协议行、精简采样间隔描述；图片及监督答案逐条相同。 |

计数阶段逐条核验：训练集 602 对、验证集 132 对，共 734 对。v3 仅增加“Protocol: subtask_checks_v2”前缀，并将“seconds apart, including across sheet boundaries.”精简为“seconds apart.”；每对的图片列表及 assistant 监督答案完全一致。两版均保留原有完整周期和运动代理计数规则。另行准备的 qwen_count_rules_revised.txt 尚未用于本次 v3 训练，不能归入本次变化。

判定原则主要沿用：物体错误与可见性独立；任一同步视角足够辨认即可；容器内操作仍要求内容可辨认且超过一半内底面积可见；倒序涉及的动作均标阳性；从未开始的步骤判遗漏，已开始但最终未完成的步骤判执行错误。v3 的主要变化是输出结构与信息组织，不代表重新标注了全部质检答案；超长 L2 分片复核沿用既有结果。

比较口径：prompt/监督结构、窗口划分和每张完整拼图的视觉 token 预算（256→512，属于视觉配置）同时变化，主阶段请求数也随重切窗口增加。v2/v3 的 loss、token accuracy 和格式通过率不宜直接作为同一任务下的能力排名；检错能力应结合统一标签映射、历史来源和生成口径比较，微调收益需与相同版本 prompt/视觉配置下的基座比较。

实际输入来源：v2 = data/v3_120s_motion_proxy_600episodes_per_action/{train,val}.jsonl；v3 = data/subtask_checks_v2_80s_core4_600episodes_per_action/{train,val}.jsonl。v3 主模板为 scripts/prompts/qwen_subtask_checks_v2.md，构造器为 scripts/qwen_prompt_builders.py。

## 数据与评测口径

| **划分** | **Episode 数** | **窗口质检请求** | **计数复核请求** | **总请求数** |
| --- | --- | --- | --- | --- |
| 训练集 | 492 | 1,266 | 602 | 1,868 |
| 验证集 | 108 | 271 | 132 | 403 |

共 600 个 episode，训练与验证 episode 交集为 0，episode 划分与 v2 相同。窗口重切使主阶段请求增加，计数复核请求数保持不变；四卡训练直接使用 1,868 条请求，无补齐重复样本，每轮实际 117 个优化步。

标签以已保存的 Astra 教师结果为主；23 个超长 L2 拆成 47 个分片，沿用 Codex 对原视频抽帧的分片复核结果。随后仅迁移 Qwen prompt 与输出结构，没有重新调用教师或重新判定标签；这些参考答案不是独立人工真值。主窗口使用 HEAD 和双腕三视角、2 fps，前后各 4 秒上下文；512 token 由每张完整拼图内部的视角和时间格共同使用，计数复核沿用独立视觉输入。

训练与训练期间验证均读取固定导出样本，前序 observed_actions 来自参考答案，不会自行回填模型生成历史。验证集用于训练期间的 loss/token accuracy 评估及 checkpoint 比较，未参与梯度更新；本轮没有独立测试集。

## 实际训练配置

| **配置项** | **实际值** |
| --- | --- |
| 基础模型 / 最终模型 | Qwen3.5-4B / 600episodes-v3 checkpoint-351；从基础模型开始，不续训 v2 或显存探测权重 |
| 微调方法与可训练范围 | LoRA rank=8，alpha=32，target_modules=all-linear；冻结视觉编码器和 aligner |
| 训练规模 | 4 卡；单卡 batch=1；梯度累积=4；有效 batch=16 |
| 学习率 / 调度 / warmup | 1e-4 / cosine / 5% |
| 训练轮数 / 优化步数 | 3 epochs / 351 steps（每轮 117 steps） |
| 精度 / 最大序列长度 | bfloat16 / 65,536 |
| 视觉 token 上限 | 每张完整拼图 512；实际运行日志确认生效 |
| 生成与监督设置 | enable_thinking=false；loss_scale=ignore_empty_think；use_logits_to_keep=true；监督完整 assistant JSON |
| 验证 / 保存 | 每 50 steps 及训练结束时验证；按 epoch 保存，最多保留 2 个 checkpoint |
| 训练及验证总耗时 | 9,557.23 秒（2 小时 39 分 17 秒） |

正式训练四卡 peak_reserved 分别为 71.89 / 72.03 / 71.75 / 71.66 GiB，全局最大 peak_allocated 为 71.07 GiB；四卡均记录到 step 351 的 train_end，训练日志未发现 OOM 或 traceback。这里记录的是正式三轮训练的实测值，与此前 19 步显存探测分开。

## 训练指标与 loss 变化

| **Epoch** | **平均训练 loss** | **平均训练 token accuracy** |
| --- | --- | --- |
| 1 | 0.5399 | 85.80% |
| 2 | 0.3699 | 89.10% |
| 3 | 0.3034 | 90.66% |

| **Step** | **Epoch** | **验证 loss** | **验证 token accuracy** |
| --- | --- | --- | --- |
| 50 | 0.428 | 0.4869 | 87.05% |
| 100 | 0.857 | 0.4299 | 88.12% |
| 150 | 1.283 | 0.4043 | 88.58% |
| 200 | 1.711 | 0.3896 | 88.86% |
| 250 | 2.137 | 0.3874 | 89.14% |
| 300 | 2.565 | 0.3820 | 89.19% |
| 350 | 2.994 | 0.3814 | 89.24% |
| 351 | 3.000 | 0.3813 | 89.23% |

训练 loss 的 epoch 均值从 0.5399 降至 0.3034，训练 token accuracy 从 85.80% 升至 90.66%；全程训练 loss 为 0.4044。训练均值来自在线优化步骤日志的未加权平均，并非用最终 checkpoint 重跑训练集的结果。

验证 loss 从首次记录的 step 50 的 0.4869 降至 step 351 的 0.3813，下降 21.68%；各次已记录验证 loss 均下降，step 200 以后仅再降低约 0.0082。最终验证 token accuracy 为 89.23%，最高值出现在 step 350（89.24%）；两者分别描述不同指标的最优点。

![600episodes-v3 训练及验证曲线](assets/600episodes_v3_learning_curves.png)

600episodes-v3 训练及验证曲线；训练为在线日志，验证为 teacher-forced 指标；虚线为 epoch 边界（117、234 步）。

Token accuracy 衡量给定参考答案前缀时的 token 预测，不等于 JSON 格式通过率、质量标签一致率、异常召回率或完整 episode 正确率。v2 与 v3 的窗口、输出结构、样本数及视觉预算同时变化，不能根据 v2 最终验证 loss 0.3179 与 v3 的 0.3813，或两者 token accuracy 的高低，判断 v3 质检能力提升或退化。

## 结论与后续验证

1. v3 已按实际配置完成 3 轮、351 步训练，checkpoint-351 的验证 loss 最低；在线训练与验证 loss 均下降，后期验证改善趋缓。现有日志支持训练完成与收敛趋势，尚不支持“异常检出优于 v2”的结论。

2. 下一步在相同 v3 验证输入与生成设置下对比基础模型和 checkpoint-351，报告格式通过率、标签一致率及各异常 precision/recall，重点检查 v2 暴露的顺序和计数异常低召回；再单独评测模型自行累积 observed_actions 与自行定位计数的完整 episode 流程。跨 v2/v3 的质量比较需要统一输入、标签映射和评测口径。

## 实验产物与本地核对

以下为本地溯源信息；飞书报告正文不附仓库路径。配置以实际运行的 args.json 为准，指标以 trainer_state.json、logging.jsonl 和四卡显存日志为准。

| **产物** | **位置** |
| --- | --- |
| 实际运行配置 | [args.json](/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/v0-20261123-125959/args.json) |
| 最终 checkpoint 状态及完整训练指标 | [trainer_state.json](/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/v0-20261123-125959/checkpoint-351/trainer_state.json) |
| 训练步骤与结束统计 | [logging.jsonl](/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/v0-20261123-125959/logging.jsonl) |
| 正式训练日志 | [train.log](/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/train.log) |
| 训练时的数据摘要与 prompt 合约 | [training_dataset_summary.json](/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/training_dataset_summary.json) |
| 数据与划分清单 | [manifest.jsonl](../data/subtask_checks_v2_80s_core4_600episodes_per_action/manifest.jsonl) |
| 实际四卡训练输入 | [train_4gpu.jsonl](../data/subtask_checks_v2_80s_core4_600episodes_per_action/train_4gpu.jsonl) |
| 固定验证输入 | [val.jsonl](../data/subtask_checks_v2_80s_core4_600episodes_per_action/val.jsonl) |
| 训练指标汇总及四卡峰值显存 | [training_summary.json](../output/600episodes_v3_research_report/training_summary.json) |
| 来源校验及发布状态 | [publication_status.json](../output/600episodes_v3_research_report/publication_status.json) |

最终适配器：`/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261123-600episodes-v3/v0-20261123-125959/checkpoint-351`。

本次核对：训练/验证文件与训练时保存的 SHA-256 全部一致；492/108 个 episode 与 v2 相同且无交集；351 个优化步日志完整、数值有限；四卡均正常记录 train_end。

2026-11-25 已清理被本报告取代的启动准备快照和飞书发布中间文件；正式配置、训练指标及发布凭据继续保留。预检结论见 [preflight.json](../output/v3_preflight/preflight.json)，19 步显存探测结论见 [memory_probe_summary.json](../output/ei-songlinze-qwen35-test-20261123-v3-memory/memory_probe_summary.json)。
