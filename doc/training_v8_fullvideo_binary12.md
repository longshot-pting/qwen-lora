# v8：全视频六项二分类与错误证据联合训练

创建日期：2026-12-11。代码、数据与 CPU 预检完成，尚未提交 GPU 显存探测或正式训练。

v8 使用最终人工阅片裁决后的数据，将 v7 的 23 维分类头改为 **12 维**。六个类别各自采用二分类 softmax，`0=pass、1=fail`；每类独立判定，可以同时有多项错误。视频输入、语言监督、计数复核和优化设置对齐 v7。

## 数据与分类合约

来源冻结为 `data/fine_label_v7_fullvideo_joint_20261210_user_review/`，v8 独立导出到 `data/fine_label_v8_fullvideo_binary_20261211/`。保留人工修订后的每个 0/1 标签和 expected/observed，不重新聚合原 L2，也不重新判标。

| 划分 | episode / 主阶段样本 | 独立计数样本 | 混合训练样本 |
|---|---:|---:|---:|
| 训练 | 2298 | 1726 | 4024 |
| 验证 | 256 | 224 | 480 |

`2321670/2324153` 已排除；六项训练/验证目标均无 unknown 或 not_applicable。episode 划分与最终阅片版相同，验证集也使用该轮修订后的标签。L2 细标签和旧版冻结数据保留。全局训练排除机制继续生效。

| 类别 | 含义 | logits 区间 | 训练 fail / 总数 | 验证 fail / 总数 |
|---|---|---|---:|---:|
| object_error | 物体错误 | `[0:2]` | 258 / 2298 | 33 / 256 |
| object_visible | 操作物体或相关部位不可见 | `[2:4]` | 197 / 2298 | 29 / 256 |
| wrong_order | 顺序错误 | `[4:6]` | 250 / 2298 | 32 / 256 |
| wrong_execution | 执行错误，含已经开始但未完成 | `[6:8]` | 250 / 2298 | 25 / 256 |
| extra_action | 额外动作 | `[8:10]` | 115 / 2298 | 22 / 256 |
| final_omission | 从未开始的必需操作遗漏 | `[10:12]` | 307 / 2298 | 32 / 256 |

各组索引 0/1 分别对应 pass/fail。`object_visible=1` 仍表示可见性不合格。`classification_labels` 保持六个整数，每组只允许 0/1；计数样本为六个 `-100`，不监督分类头。未知状态、局部 mask、布尔值和超出范围的分类标签会报错。

主阶段提示词仅修改协议名、二分类状态说明，并移除“遗漏不确定则输出 unknown”的旧指令。SOP、边界、物体和可见性规则、图像、语言答案与计数定位保留。计数 JSONL 字节不变；全部 4504 条样本重新使用实际 Swift 模板做 CPU token 编码。

## 输入、模型与损失

整段 episode 一次输入：2 FPS，三视角按上中下排列，每张拼图包含从左到右四个时刻，另保留首末帧。时间戳是相对 episode 开头的绝对秒数。提供 SOP 和 L2 时间边界，不提供动作标注或教师动作历史。每图最多 512 个视觉 tokens，序列上限 131072；视觉计算沿用 16384 patches 分块。

从固定本地 `Qwen3.5-4B` 基座独立训练，分类头重新初始化，不续接 v7 checkpoint。视觉编码器和 aligner 冻结，语言模型使用 LoRA rank 16 / alpha 64、all-linear；`quality_head` 为独立线性层，完整训练并随 LoRA 保存。

分类读取助手正文之前最后一个前缀 token 的最终隐藏状态，与 v7 相同，不能读取训练答案。每组 softmax 后取 argmax；类别间不做互斥，不额外设阈值或类别权重。

```text
L_cls = 六个二分类 cross-entropy 的均值
主阶段 L = 1.0 × L_cls + 0.2 × L_evidence_language
计数阶段 L = 1.0 × L_count_language
```

梯度累积的 CE 归一化、DDP 输出结构和 PEFT 保存逻辑沿用已修复的 v7 实现。语言头继续输出 `error_evidence`（判错项的 L2、expected、observed）与 `count_locations`；不生成 observed_actions 或数值分类标签。所有正类均有对应原因。独立计数复核沿用原提示词、帧、答案与损失，不将计数结论回填为主阶段真值。

## 优化与保存

| 参数 | v8 设置 |
|---|---|
| GPU / 精度 | 单机四卡 A800 80 GB / BF16 |
| 每卡 train / eval batch | 1 / 1 |
| 梯度累积 / 有效 batch | 4 / 16 |
| 学习率 / scheduler / warmup | 1e-4 / cosine / 0.05 |
| 轮数 | 3，预计每轮 252 个优化器更新，共 756 步 |
| optimizer / weight decay / max grad norm | adamw_torch / 0.1 / 1.0 |
| seed / data seed | 42 / 42 |
| checkpointing / packing / padding_free | true / false / false |
| 验证 | 每 100 步 |
| 保存 | 每轮结束保存，最多保留三个 checkpoint |

正式训练名：`ei-songlinze-qwen35-sft-20261211-v8-full2fps-binary12`。checkpoint 根目录沿用项目 `QWEN_CHECKPOINT_ROOT`，默认完整路径：

```text
/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261211-v8-full2fps-binary12/
```

保存原始标签、阅片裁决、分类合约、token 预算、输入文件与源码快照。每个 checkpoint 的 `joint_head_config.json` 记录 `[2,2,2,2,2,2]`、pass/fail、pooling 和损失权重。加载推理时先注册 `fullvideo_binary_plugin.py`，用 `fullvideo_binary_model.classify_prefix` 获取六项分类，再分别生成证据与计数定位。v7/v8 插件使用不同进程，旧的 23 维 head 不兼容 v8。

显存探测名：`ei-songlinze-qwen35-test-20261211-v8-full2fps-b12-memory`。仍使用最长训练 episode `2370918`，四卡共八份输入、每卡 batch 1、累积 1，执行两次优化器更新，不验证、不保存 checkpoint；产物写入仓库 `output/<探测任务名>/`。

## 入口与复现

配置：`scripts/v8_training_config.sh`；执行：`scripts/run_v8_experiment.sh`、`scripts/train_v8.sh`；百舸提交入口新增 `train-v8` / `probe-v8`，v7 默认值保持原样。

```bash
# 已导出的 v8 数据做合约检查与最长样本 CPU 集成预检
.venv/bin/python scripts/fullvideo_binary_dataset.py check
bash scripts/run_v8_experiment.sh preflight

# 仅预览，检查任务名、数据、GPU、保存位置和参数
DRY_RUN=1 bash scripts/run_v8_experiment.sh train
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v8
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v8

# 需要实际执行时，分别提交显存探测和正式训练
bash scripts/submit_baige_train.sh probe-v8
bash scripts/submit_baige_train.sh train-v8
```

重新转换时指定一个不存在的新目录，再完整 validate；不要覆盖冻结的 v8 导出。

```bash
.venv/bin/python scripts/fullvideo_binary_dataset.py migrate --dataset data/<新的版本目录>
.venv/bin/python scripts/fullvideo_binary_dataset.py validate --dataset data/<新的版本目录>
.venv/bin/python scripts/training_exclusions.py --build-index
.venv/bin/python scripts/fullvideo_binary_dataset.py check --dataset data/<新的版本目录>
```

本轮完成实现与预检；以上正式提交命令仅供后续执行。

## 检查记录

全量 4504 条样本重新编码通过，最大序列 **115993 tokens**，低于 131072。每条导出均与最终阅片版逐项比较：六项标签、语言答案、图像路径、计数、划分保持不变，只有主阶段二分类提示词按上述三处修改。图像内容校验沿用相同媒体计划及冻结父数据的内容校验结果，不重复解码或生成视频帧。

21 项主回归通过，其中独立子进程执行 6 项 v8 模型/Swift 检查：二分类 CE、mask 与状态范围、前缀无答案泄漏、DDP/BF16 输出、LoRA 和分类头梯度、PEFT 保存恢复、真实 Swift trainer 的主阶段/计数 loss，以及二分类 checkpoint 合约。历史 v7 模型、数据与全局排除测试也通过。

正式训练与显存探测各完成直接命令及百舸提交的 `DRY_RUN=1` 预览。实际命令核对了 12 维插件、rank16/alpha64、四卡、batch/累积、有效训练文件、验证策略与保存目录；过滤后训练文件仍为 4024 条，探测为 8 条。v7 提交预览仍为 23 维。数据和 17 个源码文件快照写入临时预检目录，未写正式 checkpoint。

最长样本 CPU 集成预检确认训练和推理的分类前缀相同，标签经过真实 Swift 数据预处理后仍保留。没有加载 4B 生产权重，没有使用 GPU；CPU 预检不能替代显存探测。

正式检查产物：`output/ei-songlinze-qwen35-test-20261211-v8-binary12-preflight/`，包含 `preflight.json`、全量编码报告、测试日志与提交预览。临时源码/数据快照和 CPU 集成记录位于同名 `tmp/` 目录。
