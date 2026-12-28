# 数采手套质检：Qwen3.5-4B + ms-swift LoRA

Agent 的任务命名、checkpoint 保存路径及产物清理约定见 [AGENTS.md](AGENTS.md)。

## v5-video 27B、512×448 输入

新增独立的“两卡分片、两组复制”FSDP2方案，保持四卡各自处理不同样本，有效batch16。入口为 `bash scripts/run_v5_video_27b_hsdp2.sh preflight`，提交预览为 `DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v5-video-27b-hsdp2` / `train-v5-video-27b-hsdp2`。保存分片训练状态及标准LoRA adapter；配置、分组、CPU验证和显存探测说明见 [HSDP训练方案](doc/training_v5_video_27b_hsdp2.md)。本轮先准备和预检，未提交GPU任务。

百舸正式提交入口已配置单机 **4×A800 80GB、512 GiB RAM、64核CPU、64 GiB共享内存**。提交前生成 `tmp/<任务名>/baige_job.json`，预览与正式提交使用相同资源配置；不自动提交显存探测。由用户执行以下第二条命令提交排队：

```bash
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-video-27b-hsdp2
bash scripts/submit_baige_train.sh train-v5-video-27b-hsdp2
```

Qwen3.8-27B 的独立 rank16/alpha64 LoRA 配置已接入，冻结 ViT 和 aligner，复用 v5-video 的采样和答案。新数据为 `data/v5_native_video_512x448_20261214/`：场景512×288、双腕各256×144，上下各留黑8像素，每时间组224个视觉tokens。历史512×512输入保留。原四卡DDP配置保留作独立对照，长序列有较高OOM风险，需GPU探测确认；未提交27B训练。数据、路径、保存策略与资源选择见 [27B训练说明](doc/training_v5_video_27b_448.md)。

```bash
bash scripts/run_v5_video_27b.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v5-video-27b
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-video-27b
```

## v5-video merger 全量微调

独立实验 `ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger` 已完成训练：LLM沿用v5-video的rank16/alpha64 LoRA和 `1e-4` 学习率，ViT冻结，merger全量训练、学习率 `1e-5`。沿用当前排除规则，训练7496行、验证888行；与历史基线存在两条排除样本及补齐记录的差异。设置与路径见 [训练说明](doc/training_v5_video_merger.md)，两套评测入口见 [评测说明](doc/evaluation_v5_video_merger_20261213.md)。

```bash
bash scripts/run_v5_video_merger.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v5-video-merger
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-video-merger
```

两套新评测均固定最终checkpoint-1407：原v5-video的256个验证episode/888条参考，以及用户指定目录对应的40条人工benchmark/95个窗口。CPU预检与提交预览已通过，尚未提交GPU评测。

```bash
bash scripts/run_v5_video_merger_evaluation.sh validation preflight
bash scripts/run_v5_video_merger_evaluation.sh benchmark preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5-video-merger
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-bench40-v5-video-merger
```

## 百舸 CLI

官方 `aihc` CLI 安装在共享 PFS 路径 `/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/bin/aihc`，可供多个仓库复用。本仓库提交脚本优先使用 `PATH` 中的 `aihc`，未找到时自动查找相邻的 `../bin/aihc`，最后尝试 `~/.local/bin/aihc`。

其他仓库可在 shell 中配置以下路径；新容器同样可以复用 PFS 上的二进制：

```bash
export PATH="/mnt/pfs/pfs-yc2F4O/modelTeam/code/panting/glove_data_check/bin:$PATH"
aihc -h
```

安装来源：[百度官方 AIHC CLI 安装文档](https://cloud.baidu.com/doc/AIHC/s/em7x6wb9v)，当前安装包为 v1.6.5 / linux-amd64。CLI 二进制不含凭据，本仓库提交时仍从 `BAIGE_CREDENTIALS_FILE`（默认 `../bin/Baidu-Access.json`）生成临时配置。

## 四版模型的人工 benchmark 数据

40 条人工复核 benchmark 的转换入口为 `scripts/prepare_benchmark40.py`，数据存放在 `data/benchmark_object_sop_visible_l2_40_20261209/`。专用评测入口使用单个四卡任务，每卡一个模型，分别运行 v5-rank16 最终步、v5-video 最终步、v5-full 第二轮及 v6 最终步。逐 L2／逐窗判断聚合成 episode 级物体、SOP、可见性错误，再与人工标签分别匹配；SOP 纳入计数、遗漏及未完成动作。不确定和失败样本保留在计分分母。

```bash
.venv/bin/python scripts/prepare_benchmark40.py check
bash scripts/run_benchmark40_evaluation.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-bench40
# 正式提交：
bash scripts/submit_baige_train.sh eval-bench40
```

计分定义、产物和续跑命令见 [benchmark 说明](doc/benchmark40_v5_v6.md)。结果包含逐 episode 原始调用、`comparison.csv`、`comparison.json` 和 `review.html`。代码接入与 CPU 预检不代表已提交 GPU 评测。

v7 人工 benchmark 复用相同 40 条视频和人工真值，使用最终 checkpoint-756，整段 2 FPS 四时刻拼图一次输入，每张最多 512 tokens，保留独立计数复核。入口为 `bash scripts/run_v7_benchmark40.sh preflight` 和 `bash scripts/submit_baige_train.sh eval-bench40-v7`；数据、评分和产物说明见 [v7 benchmark](doc/benchmark40_v7.md)。本轮只新增 v7 推理，已有四版结果只作比较。

v7 人工 benchmark 已完成 40/40 条。相对 v5-video，物体错误 F1 为 50.00% → 50.00%，SOP 为 62.50% → 52.94%，可见性为 75.86% → 50.00%；三项全对率为 35.00% → 27.50%。端到端 F1 为 80.77% → 83.64%，但 v7 有 7 条端到端真阳性未命中人工错误类别，仅在其他类别报错。逐项 P/R/F1、计数贡献和提交哈希复核见 [人工 benchmark 对照报告](output/v7_vs_v5_video_benchmark40_20261210/report.md)。

## v8 全视频六项二分类

v8 使用最终人工阅片版数据：训练 2298 条 episode、4024 条混合样本，验证 256 条 episode、480 条混合样本，六项均只有 `0=pass、1=fail`。分类头改为 `[2,2,2,2,2,2]`，共 12 维；其余对齐 v7：全视频 2 FPS 四时刻三视角拼图、rank16/alpha64、分类 CE + 0.2 倍错误证据语言损失、原独立计数复核。数据冻结在 `data/fine_label_v8_fullvideo_binary_20261211/`。独立入口和完整设置见 [v8 训练说明](doc/training_v8_fullvideo_binary12.md)。正式训练已完成。验证集与人工 benchmark 的评测入口分别为 `scripts/run_v8_episode_evaluation.sh` 和 `scripts/run_v8_benchmark40.sh`；主阶段使用 12 维分类头，计数沿用模型定位和独立密集复核。验证集同时按修订后二分类真值与历史教师真值计分，双方使用相同真值重算 v5-video 对照。

```bash
bash scripts/run_v8_experiment.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v8
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v8
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v8
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-bench40-v8
```

## v7 全视频分类与错误证据联合训练

当前默认为已清理旧标签输出措辞的 r2 提示词修订版。整段 episode 采用 2 FPS、四时刻三视角拼图，一次输入；新增 23 维分类头，按 `[4,4,4,4,4,3]` 判定原五项及漏步骤。原语言头输出判错项 `expected/observed`、来源 L2 和 `count_locations`，不监督 `observed_actions`。独立计数复核的图片、提示词、答案和语言损失保持原样。数据、模型接入、损失权重和保存策略见 [v7 实验说明](doc/training_v7_fullvideo_joint23.md)。首次 GPU 训练的 DDP 输出重组问题修复后，retry1 已完成 3 轮 / 756 步。每轮训练总 loss 为 0.9269 → 0.6356 → 0.4889；验证总 loss 在 step 500 最低 0.6528，最终 0.6821。第三轮分类 CE 有过拟合迹象，最终准确率大多接近多数类基线，异常检出能力需推理评测确认。

2026-12-10 新增 `data/fine_label_v7_fullvideo_joint_20261210_na0/`：仅将全视频聚合后的 `not_applicable` 映射为 `0`，保留 `unknown` 和来源 L2 细标签，同步更新全视频 Prompt。训练/验证分别修改 89/13 个标签；旧版数据、模型和评测口径保留，新修订尚未训练。生成、校验和后续独立使用方式见 [全视频标签修订](doc/training_v7_fullvideo_joint23.md#全视频-na0-标签修订2026-12-10)。

随后新增 `data/fine_label_v7_fullvideo_joint_20261210_na0_human/`，使用对应 episode 的人工三项质检标签覆盖 453 个可明确映射的 unknown，仅修改全视频分类目标；人工 SOP fail 缺少子类型的 289 个 unknown 保留待复核。L2、已知 0/1、计数及语言证据保留，尚未训练。覆盖规则、人工来源、未决清单和 5 个缺少局部证据的新正类见 [人工覆盖记录](doc/training_v7_fullvideo_joint23.md)。

随后数据修订为 `data/fine_label_v7_fullvideo_joint_20261210_human_relaxed/`：按用户宽松口径将 252 个细节/采样类 unknown 置 0，并将 4 个原本 unknown、可见性判错的物体项置 0。剩余 37 个 unknown（23 条训练视频），验证集无 unknown。L2 与原始理由保留；`2070627` 仍有人工作出物体判错但缺局部理由，已标记证据不完整。规则和审阅清单见 [宽松口径修订](doc/training_v7_fullvideo_joint23.md)。尚未训练，默认入口仍为历史 r2。

随后新增 `data/fine_label_v7_fullvideo_joint_20261210_video_review/`：三路 agent 对 24 条三视角原视频抽帧复核，37 个 unknown 中 20 项改通过、2 项确认错误并补齐 expected/observed，15 项仍不确定（10 条训练视频）。`2070627` 未见明确物体错误，改为通过，所有正类均有语言证据。阅片依据、关键帧、视频哈希和新增错误见 [原视频复核记录](doc/training_v7_fullvideo_joint23.md)。

当前最新数据为 `data/fine_label_v7_fullvideo_joint_20261210_user_review/`：用户阅片裁决将剩余 15 项中的 9 项改通过、4 项改错误，另排除 `2321670/2324153` 两条录像起始缺失的视频；训练为 2298 条 episode，六项 unknown 均清零。`2171465` 仅保留可见性错误，其余通过。错误标签同步更新原因，L2 来源、计数和验证文件保留；尚未训练。全版本训练排除名单为 `data/training_exclusions.json`，`train.sh` 和 `train_v7.sh` 统一使用过滤后的 `training_inputs/` 文件，包含拼图、原生视频、全视频分类及计数；历史冻结源文件和已完成实验保留。新数据及排除机制见 [用户阅片裁决记录](doc/training_v7_fullvideo_joint23.md#用户阅片裁决与全版本训练排除2026-12-10)。

```bash
bash scripts/run_v7_experiment.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v7
DRY_RUN=1 BAIGE_JOB_NAME=ei-songlinze-qwen35-sft-20261209-v7-full2fps-joint23-r2-retry1 bash scripts/submit_baige_train.sh train-v7
```

v7 验证集评测固定最终 checkpoint-756，复用 v6 的 256 个 episode 和 224 条计数参考，现已全部完成。全视频预测与窗口预测统一到 episode 口径比较；计数使用模型定位，缺少 observed_actions 支持的未定位动作记 uncertain。与 v5-video 比较，主阶段六项错误 micro-F1 为 43.28% → 25.20%，计数动作级错误 F1 为 42.59% → 35.20%。两阶段分开计分，主阶段不读取计数回填标签。逐项 P/R/F1、计数 episode 聚合及复现记录见 [v7 与 v5-video 对照](output/v7_vs_v5_video_20261210/report.md)，数据和执行协议见 [v7 评测说明](doc/evaluation_v7_fullvideo_joint23.md)。

```bash
bash scripts/run_v7_episode_evaluation.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v7
# 正式提交：
bash scripts/submit_baige_train.sh eval-v7
```

## v6 窗口级标签训练

最长训练 episode 的整段 2 FPS、四时刻三视角拼图显存探测见 [完整方案](doc/full_episode_2fps_memory_probe.md)。独立入口为 `DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v6-full2fps`；使用 LoRA rank16、四卡、131072 序列上限、两次优化器更新，不保存 checkpoint。输入准备和提交预览不代表 GPU 探测已执行。

v6 使用窗口级五项质检标签，逐条保留 Astra 原证据及对应 L2 索引；教师动作历史、计数、遗漏和视觉输入沿用 v5。数据为 `data/fine_label_v6_window_checks`，其余训练配置对齐 v5-rank16：四卡、rank 16 / alpha 64、有效 batch 16、学习率 1e-4、3 epochs，每 100 步验证，每轮保存并保留三个 checkpoint。

```bash
.venv/bin/python scripts/v6_dataset.py check
DRY_RUN=1 bash scripts/run_v6_experiment.sh train
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v6
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v6
```

训练目录为 `QWEN_CHECKPOINT_ROOT/ei-songlinze-qwen35-sft-20261208-v6-window-rank16/`。实际提交使用不带 `DRY_RUN=1` 的 `probe-v6` / `train-v6` 命令。配置、数据校验、保存策略和 Prompt 原文变化见 [v6 训练说明](doc/training_v6_window_rank16.md)。v6 已完成 3 轮 / 1407 步：每轮平均训练 loss 为 0.4797 → 0.3367 → 0.2544；验证 loss 在 step 900 最低为 0.3642，最终为 0.3730，第三轮有轻微过拟合迹象。完整曲线及指标见训练说明。

v6 最终 checkpoint-1407 的闭环评测已完成，256 个 episode 全部成功。与同集 v5-rank16 按统一窗口口径比较，五项异常 micro-F1 为 38.71% → 35.66%，检出率为 28.57% → 24.34%；误报减少但漏报增加，最终漏步骤 F1 为 60.00% → 65.63%。完整对照见 [v6 与 v5-rank16 评测报告](doc/evaluation_v6_vs_v5_rank16_20261209.md)，执行协议见 [评测说明](doc/evaluation_v6_window_rank16.md)。

```bash
bash scripts/run_v6_episode_evaluation.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v6
# 真正提交时执行：
bash scripts/submit_baige_train.sh eval-v6
```

## v5-rank16 教师历史固定输入评测

使用最终 `checkpoint-1407`，四卡并行处理训练时冻结的 256 个验证 episode、888 条输入，保留 Astra 教师历史及归档计数片段。

```bash
bash scripts/run_v5_teacher_evaluation.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5-rank16-teacher
bash scripts/submit_baige_train.sh eval-v5-rank16-teacher
```

评测定义、输出与续跑见 [教师历史评测说明](doc/evaluation_v5_rank16_teacher.md)。原生视频处理方法及其与当前拼图输入的区别见 [Qwen3.5 原生视频输入](doc/qwen35_native_video_input.md)；本轮评测继续使用训练时拼图。

## v5 训练与显存探测

已完成实验的训练记录与最终 checkpoint 统一归档到 `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora`。报告与评测直接引用归档目录。归档清理后，每个已有实验保留最终步，下文各实验的逐轮保存策略适用于新启动的训练。

训练使用 `data/fine_label_v5_20261202_count_fps421`。2300 个训练 episode 共 7493 条 SFT 样本，四卡清单为 7496 行。256 个验证 episode 共 888 条样本，包含由 `val_cross_version_episode_ids.json` 指定的 180 个跨版本对照 episode。

```bash
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5
bash scripts/submit_baige_train.sh probe-v5
bash scripts/submit_baige_train.sh train-v5
# 已有四卡环境时预览本地训练命令
DRY_RUN=1 bash scripts/run_v5_experiment.sh train
```

v5 首轮从 Qwen3.5-4B 基座新建 LoRA，沿用 v4 的 `1e-4` 学习率、cosine、5% warmup、rank 8 / alpha 32、有效 batch 16、3 epochs、BF16、冻结 ViT 和 aligner、每图 512 tokens 以及 65536 序列上限。约 469 步每轮，共 1407 步。验证改为每 100 步，保存并保留每轮的三个 checkpoint。训练日志默认写入 `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261203-2300episodes-v5/`。

计数复核按每个动作片段设定采样率上限。60 秒以内使用 4 FPS，超过 60 秒降到 2 FPS，超过 120 秒降到 1 FPS。v5 训练保留低帧率归档，从超出上限的归档拼图中选取时间点并重拼。原始数据位于 `data/fine_label_v5_20261202`。新数据中训练计数样本最多 61 张拼图，验证计数样本最多 68 张。

v5 基线和 rank16 都曾在多图样本的视觉编码阶段耗尽 A800 显存。两组训练及显存探测现在将冻结的 ViT 按完整图像分批运行，每批最多 16384 个合并前视觉 patch，再按原顺序拼接特征。每图使用 512 tokens 上限，语言序列上限为 65536。

`probe-v5` 使用数据中序列预算最高的 16 个样本检查四卡峰值显存。探测日志和每卡显存记录位于 `output/ei-songlinze-qwen35-test-20261203-2300episodes-v5-memory/`。

### v5 LoRA rank 16 消融

沿用 v5 基线的数据、基座、优化配置、随机种子和训练步数。LoRA rank / alpha 从 8 / 32 调整为 16 / 64，标准 LoRA 的缩放系数 `alpha / rank` 保持为 4。训练和探测使用带 `v5-rank16` 后缀的独立任务名及输出目录。

```bash
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-rank16
bash scripts/submit_baige_train.sh probe-v5-rank16
bash scripts/submit_baige_train.sh train-v5-rank16
DRY_RUN=1 bash scripts/run_v5_experiment.sh train rank16
```

### v5 冻结视觉侧的语言模型全参微调

`train-v5-full` 从与 v5 相同的 Qwen3.5-4B 基座起跑，冻结 ViT 和视觉语言投影层，更新语言模型全部参数。训练直接读取 v5 已校验的 `train_4gpu.jsonl` 和 `val.jsonl`。训练清单的 7496 行可被 8 整除，八卡共用同一份文件。主窗口沿用三视角拼图、2 FPS、最多 4 个核心子任务、含上下文严格小于 80 秒，计数复核沿用 4/2/1 FPS 的归档拼图。每张完整拼图最多 512 tokens，序列上限 65536，冻结 ViT 每批最多处理 16384 个合并前 patch。

单机 8×A800 80GB，BF16、DeepSpeed ZeRO-2、AdamW、梯度检查点。每卡 batch 1，梯度累积 2，有效 batch 16。首轮学习率 `1e-5`，5% warmup 和 cosine 衰减，训练 1 epoch，预计 469 次更新。每 100 步验证，轮末保存完整模型到独立的 `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261204-2300episodes-v5-full/`。

DeepSpeed 0.18.3 在 GPU 上导入时会调用 `nvcc -V`。当前共享盘已为 PyTorch cu118 配好 CUDA 11.8 编译器。迁移到新的共享目录时，可在有网络的开发机运行一次 `.venv/bin/python scripts/prepare_v5_full_cuda.py`。脚本校验 NVIDIA 发布的 SHA-256 并将编译器与运行时放入 `.cache/cuda-11.8`，训练和显存探测均可离线使用。[NVIDIA CUDA 11.8 组件清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_11.8.0.json)

```bash
# 预览训练参数和百舸资源
DRY_RUN=1 bash scripts/run_v5_experiment.sh train full
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-full

# 先提交显存探测
bash scripts/submit_baige_train.sh probe-v5-full

# 探测通过后，独立提交正式训练
bash scripts/submit_baige_train.sh train-v5-full
```

探测用相同的训练参数将 v5 的 16 条最长预算样本顺序跑两遍，每遍一次优化器更新。第二遍覆盖 AdamW 状态已分配时的前向和反向。探测关闭验证和保存，正式训练从原始基座开始。检查 `output/ei-songlinze-qwen35-test-20261204-2300episodes-v5-full-memory/gpu_memory.rank{0..7}.jsonl` 中第 2 步的 `peak_allocated_gib` 和 `peak_reserved_gib`。新建环境时可在已有 v5 环境中执行 `DS_BUILD_OPS=0 .venv/bin/python -m pip install -c .venv/torch-constraint.txt deepspeed==0.18.3`。

### v5 全参微调三轮对照

`train-v5-full-3ep` 从同一 Qwen3.5-4B 基座独立训练 3 个 epoch，复用 `train-v5-full` 的八卡全参配置、v5 拼图和数据。学习率峰值为 `1e-5`，5% warmup 和 cosine 衰减按三轮总步数计算。每 100 步验证，每轮末保存完整模型，默认保留 3 份。预计在 `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261207-v5-full-3ep/v*-*/` 下生成 `checkpoint-469`、`checkpoint-938`、`checkpoint-1407`。

```bash
# 本地预览训练参数和百舸任务配置
DRY_RUN=1 bash scripts/run_v5_experiment.sh train full-3ep
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-full-3ep
```

三轮训练在第 1407 步完成。全参闭环评测入口为 `eval-v5-full`，选用第二轮结束时保存的完整模型 `v0-20261207-144808/checkpoint-938`。最近一次验证在第 900 步，验证 loss 为 0.2808；第 938 步只保存权重。它与下方 v5 LoRA 评测共用验证快照、四卡分片、每张图 512 tokens 和计分代码，结果写入独立目录 `output/ei-songlinze-qwen35-test-20261208-v5-full-epoch2-closedloop/`。

```bash
# 本地核对权重、数据和提交参数
bash scripts/run_v5_episode_evaluation.sh preflight full
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5-full

# 正式提交
bash scripts/submit_baige_train.sh eval-v5-full
```

### v5 最终 checkpoint 闭环验证

两组共用 `data/fine_label_v5_eval_20261203` 的训练时验证快照。每组验证 256 个 episode、888 条评分参考，另汇总 180 个跨版本对照 episode。主窗口只接收本模型此前的动作历史。计数位置由模型给出或恢复，按 4/2/1 FPS 从原视频取帧。

```bash
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5-rank16

# 两组的 checkpoint-1407 完整保存后分别提交，每组使用四张卡。
bash scripts/submit_baige_train.sh eval-v5
bash scripts/submit_baige_train.sh eval-v5-rank16
```

提交入口校验对应的最终 checkpoint、训练快照和 LoRA 参数。结果包含 `metrics.json`、`semantic_review.html` 和逐 episode 的实际推理记录。中断后可设置 `BAIGE_EVAL_ACTION=resume` 与原 `BAIGE_EVAL_OUTPUT` 续跑。

## v4 最终 checkpoint 的验证集闭环评测

`bash scripts/submit_baige_train.sh eval-v4` 使用最终 `checkpoint-591`，四张卡并行处理原验证集 219 个完整 episode；episode 内串行，只传递模型自身生成的 `observed_actions`，计数使用模型定位与恢复。自动找回训练时哈希一致的数据与 Prompt 快照，输出逐次原始调用、结构化指标及 `semantic_review.html`。提交预览、百舸网页启动命令、结果查看和续跑方式见 [v4 闭环评测说明](doc/evaluation_1000episodes_v4.md)。

## v4 计数训练（2026-12-02）

默认数据位于 `data/fine_label_train1000_v4_count_observations`，版本为 `count_observation_v1`。1000 个训练 episode 包含 2424 个主窗口和 652 条计数样本，共 3076 行。219 个验证 episode 包含 571 个主窗口和 263 条计数样本，共 834 行。

- SOP 次数提取、分数圈校验和计数候选筛选与 Astra 一致。定位补查只使用首轮有同一 SOP 动作线索的候选子任务，复用主窗口三视角图片。
- 计数复核只发送被遮去次数的 SOP 片段、动作单位和三视角帧。模型输出 `action_id`、`observed_count` 和画面 `evidence`。程序用内部目标值计算 `pass/fail/uncertain`。
- 训练样本复用原始帧和已归档的观察值。计数候选筛选排除了 126 条旧计数样本，核对归档后恢复 10 条计数样本，其中 9 条涉及分数圈。主窗口五项标签、动作、遗漏、严格切窗与 episode 划分沿用 v4-en。
- Qwen 计数仍逐动作调用，沿用现有时长降帧规则。计数迁移记录、排除理由、Prompt 契约和 CPU 校验结果位于新数据目录。原 v4-en 数据仍位于同级目录 `fine_label_train1000_20261127`。

默认从 Qwen3.5-4B 基座重新做 LoRA，沿用四卡训练及每图 512 token 设置。预计每轮 193 步，共 579 步。

```bash
# 预览云任务，不提交
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v4
# 正式提交 v4
bash scripts/submit_baige_train.sh train-v4
# 可先单独提交长样本显存测试
# bash scripts/submit_baige_train.sh probe-v4

# 已有四卡环境：预览本地训练命令
DRY_RUN=1 bash scripts/run_v4_experiment.sh train
# CPU 数据校验
.venv/bin/python scripts/validate_completed_qwen_batch.py --reuse-image-integrity
```

训练前会检查严格切窗、校验报告、图片 token 上限和 Prompt 契约。默认任务名为 `ei-songlinze-qwen35-sft-20261202-1000episodes-v4-count-observations`。完整配置见数据目录的 `training_v4_config.json`。

## v3 验证集闭环评测（2026-11-24）

`checkpoint-351` 的评测入口为 `scripts/run_v3_episode_evaluation.sh`，
四张卡均评测v3，按完整episode分片；每条episode内串行调用，只回填Qwen自身的observed_actions，
计数定位和恢复也来自模型。默认是与以前评测相同的108条验证episode。
新窗口有403条参考请求；另按同一760个原始L2、108个遗漏判断、132个计数动作提供历史对齐指标。
原始失败回复保留，失败及未执行项进入分母，不用教师历史补救。

```bash
DRY_RUN=1 bash scripts/run_v3_episode_evaluation.sh
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v3
# 以下命令会提交四卡评测任务，本轮未执行：
bash scripts/submit_baige_train.sh eval-v3
```

默认输出 `output/ei-songlinze-qwen35-test-20261124-600episodes-v3-closedloop/`；
完整说明见 `doc/evaluation_v3_closedloop.txt`。目前只准备代码和计划，未运行真实模型评测。


## 历史 Qwen v3：独立 prompt 与 600 条训练结果（2026-11-24）

Qwen 的训练、验证和推理使用本仓库的
`scripts/prompts/qwen_subtask_checks_v2.md`、`scripts/qwen_prompt_builders.py`、
`scripts/qwen_protocol.py` 和 `scripts/qwen_fine_schema.py`。
主窗口、计数复核和恢复定位 prompt、输出校验及版本哈希均由 Qwen 独立维护。
Astra 继续在同级仓库维护自己的标注 prompt；其后续修改不会改变 Qwen 的输入或阻止 Qwen 训练。
视频读取和拼图仍复用教师仓库的工具，不读取其 prompt 文本。

该历史批次的数据目录为 `data/subtask_checks_v2_80s_core4_600episodes_per_action`。
已将全部 2,271 条样本用本地 Qwen 构造器重建并逐条比对，输入、答案及图片引用完全一致。
本轮只更换版本检查的归属，没有重新标注或改写原有 Qwen 数据；审计见数据目录的
`independent_prompt_audit.json`。每个数据导出和训练输出均保存 Qwen 本地源码快照。
训练前只检查 Qwen 文件及数据文件哈希，模型推理也只检查 Qwen 的 checkpoint 合约。

v3 已完成四卡训练，每卡 batch=1、梯度累积=4、有效 batch=16；3 epochs，共 351 步。
最终 checkpoint-351 的验证 loss 为 0.3813，teacher-forced token accuracy 为 89.23%；尚未纳入生成评测。
主窗口含上下文严格小于 80 秒、最多 4 个核心 subtask，三视角 2 fps，前后各 4 秒上下文。
视觉 token 上限为每张完整拼图 512。第一阶段五项检查、简洁 expected/observed 证据，
无 last_action 和 observed_actions.time_s；计数复核每次一个动作。
基础模型、LoRA rank=8/alpha=32、学习率 1e-4、视觉编码器和 aligner 冻结等设置沿用 v2。

```bash
# 本地检查数据、模型文件、序列长度预算及显存探测子集；不启动 GPU 或云任务。
.venv/bin/python scripts/preflight_v3.py --refresh-probe
DRY_RUN=1 bash scripts/run_v3_experiment.sh train
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v3
# 以下命令才会提交四卡百舸任务：先显存探测，再正式训练。
bash scripts/submit_baige_train.sh probe-v3
bash scripts/submit_baige_train.sh train-v3
```

预检结论保留于 `output/v3_preflight/preflight.json`；提交预览和预算明细可由上述预检命令重新生成。
实际配置、训练指标及 v2/v3 prompt 差异见 [v3 训练报告](doc/training_600episodes_v3.md)。
正式训练及验证共耗时 2 小时 39 分 17 秒，四卡峰值 reserved 为 71.89/72.03/71.75/71.66 GiB；四卡均完成 351 步。
已有四卡 GPU 环境可直接运行 `scripts/run_v3_experiment.sh memory-probe` 或 `train`。
旧的 `train-observed-only/probe-observed-only` 云入口仍是这两个 v3 命令的别名。
旧 `subtask_checks_v1` 数据及 Astra 实验结果保留，下面是此前版本记录。

本仓库将 600 条 Astra v3 打标结果转成多模态监督微调数据。主窗口包含最多
8 个核心 L2、前后各 4 秒上下文、头部和双腕三视角 2 fps 拼图，并沿用教师的
v3 提示词和动作交接格式。训练、验证集评测和逐 episode 推理都沿 L2 边界重切
达到 120 秒的主窗口。计数复核按动作区间分别调用，使用 Astra 的 `motion_proxy_v1` 提示词。
训练与验证标签来自教师打标。

本地实验归档见 [训练记录索引](doc/训练记录.md)；当前已整理
[600episodes-v2 的数据、训练配置、训练指标及教师历史版本评测](doc/training_600episodes_v2.md)。

飞书文档维护使用 `scripts/lark_cli_repo.sh`，例如
`bash scripts/lark_cli_repo.sh docs +fetch --as user --doc <文档URL>`。
封装优先使用 PATH 中的 `lark-cli`，其次使用 `../bin/lark-cli`，也可通过
`LARK_CLI_BIN` 指定可执行文件。认证、令牌及日志仅存于已忽略的 `.lark-cli-local/`；
首次使用需迁入已有私有配置或通过该封装完成飞书认证。

## 2026-11-23 v3 数据：core4 / strict80s / observed_actions

23 个超长 L2 已拆成 47 个分片，并由 Codex 对照 SOP、原教师答案和原视频三视角抽帧
完成复核。共检查 406 个时间点、1,218 张 HEAD/左腕/右腕原视频帧；标注记录位于
`output/reannotation_v3_80s_20261123/reviews.jsonl`，逐片对照表为同目录的
`review_report.csv`，每条记录附原教师响应、时间范围、抽帧清单和可查看的 `overview.jpg`。
这些是本次 Codex 复核结果，未重新调用 Astra，原教师文件保持只读。

当前数据目录为 `data/v3_80s_core4_observed_only_600episodes_per_action`，协议为
`observed_only_v2`。600 条 episode 仍按原 492/108 划分；训练 1,868 条（1,266 个主窗口、
602 条计数复核），验证 403 条（271 个主窗口、132 条计数复核）。全部主窗口含上下文
严格小于 80 秒，无单 L2 超时例外，每窗最多 4 个输入 L2。四卡无需补样本，
有效 batch 16 时预计每轮 117 步，3 轮共 351 步。每张完整拼图的视觉 token 上限仍为 512。
全量输入校验的最长主窗口为 79.9667 秒，最大总 token 预算约 30,059；
未发现预计超长或缺图样本，`audit.json` 保存校验结果。该长度预算不代表已通过 GPU 显存实测。

错误操作跨切点时两片均标错，并分别提供本片内的事件和原因。例如 2356279、2356286、
2356313 的错误容器操作跨两片；2356279/2356286 的钢碗内部不可见仅在前片，
2356291 的钢碗不可见仅在后片。2235762 的提前折衣跨两片；2384560 的提前伞布操作
也跨两片，后片使用其实际整理伞布的局部证据。原本无法确定的 wrong_execution 仍保留 unknown。

每片 observed_actions 仅总结本片已看到的动作及片尾进度；2235748 的三片依次为
in_progress、in_progress、completed。累计历史已在所有后续窗口中重建。输入和输出均无
last_action，第一阶段无 wrong_count 标签及 reason。734 条第二阶段计数样本的提示词、
图片和答案完全保留；跨片计数动作合并定位后仍只复核一次。

为避免原 L2 分片后编号重复，输入使用连续的整数 L2 ID，`manifest.jsonl` 的
`core_l2_mapping` 和 `l2_mapping.jsonl` 保留原 episode/L2、分片号和时间边界。
使用 `predict_episode.py --protocol observed_only_v2` 会复现同一窗口计划，并在结果的
`original_l2_labels` 中提供合并回原 L2 的标签。历史 legacy v3 和 observed_only_v1 均保持可用。

```bash
# 新目录导出；已有目录会被拒绝，避免覆盖
.venv/bin/python scripts/prepare_strict_observed_only.py --output-dir data/v3_80s_new
.venv/bin/python scripts/audit_observed_only.py --dataset-dir data/v3_80s_new
DRY_RUN=1 bash scripts/run_observed_only_experiment.sh train
DRY_RUN=1 bash scripts/run_observed_only_experiment.sh memory-probe
```

新入口默认使用上述 80 秒数据。训练及显存试跑尚未提交，启动命令仍分别为
`bash scripts/submit_baige_train.sh train-observed-only` 和
`bash scripts/submit_baige_train.sh probe-observed-only`，任务默认名日期已更新为 20261123。
旧方案产物的清理范围见 [2026-11-23 清理记录](doc/artifact_cleanup_20261123.json)。

## 历史产物清理（2026-11-23）

已弃用的 60 秒导出及 strict60s 预检、未使用的四卡 smoke 数据、旧训练数据缓存、
临时源码打包与探测输入已清理。strict80s 的实际分片计划和全部抽帧复核证据继续保留；
过时的 proposed 标注策略已由实际复核结果取代。

`data/v3_120s_motion_proxy` 和 `data/v3_120s_motion_proxy_600episodes` 只保留历史摘要、
示例和仍被引用的图片，重复的 train/val/manifest 清单已清理。上一轮实际使用的
`data/v3_120s_motion_proxy_600episodes_per_action` 完整保留，也是 80 秒数据的校验与重建来源。
当前 subtask 数据、其 80 秒源数据、734 条计数监督、历史评测结果和训练分析均保留。
`data/smoke` 仍由 smoke 启动入口使用，保留这组单卡短样本。

历史 `observed_only_v1` 导出脚本仍可向新目录重建 60 秒数据；分片规划脚本如需重跑，
应通过 `--dataset-dir` 指向重新生成的 60 秒目录。当前训练无需重建这些旧中间产物。
详细删除清单、文件哈希及保留数据的校验结果见
[清理记录](doc/artifact_cleanup_20261123.json)。未提交训练或显存试跑。

## Astra v3 教师 pipeline

两批标注由同级仓库 `../glove_sop_nonsense_quality_check` 的
[批处理入口](../glove_sop_nonsense_quality_check/scripts/run_fine_label_500_v3.py)生成，
默认模型为 `gpt-6-astra`。从本仓库根目录运行以下命令可查看选样和批次计划。

```bash
cd ../glove_sop_nonsense_quality_check
.venv/bin/python scripts/run_fine_label_500_v3.py plan --start 0 --count 500
```

| 文件 | 用途 |
| --- | --- |
| [bench/object_sop_visible_l2_fine_benchmark.py](../glove_sop_nonsense_quality_check/bench/object_sop_visible_l2_fine_benchmark.py) | 三项质检主流程、窗口间动作交接、计数动作定位和密集复核 |
| [bench/object_sop_visible_l2_fine_prompt.md](../glove_sop_nonsense_quality_check/bench/object_sop_visible_l2_fine_prompt.md) | 主窗口的 v3 提示词模板 |
| [bench/l2_windows.py](../glove_sop_nonsense_quality_check/bench/l2_windows.py) | 生成 L2 窗口、采样和拼图，并填入 SOP、边界及时间戳 |
| [bench/object_sop_visible_fine_schema.py](../glove_sop_nonsense_quality_check/bench/object_sop_visible_fine_schema.py) | 校验逐 L2 六个细标签及末窗口的 `final_omission` |
| [bench/sop_correctness_benchmark.py](../glove_sop_nonsense_quality_check/bench/sop_correctness_benchmark.py) | 组装三视角图文请求和 `motion_proxy_v1` 密集计数提示词 |
| [scripts/refresh_fine_label_500_counts.py](../glove_sop_nonsense_quality_check/scripts/refresh_fine_label_500_counts.py) | 复用已保存的计数帧，重新评估不确定计数并合并结果 |

实际发送给 Astra 的主窗口请求保存在 `batch_000_012` 和 `batch_012_500` 各批次的
`run/episodes/<episode_raw_id>/windows/<窗口编号>/inference_request.json`，原始计数请求
位于同一 episode 的 `count_review/request.json`。
[原始运行目录](../fine_label_500_20261021/fine_label_500_v3_runs)

计数复核后合并的 500 条结果保存在 `count_motion_proxy_refresh/results.jsonl`。
[第一批教师结果](../fine_label_500_20261021/fine_label_500_v3_runs/count_motion_proxy_refresh/results.jsonl)。
第二批已合入前 100 条成功标注，计数请求使用 `motion_proxy_v1`。
[第二批教师结果](../fine_label_500_20261021_batch2/fine_label_500_v3_runs/batch_000_100/run/results.jsonl)

## 实施计划

1. 读取 v3 的已完成结果与请求，按原顺序引用每张 JPEG，并校验请求中的图像字节。
2. 以 episode 为单位做确定性的训练/验证划分，导出 ms-swift JSONL。
3. 在 GPU 环境安装依赖，启动 Qwen3.5-4B LoRA，保留验证集。
4. 用结构化标签指标检查验证集，并用模型自身的窗口交接推理完整 episode。

当前 600 条 episode 的导出数量见 `data/v3_120s_motion_proxy_600episodes_per_action/summary.json`。
训练和验证划分由 episode ID 和三个人工标签的组合哈希确定。合并保留第一批的划分，
并检查两批 episode 的 ID 是否重复。

## 目录

- `scripts/build_dataset.py`：只读教师运行目录；导出 `train.jsonl`、`val.jsonl`、`manifest.jsonl` 和摘要。
- `scripts/reexport_short_windows.py`：基于 v3 导出重切超时主窗口，复用教师标签和计数复核样本。
- `scripts/align_count_reviews.py`：复用已重切的 v3 主窗口，将计数输入和教师结果对齐到当前 Astra v3。
- `scripts/merge_datasets.py`：合并已重切的两批样本，导出四卡采样所需的训练清单。
- `scripts/split_count_reviews.py`：按动作拆分计数复核样本，复用教师标签和图像。
- `scripts/setup_env.sh`：在 GPU 主机创建 `.venv`，安装 PyTorch 和训练依赖。
- `scripts/ensure_torchvision.sh`：检查 torchvision 原生算子并修复与 torch 的构建版本冲突。
- `scripts/download_qwen35_4b.py`：下载并检查 Qwen3.5-4B 权重。
- `scripts/train.sh`：启动 ms-swift LoRA；所有主要训练参数可由环境变量覆盖。
- `scripts/evaluate.py`：在验证样本上比较 JSON 细标签、原因是否存在和计数结论。
- `scripts/predict_episode.py`：读取已准备的窗口，按顺序用模型自己的输出填入后续窗口提示。

## 下载模型权重

在能访问模型仓库、且对目标目录有写权限的环境中运行（下载不需要 GPU）：

```bash
.venv/bin/python scripts/download_qwen35_4b.py
.venv/bin/python scripts/download_qwen35_4b.py --check-only
```

默认将完整 `Qwen/Qwen3.5-4B` 快照保存到
`/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B`。
中断后重复运行会继续下载。默认来源是 Hugging Face；可加 `--hub modelscope`
改用 ModelScope。需要代理时加 `--proxy http://HOST:PORT`，或用 `--endpoint`
指定镜像。先用 `--dry-run` 查看路径。
训练时指定本地权重：

```bash
MODEL_ID=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B \
  CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh
```

## GPU 环境和训练

在能运行 `nvidia-smi` 的 GPU 容器中执行。安装脚本优先复用容器已有的、可用的
CUDA PyTorch；此时虚拟环境共享底层环境的 PyTorch。若没有，则从普通 pip
包源安装 PyTorch，**不访问 PyTorch 专用 wheel 镜像**。当前宿主机 535 驱动
可能无法运行普通 PyPI 所提供的 CUDA 构建；脚本会做 CUDA 实测并在失败时停止。
可通过 `TORCH_VERSION` 覆盖待安装版本。脚本不会修改系统 Python。

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
python scripts/build_dataset.py --verify-images
DRY_RUN=1 bash scripts/train.sh
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh
```

`setup_env.sh` 也支持 `DRY_RUN=1` 预览安装命令。运行前会检查 GPU 设备是否可用；
安装完成后会运行 `pip check`，并在 CUDA 上分配张量做实际验证。可通过 `ENV_DIR`
改虚拟环境位置。多卡训练可设置
`NPROC_PER_NODE` 和 `CUDA_VISIBLE_DEVICES`，但建议先用少量样本试跑。
脚本还会验证 `torchvision` 导入及 `nms` 原生算子。`torch 2.7.0+cu118`
需要兼容的 `torchvision 0.22.0`；仅约束公开版本号不能保证 CUDA 构建匹配。
为避免从 PyTorch 专用 wheel 镜像下载，缺失或损坏时脚本会用已有的 torch
从 torchvision 对应版本的 GitHub 源码构建 CPU 图像与算子扩展，需容器提供
`c++` 编译器。CUDA 训练仍由原有 torch 执行。

若已安装环境在导入时出现 `operator torchvision::nms does not exist`，
无需重装 torch，直接运行：

```bash
bash scripts/ensure_torchvision.sh
.venv/bin/python -c "import torch, torchvision, qwen_vl_utils; print(torch.__version__, torchvision.__version__)"
```

如果 GitHub 不通，可先下载相同版本的源码包，再以
`TORCHVISION_SOURCE=/path/to/v0.22.0.tar.gz bash scripts/ensure_torchvision.sh`
使用本地文件。若已有与 torch CUDA 构建匹配的 wheel，可用
`TORCHVISION_WHEEL=/path/to/torchvision-0.22.0+cu118-*.whl bash scripts/ensure_torchvision.sh`。
`TORCHVISION_WHEEL` 也接受 wheel 的完整 HTTPS 地址；这一路径只安装指定的
torchvision wheel，不会重新下载 torch，也无需 C++ 编译器。普通 PyPI 镜像中的
`torchvision==0.22.0` 不保证含有与 `torch==2.7.0+cu118` 配套的 CUDA 构建。

如果默认包源下载较慢，可以临时启用阿里云 PyPI 镜像；包括需要新装的 PyTorch
在内，所有依赖均从这个普通包源解析：

```bash
USE_CN_MIRRORS=1 bash scripts/setup_env.sh
```

已有的 `PIP_INDEX_URL` 会优先于上述默认镜像。脚本遵循当前
shell 的 `HTTPS_PROXY`、`HTTP_PROXY` 和 `ALL_PROXY`；若代理地址在 GPU 容器中
不可用，可以在启动前取消这些变量。

若要让 pip 和安装子进程使用本地 HTTP 代理，可显式指定：

```bash
PROXY_URL=http://127.0.0.1:18771 USE_CN_MIRRORS=1 bash scripts/setup_env.sh
```

这里的 `127.0.0.1` 指运行脚本的 **GPU 容器本身**。先在该容器中执行
`curl -I --proxy http://127.0.0.1:18771 https://pypi.org/simple/` 检查代理；
若代理实际运行在笔记本或宿主机，需要先把端口转发到容器。

训练默认使用 `Qwen/Qwen3.5-4B`、BF16、LoRA rank 8、3 epoch、batch 1、
梯度累积 8、`max_length=65536`。原 JPEG 及其顺序全部保留；
`IMAGE_MAX_TOKEN_NUM=256` 只限制 Qwen 视觉编码器的每图 token 数，可能影响
细小动作识别。显存充足时可同步提高 `IMAGE_MAX_TOKEN_NUM` 和 `MAX_LENGTH`：

```bash
IMAGE_MAX_TOKEN_NUM=512 MAX_LENGTH=131072 CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh
```

可覆盖 `MODEL_ID`、`EPOCHS`、`LEARNING_RATE`、`LORA_RANK`、`LORA_ALPHA`、
`TRAIN_BATCH_SIZE`、`EVAL_BATCH_SIZE`、`GRAD_ACCUM`、`MAX_STEPS`、`SAVE_STRATEGY`、`SAVE_STEPS`、
`EVAL_STEPS`、`DATASET_DIR`、`TRAIN_DATASET`、`OUTPUT_DIR`。长上下文和最多 99 张图的样本需要较大显存。
若有样本被 `max_length` 删除，应检查 ms-swift
日志并提高上限或调整视觉 token 限额，不能把丢失样本当作已训练。

## 验证与推理

当前正式重评测使用完整 episode 的模型自回填历史。提交四卡 A800 任务：

```bash
bash scripts/submit_baige_train.sh eval-episode
```

完整 episode 推理会重新抽取拆分窗口的边界帧和计数复核帧，需要 `ffmpeg` 和
`ffprobe`。开发机 `/root` 下的安装不随 PFS 挂载进入任务容器。先在已有工具的开发机
打包一次可重定位的运行时（包含动态库，默认写入共享的 `.cache/ffmpeg-runtime/`）：

```bash
python3 scripts/prepare_ffmpeg_runtime.py --source-prefix /root/miniforge/envs/glove-ffmpeg-tools
```

`run_episode_comparison.sh` 自动将这个目录的 `bin/` 加入 `PATH`，并在加载模型前
执行两个程序的 `-version`，缺失或动态库加载失败时立即停止。动态库通过程序自身的
相对路径加载，不修改 PyTorch 的 `LD_LIBRARY_PATH`。也可用 `FFMPEG_BIN_DIR`
指定已有工具目录；没有共享运行时时检查容器 `PATH` 中的工具。打包运行时依赖任务
镜像提供兼容的 glibc；当前使用与开发机相同的 Ubuntu 24.04 镜像。

重跑失败任务时使用新任务名，保留原始日志，例如：

```bash
BAIGE_JOB_NAME=ei-songlinze-qwen35-test-20261120-600episodes-closedloop-r2 \
  bash scripts/submit_baige_train.sh eval-episode
```

任务默认名为 `ei-songlinze-qwen35-test-20261120-600episodes-closedloop`，
结果写入 `output/<任务名>/`。GPU 0/1 跑 baseline，GPU 2/3 跑 `checkpoint-258`，
每个 worker 负责 54 个完整 episode。每个模型覆盖同一批 108 个验证 episode。
同一 episode 内逐窗口串行，下一窗口输入累计的本模型 `observed_actions` 和上一窗口的
`last_action`，不使用教师历史。计数动作采用本模型的 `count_locations`，未定位时调用
本模型做视觉定位补查，再从原三视角视频生成计数拼图。完整流程复用 `predict_episode.py`。
每图 256 个视觉 token、temperature 0、关闭 thinking、输出上限 8192，与上轮保持一致。
新入口不复用教师历史评测的任何旧生成，也不覆盖旧输出。

`episode_plan.json` 记录协议、来源和分片；`*.worker*.log` 输出每个 episode、窗口、
计数/补查请求的进度及 30 秒心跳。`*.worker*.calls.jsonl` 保存实际输入历史、图片路径、
原始生成和耗时。每个 episode 的完整结果位于
`<baseline|checkpoint-258>/episodes/<id>/result.json`，重生成的计数图片留在同目录 `inputs/`。

模型输出不能通过生产脚本的 JSON/动作交接校验时，保留已验证前缀和原始失败回答，
该 episode 后续依赖请求明确标为未运行并计错，然后继续下一个 episode；不以教师记录兜底。
运行时/CUDA/源文件等基础设施错误则使 worker 失败，避免把执行故障混作模型效果。
`baseline.jsonl` / `checkpoint-258.jsonl` 按原 291 个验证请求行号汇总结果，
`comparison.*` 包含所有原始教师决策，失效及依赖失败仍在分母中。
`completed_requests` 不含因依赖失败未运行的请求，`pipeline_count_results` 单列无需模型
生成的流水线计数结论。实际模型调用数见 worker summary，可能因补查而超过参考请求数。
`semantic_review.jsonl` 中 `baseline_input` / `checkpoint_input` 是各模型实际输入，
顶层 `prompt` / `images` 仅用于追溯教师参考。`episode_metrics.json` 和
`episode_comparison.csv` 对照最终 episode 三项质检及总体结论，教师参考由导出标签、
漏做和计数结果按同一规则重聚合，缺少教师计数答案的动作保留 uncertain。

已有四卡环境可直接运行 `bash scripts/run_episode_comparison.sh`，
通过 `EVAL_OUTPUT` 指定新目录。可覆盖 `IMAGE_MAX_TOKEN_NUM` 和 `EVAL_MAX_NEW_TOKENS`；
模型比较时保持两组相同。仅检查划分和源文件、无需 GPU 的计划命令为：

```bash
.venv/bin/python scripts/evaluate_episode_comparison.py \
  --model /mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B \
  --adapter /mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261119-600episodes-v2/v1-20261119-131722/checkpoint-258 \
  --dataset data/v3_120s_motion_proxy_600episodes_per_action/val.jsonl \
  --output-dir /tmp/glove-episode-plan --plan-only
```

计划检查也会写目录，正式运行应使用另一个新目录。CPU 回填与故障隔离检查：
`.venv/bin/python -m unittest discover -s tests -v`。

以下旧 `eval` 入口保留为**教师历史条件下的固定窗口对照**，不代表完整 episode 连续使用能力：

```bash
bash scripts/submit_baige_train.sh eval
```

任务默认名为 `ei-songlinze-qwen35-test-20261120-600episodes-4gpu`。
GPU 0/1 各加载一份 baseline，GPU 2/3 各加载一份最终 checkpoint，按样本分片并行生成。
每个模型覆盖同一验证集全部 291 个请求，复用导出教师答案，无需重新调用 Astra。
自动复用旧目录 `output/ei-songlinze-qwen35-eval-20261120-600episodes/baseline.jsonl` 中
已完成且输入指纹匹配的回答，包括格式无效回答；不修改旧文件。最后不完整的一行不复用。
可通过 `EVAL_REUSE_BASELINE` / `EVAL_REUSE_CHECKPOINT` 在直接运行时指定其他旧预测文件。
每个 worker 的 `*.rows.json` 保留全局样本行号，`*.worker0.log` / `*.worker1.log` 输出进度和心跳，
`parallel_plan.json` 记录 GPU、样本数和配置。合并时检查重复、缺失及输入指纹，生成完整的
`baseline.jsonl` 和 `checkpoint-258.jsonl` 后再做定量统计。
两个模型均使用每图 256 tokens、temperature 0、关闭 thinking、输出上限 8192 tokens。
结果写入 `output/<任务名>/`：`comparison.csv` 和 `comparison.json` 报告六类 L2 标签、
末窗漏步骤、计数 verdict 与次数的一致率、macro-F1、错误检出 precision/recall 和混淆矩阵。
无效或缺失的生成计入分母；多数类一致率作为对照。正例为错误值 `1`，计数正例为 `fail`。
`semantic_review.jsonl` 保留所有窗口的三方答案、prompt 和图像索引，供检查原因是否符合视频、
动作及时间证据；不自动评价解释文本的语义等价性。原 `*.summary.json` 的旧指标只统计可评分请求，
正式对照以 `comparison.*` 为准。任务日志在 `eval.log`，也可用已有的 `status` / `logs` 命令查看。

已有 GPU 环境中可直接运行 `bash scripts/run_quality_comparison.sh`。
用 `EVAL_OUTPUT` 指定新目录可重跑；脚本会拒绝复用已有 `parallel_plan.json` 的运行目录。
这一步衡量教师交接条件下的窗口能力，完整 episode 自回馈交接仍需单独评测。

停止旧单卡任务时，先查询精确任务 ID，然后停止该 ID；已有 PFS 输出会保留：

```bash
bash scripts/submit_baige_train.sh list ei-songlinze-qwen35-eval-20261120-600episodes
bash scripts/submit_baige_train.sh stop <旧任务ID>
bash scripts/submit_baige_train.sh status <旧任务ID>
```

也可在百舸分布式训练页面找到旧任务并点击「停止」。确认停止后再提交四卡任务。

在训练前，省略 `--adapter` 即可用 Qwen3.5-4B 基础权重跑三项质检。先用单个短窗口
试跑，再用正式训练对应的验证集计算基线。`--limit N` 可以只跑前 N 条。

```bash
MODEL=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate.py \
  --model "$MODEL" \
  --dataset data/smoke/val.jsonl \
  --output output/qwen3_5_4b_base_smoke.jsonl

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate.py \
  --model "$MODEL" \
  --dataset data/v3_120s_motion_proxy_600episodes_per_action/val.jsonl \
  --output output/qwen3_5_4b_base_v3_120s_motion_proxy_600episodes_per_action.jsonl
```

逐条原始输出保存在 JSONL，同名 `.summary.json` 汇总 JSON 可解析率、可评分率、
物体正确性、可见性和 SOP 各细标签的一致率，以及已有计数复核样本的结论和次数一致率。
细标签同时报告值为 `1` 的样本数，并在分母存在时报告精确率和召回率。细标签的
一致率以可评分的 L2 为分母。默认验证集覆盖 108 个 episode，
含 159 个主窗口和 132 个单动作计数复核请求。训练后用同一数据和推理参数并加上
`--adapter`，将结果写入另一个文件即可比较。

```bash
python scripts/evaluate.py \
  --model "$MODEL" \
  --dataset data/v3_120s_motion_proxy_600episodes_per_action/val.jsonl \
  --adapter /mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261119-600episodes-v2/v1-20261119-131722/checkpoint-258 \
  --output output/validation_predictions.jsonl
```

这项验证使用导出时教师给出的前序窗口动作交接，指标衡量窗口预测和教师标签的
一致性。端到端质检效果需要在独立 episode 上对照人工标签评测。验证集按 episode
与训练集隔离，来自同一采集批次的场景可能相近。

对新的 episode，先用 Astra v3 批处理或 benchmark 入口的 `prepare` 命令处理视频。
对于已准备的 episode，直接传入对应目录。例如，推理已标注的 `2300719`。

```bash
EPISODE_DIR=../fine_label_500_20261021/fine_label_500_v3_runs/batch_012_500/run/episodes/2300719
python scripts/predict_episode.py \
  --episode-dir "$EPISODE_DIR" \
  --model "$MODEL" \
  --output output/2300719.json
```

如需使用微调权重，加 `--adapter` 指定 checkpoint。默认从 `fine_label_500_20261021`
读取 SOP、L2 边界及三视角视频路径。其他数据用 `--data-dir` 指向包含
`bench_selected.json`、`neutral_l2_annotations.json` 和 `video_manifest.jsonl` 的目录。
推理复用训练导出的重切和拼图逻辑，由 Qwen 的 `last_action` 和 `observed_actions`
填充后续窗口。对于计数动作，先补查未定位动作，再为每个已定位动作的完整区间发起一次
计数复核。最后把计数和末窗漏步骤结论合并到 episode 结果。

## 数据校验与边界

`train.sh`、百舸正式训练和 `evaluate.py` 默认使用 `data/v3_120s_motion_proxy_600episodes_per_action`。
主窗口保留原有 episode 划分，把时长达到 120 秒的窗口拆成包含更少连续 L2 的窗口。
第一批 500 条的导出及重切图片保存在 `data/v3_120s_motion_proxy`，供合并数据集引用。
`summary.json` 和 `manifest.jsonl` 中的源目录字段保留历史来源，不用于训练时加载图片。
时长含前后 4 秒上下文，单个 L2 加上下文仍超时则保留完整窗口。新窗口沿用教师
看到的 2 fps 采样点，重新生成边界图和提示词，并按 L2 重组原答案。若要重新导出，
请指定一个新的输出目录：

```bash
.venv/bin/python scripts/build_dataset.py --verify-images --output-dir data/v3_new
.venv/bin/python scripts/reexport_short_windows.py \
  --source-dir data/v3_new --output-dir data/v3_120s_new
.venv/bin/python scripts/align_count_reviews.py \
  --source-dir data/v3_120s_new --output-dir data/v3_120s_motion_proxy_new
```

第一批的 352 条计数样本继续使用 Astra 原始帧。176 条含教师复核结果，其余 176 条使用原来
已判定的教师标签，配合统一的新版提示词。复核也保留同一请求内原来已判定的动作。
`manifest.jsonl` 用 `source_request` 追溯原始请求，使用复核结果时记录 `teacher_refresh_response`。

第二批前 100 条沿用以上图像校验和长窗口重切流程。`merge_datasets.py` 将重切后的导出与
第一批合并，并把新生成的拼图放入合并目录。合并输入和样本数见合并目录的 `summary.json`。
历史分组复核导出曾位于 `data/v3_120s_motion_proxy_600episodes`；其重复清单已清理，
引用中的图片仍保留。若需重新生成单动作版本，先用 `merge_datasets.py` 向新目录重建
分组复核导出，再运行 `split_count_reviews.py --source-dir <重建目录>`。
现有的 `data/v3_120s_motion_proxy_600episodes_per_action` 无需重建。

`--verify-images` 会将请求 JSON 的 base64 图像逐张解码，与拼图 JPEG 字节比较，
确保顺序和内容一致。导出的 JSONL 使用源目录的绝对图片路径，因此训练环境必须
能读到该共享目录。标签来自 v3 成功结果的原始窗口响应，不会把人工三项粗标签
直接复制成细标签。训练、验证均按 episode 隔离。

正式数据包含 600 条 episode。训练集有 492 条 episode、1,367 个样本（765 个主窗口和 602 条计数复核）。
验证集有 108 条 episode、291 个样本（159 个主窗口和 132 条计数复核）。每条计数复核最多 31 张拼图。
百舸四卡使用 `train_4gpu.jsonl`，补入一条可在摘要中追溯的训练样本副本。
每轮 86 个优化器步，3 轮共 258 步。`data/smoke` 的两个短窗口可用于单步测试。

```bash
MODEL_ID=/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B \
  DATASET_DIR="$PWD/data/smoke" OUTPUT_DIR="$PWD/output/smoke" \
  MAX_STEPS=1 GRAD_ACCUM=1 SAVE_STEPS=1 EVAL_STEPS=1 \
  CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh

```

2026-11-18，本地权重检查通过：2 个分片，共 8.68 GiB。当前 Codex 容器没有挂载
`/dev/nvidia*`，因此仍无法在此处实测 CUDA 训练。四卡 A800 80 GiB 建议先保持
每卡 batch 1，以 `GRAD_ACCUM=4` 获得有效 batch 16。百舸正式训练每轮结束保存一次，
每 50 步验证一次。多卡由 `NPROC_PER_NODE=4` 启动数据并行，每张卡仍需容纳一份模型和
当前样本的激活。增加每卡 batch 前，以正式样本的实际峰值显存为准。

依赖和数据格式参照 ms-swift 的
[Qwen3.5 最佳实践](https://swift.readthedocs.io/en/v4.1/BestPractices/Qwen3_5-Best-Practice.html)
与[自定义多模态数据格式](https://swift.readthedocs.io/en/v4.1/Customization/Custom-dataset.html)。
