# v5-video：Qwen3.8-27B、rank16、512×448

现另准备了 [两卡分片、两组复制的FSDP2方案](training_v5_video_27b_hsdp2.md)。本文保留普通DDP对照的独立配置和已有CPU预检记录。

2026-12-14 新建独立实验，沿用 v5-video-rank16 的教师历史 SFT 方法。基座为 `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.8-27B`，从该基座新建语言模型 all-linear LoRA，rank16/alpha64；冻结 ViT 和 aligner。任务前缀遵循仓库的 `qwen35` 约定，实验标识包含 `27b` 区分实际模型。

## 数据和合成帧

独立数据目录为 `data/v5_native_video_512x448_20261214/`，从冻结的 `data/v5_native_video_rank16/` 派生。原 7493 条训练、888 条验证、四卡补齐规则、全部 messages/assistant 答案、相机路径及采样时刻保持原样；训练时继续应用当前 `training_exclusions.json`，实际训练清单由 `training_inputs/` 固定。历史 512×512 描述文件不修改。

```bash
.venv/bin/python scripts/prepare_v5_native_video_448.py
```

已逐文件读取该实验引用的 7668 路源 MP4 文件头：2556 个 episode 的三路视频均为 854×480、30 FPS。每个采样时刻选择最近解码帧，场景画面缩至 512×288，双腕各缩至 256×144，保持比例、按整数像素取整。场景左上角为 `(0,8)`，左腕为 `(0,296)`，右腕为 `(256,296)`；上下各补黑 8 像素，总画布 512×448。

新描述文件明确写入 `frame_size: [512,448]` 并重新计算内容哈希，加载器按描述文件决定尺寸。旧描述文件缺少该字段时继续使用历史 512×512 布局。每个时间组的网格为 `[T,28,32]`，空间合并后为 14×16＝224 tokens，比旧版 256 少 12.5%。相邻两张采样帧组成一个时间组；主窗口仍为 2 FPS，计数仍为 4/2/1 FPS，首尾帧和源时间戳沿用原协议。

## 训练、探测与产物

入口为 `scripts/run_v5_video_27b.sh`，配置集中在 `scripts/v5_video_27b_config.sh`。当前接入普通 DDP：每卡一个完整 BF16 基座，不进行基座参数分片。四卡、每卡 batch1、梯度累积4、有效 batch16、学习率1e-4、cosine、5% warmup、AdamW、3 epochs、gradient checkpointing、packing 关闭、非 thinking。沿用冻结 ViT 每批 16384 pre-merge patches、序列上限65536，以及仅对监督位置计算 logits。

训练任务为 `ei-songlinze-qwen35-sft-20261214-v5-27b-r16-448-ddp`，正式权重写入 `QWEN_CHECKPOINT_ROOT/<任务名>/`；每轮保存、保留3份，预计保存 step469/938/1407，每100步验证。日志、训练参数、过滤后输入、Prompt 源码和模型配置随训练目录快照保存。

探测任务为 `ei-songlinze-qwen35-test-20261214-v5-27b-r16-448-ddp-memory`，结果写入仓库 `output/<任务名>/`，不保存 checkpoint。各卡依次执行最长帧数和最大序列预算样本，重复两轮，覆盖 AdamW 状态初始化后的前向和反向；每步在同一小份探测清单上执行 loss 验证，其中包括最长验证计数片段。四卡分别保存显存记录。探测用于确认 DDP 是否可行，尚未获得实测峰值。

```bash
# CPU 实际编码和两套命令预览；不加载 27B 权重。
bash scripts/run_v5_video_27b.sh preflight
DRY_RUN=1 bash scripts/run_v5_video_27b.sh train
DRY_RUN=1 bash scripts/run_v5_video_27b.sh memory-probe
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v5-video-27b
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-video-27b
```

CPU 预检和提交预览保存在 `tmp/<训练任务名>/`。以上命令不提交 GPU 任务。百舸提交入口仍沿用仓库默认的 A800 80GB 资源键；使用 A100 80GB 时须以平台实际资源键设置 `BAIGE_GPU_RESOURCE`，预览的 `gpu_resource` 字段记录所选资源。已分配四张 A100 80GB 的环境可直接运行本地 `memory-probe` 入口。新模型使用 Transformers 的 qwen3_5 架构；处理器编码通过也不代表完整权重加载、CUDA kernels 和反向训练已通过。

## 显存判断

本地 safetensors 全部 BF16 张量合计约51.75 GiB，包含MTP；实际模型装载可能略有差异。按语言层二维线性权重估算，rank16 LoRA约1.167亿参数，若参数、梯度和Adam两份状态均为FP32，合计约1.74 GiB。DDP将完整基座复制到每张卡，四卡不会将该部分显存除以4。

512×448只减少视觉序列，不能减少基座权重。最长代表样本仍约3.2万tokens；按64层、隐藏维5120、BF16粗估，逐层保留一份输入就约20 GiB。加上权重和LoRA状态，已约73 GiB，尚未计入attention/MLP临时张量、视觉编码、logits/loss和CUDA分配器开销。这是组成项估算，不是实测峰值或严格下界；当前长序列下DDP有较高OOM风险。

若DDP探测不能通过，优先使用独立实验名接入ZeRO-3，分片BF16基座权重，同时保留rank16和现有输入分辨率。当前入口未接入ZeRO-3，也未新增27B闭环评测；历史4B评测入口继续固定其原基座、checkpoint和512×512输入，不能用于本实验。

## 本地验证结果

CPU预检已通过，使用新模型自己的处理器及实际Swift训练模板编码5条样本，断言视频网格为 `[T,28,32]`、每时间组224个视觉tokens、时间戳与采样一致、答案监督完整且序列不超过65536。两套本地命令和提交预览均通过，任务名分别51/59字符，保存路径和rank16/alpha64配置已核对；预览未提交任务。

| 样本 | 帧数 | 时间组 | 512×448实测含答案长度 |
| --- | ---: | ---: | ---: |
| train line2 | 60 | 30 | 10808 |
| train line4 | 104 | 52 | 12642 |
| 主窗口 episode2307493 | 161 | 81 | 22271 |
| 主窗口 episode2356265 | 161 | 81 | 22988 |
| 计数 episode2288060 | 269 | 135 | 32171 |

最长代表计数样本从36491降至32171，减少4320 tokens。对原训练、验证及四卡补齐清单合计15877行逐行核对，messages、答案、相机、采样时刻和补齐记录一致，描述文件只新增frame_size并重新寻址。像素和解码worker测试2项、历史原生视频评测回归9项通过。较早的训练入口测试另外存在4个失败断言、3个错误：v4历史数据未挂载，以及v5断言仍期待未过滤路径，与现行training_inputs排除机制不符；本轮未修改这些历史测试。验证摘要保存在临时目录的 `validation_notes.json`。

状态：512×448数据、CPU预检及提交预览完成。未提交27B GPU探测、训练或评测，没有27B显存峰值或训练指标。
