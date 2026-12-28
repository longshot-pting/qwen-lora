# v6 最长 episode：整段 2 FPS 四时刻拼图显存探测

创建日期：2026-12-08。任务名：`ei-songlinze-qwen35-test-20261208-v6-2fps-full-memory`。

本实验检查完整视频输入下的 LoRA SFT 资源需求。输入准备、CPU 编码预检和提交预览不代表 GPU 探测已执行。通过条件是四个 rank 都完成两次优化器更新，loss/梯度正常、无 OOM，并保留显存日志；不评估质检准确率。

## 固定输入

- 从冻结的 v6 训练划分中按完整 episode 时长选最长样本：`2370918`，398.633333 秒，原有六个主窗口。
- 三路原视频由 `data/fine_label_v5_20261202_count_fps421/video_manifest.jsonl` 定位；三路 ffprobe 时长均为 398.633333 秒。
- 全片固定 2 FPS：`0.0, 0.5, …, 398.5`，共 798 个同步时刻，不按窗口边界重置采样网格。不丢弃中间时刻，不对长视频降帧率。
- 每个时刻按 HEAD、LEFT、RIGHT 纵向排列；每个小画面为 320×180。最多四个连续时刻横向拼成一张图片，共 200 张拼图；最后一张包含两个时刻。另有 0 秒首帧和最后可解码帧附近 398.6 秒的独立三视角图，总计 202 张。
- 输入仍走多 image 路径，不走原生 video 时空 patch 路径。每张完整拼图最多 512 个视觉 tokens，不是每个时刻或每个视角各 512。
- 整段仅有一次主请求；保留原 11 个有效子任务边界，全部为 JUDGE；历史输入为 `[]`，没有教师历史答案。第一阶段不做独立计数复核。
- 五项标签按原优先级合并，正例证据和动作记录按原顺序保留，最终遗漏取原末窗答案。该 episode 无历史 unfinished_actions，迁移无需回填。这只是探测用监督，没有重新请教师标注，不作为正式全视频数据集或质量评测参考。

输入位置：`data/v6_full_episode_2fps_probe_20261208/`。`sample.jsonl` 是一个唯一样本，`memory_probe_4gpu.jsonl` 重复八次，让四个 DDP rank 在两步中都读取同一完整样本。`val.jsonl` 是入口兼容用同一条样本，验证关闭，不计算验证指标。

`encoding.json` 使用实际 ms-swift template、tokenizer 和实际图片尺寸对应的 smart-resize 网格，检查完整 token 数、视觉 token 数及未截断的监督答案；CPU 预检不分配像素张量或模型权重。GPU 加载时仍运行真实图片预处理和视觉编码。

2026-12-08 CPU 预检结果：完整序列 **118816 tokens**，其中视觉 **102190**、非视觉 **16626**（含监督答案 **1127**）；202 张图与 image 标记一致，答案完整保留，没有截断。原六个窗口的 13 条动作记录和三条物体异常证据完整迁移。实际三路取帧 PTS 与目标时间误差均在 0.1 秒以内。输入与源码哈希检查、训练参数预览、百舸提交预览及四项既有 v6 训练入口回归通过；**尚未提交 GPU 作业，没有显存实测结果**。

## 训练资源与过程

| 项目 | 配置 |
|---|---|
| 模型 | `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B`，不加载 adapter |
| GPU | 单机 4×A800 80GB；DDP，每卡完整模型和相同完整视频输入 |
| 训练范围 | LoRA all-linear，rank 16 / alpha 64；冻结 ViT 与 aligner |
| 精度 / batch | BF16，每卡 batch 1，梯度累积 1，packing=false |
| 序列上限 | 131072，实际编码必须低于该上限；禁止缩短输入后宣称通过 |
| 视觉 | 每图最多 512 tokens，冻结 ViT 每批最多 16384 个合并前 patches |
| 内存配置 | 梯度检查点开启，use_logits_to_keep=true，沿用当前环境注意力实现 |
| 优化器 | AdamW，学习率 1e-4，weight decay 0.1，梯度裁剪 1.0 |
| 探测步数 | 连续 2 次完整前向、loss、反向和优化器更新；第二步覆盖 Adam 状态初始化后的峰值 |
| 调度 | constant、warmup=0；只用于短探测，不代表正式训练调度 |
| 保存与验证 | save_strategy=no，eval_strategy=no；不保存 checkpoint |

本轮测试原语言输出头的 SFT，不包含尚未实现的附加分类头，不代表全参训练、分类与生成联合训练或生成推理的显存结果。四卡数据并行不会把单样本可用显存合并为 320GB。

## 入口

```bash
# 首次准备完整视频拼图与 CPU 编码结果。
.venv/bin/python scripts/full_episode_probe.py prepare
# 仅 CPU 编码阶段中断，且 sampling/sample 已完成时，可校验来源后续做。
.venv/bin/python scripts/full_episode_probe.py finalize

# 已准备输入的来源、图片、源码和清单哈希检查。
bash scripts/run_full_episode_probe.sh preflight

# 预览实际训练参数、百舸任务配置，不提交。
DRY_RUN=1 bash scripts/run_full_episode_probe.sh memory-probe
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v6-full2fps

# 单独执行以下命令才会创建 GPU 作业。
bash scripts/submit_baige_train.sh probe-v6-full2fps
```

新入口复用原 `scripts/train.sh`、冻结视觉分批插件及每 rank 显存回调。原 v6 数据、执行入口和被 Prompt 合约固定的公共训练源码均不修改。百舸入口把新数据目录传给新执行脚本，序列上限由专用配置固定。

CPU 预检、命令和提交 JSON 预览保存在 `tmp/ei-songlinze-qwen35-test-20261208-v6-2fps-full-memory/`。

## 产物与判定

GPU 输出为 `output/ei-songlinze-qwen35-test-20261208-v6-2fps-full-memory/`，包含 `train.log`、`gpu_memory.rank{0..3}.jsonl`、每 5 秒采集的 `nvidia_smi.csv`、实际训练参数及输入/源码快照。`train.completed` 只表示训练命令退出成功，仍须结合日志判断；失败则记录 `train.failed` 退出码。重试使用独立任务名及目录，不覆盖已有探测。

检查每个 rank 均出现 step 1、step 2 和 train_end；结合训练日志确认 loss、梯度范数正常，实际执行两次更新。汇总各卡 `peak_allocated_gib`、`peak_reserved_gib`、驱动侧显存峰值以及每步耗时。若 OOM，保留报错堆栈、rank 日志和监控，区分视觉编码、语言模型前向、反向或优化器更新阶段；不自动降低 FPS、图片预算或截断输入。

本轮只能回答这个最长时长样本的可运行性与资源需求。不同长宽比图片、输出长度和其他任务设置仍可能有不同峰值，不以一次通过保证全部未来配置。
