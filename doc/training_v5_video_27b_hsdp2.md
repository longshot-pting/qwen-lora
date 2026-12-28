# v5-video 27B：两卡分片、两组复制

2026-12-14 准备独立 HSDP 实验。Qwen3.8-27B 基座、v5-video 教师历史 SFT、rank16/alpha64、冻结 ViT/aligner 和 512×448 输入沿用 [27B DDP 方案](training_v5_video_27b_448.md)，改用 FSDP2 的二维混合分片。尚未提交正式 GPU 任务。

## 分组与数据

| GPU rank | 分片组 | 同一权重分片的复制组 | 输入 |
| --- | --- | --- | --- |
| 0 | 0、1 | 0、2 | 独立样本0 |
| 1 | 0、1 | 1、3 | 独立样本1 |
| 2 | 2、3 | 0、2 | 独立样本2 |
| 3 | 2、3 | 1、3 | 独立样本3 |

Accelerate 设置 `dp_shard_size=2`、`dp_replicate_size=2`，其余 TP/CP/SP 维度均为1。语言参数的 DTensor placements 为 `(Replicate(), Shard(0))`，全体4个rank仍为数据并行域。每卡batch1、梯度累积4，有效batch16；每个微批次四卡处理不同样本，组内收集当前层权重并归并梯度，复制组同步同一分片的梯度。二维mesh的机制见 [PyTorch FSDP2文档](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)。

冻结视觉编码器及merger每卡复制一份，继续使用已有分块插件，不参与参数分片。新布局每帧512×448，每时间组224个视觉tokens。每卡常驻语言权重约25 GiB、复制的视觉侧约0.86 GiB，另需加上LoRA、临时收集参数、激活和计算缓冲。以上是存储组成估算，不是训练峰值。

初始化采用各rank独立从共享盘加载基座，再分片，未启用仅rank0加载的CPU RAM优化，以保留冻结视觉侧的可靠初始化。四个进程同时加载BF16模型时，主机RAM中的权重合计可能接近210 GiB，另需加载和数据处理余量；资源准备需同时检查CPU内存。

数据仍为 `data/v5_native_video_512x448_20261214/`，冻结的7493/888行和当前全版本排除规则保持。实际四卡训练清单为7496行。学习率1e-4、cosine、5% warmup、AdamW、3 epochs、随机种子42、BF16、packing关闭、非thinking、序列上限65536。按当前清单每轮469步、共1407步，每100步验证；每轮保存并保留3份checkpoint，预计step469/938/1407。

## 入口与产物

配置为 `scripts/v5_video_27b_hsdp2.json`，二维mesh环境和任务名集中在 `scripts/v5_video_27b_config.sh`、`scripts/run_v5_video_27b.sh`。专用入口为 `scripts/run_v5_video_27b_hsdp2.sh`，复用 `scripts/train.sh`。

训练重试任务为 `ei-songlinze-qwen35-sft-20261214-v5-27b-r16-448-hsdp2-retry1`，权重、状态、日志和快照写入 `QWEN_CHECKPOINT_ROOT/<任务名>/`，允许Swift增加版本目录。原任务目录已存在实验快照，提交时触发保护退出，保留原目录。探测任务为 `ei-songlinze-qwen35-test-20261214-v5-27b-r16-448-hsdp2-memory`，输出写入仓库 `output/<任务名>/`。任务名遵循仓库要求的qwen35前缀，实际模型由27b标识和固定绝对路径记录。

```bash
# CPU编码、参数和提交预览，不提交GPU任务。
bash scripts/run_v5_video_27b_hsdp2.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v5-video-27b-hsdp2
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-video-27b-hsdp2

# 可选：已分配四卡的环境中执行显存探测。
bash scripts/run_v5_video_27b_hsdp2.sh memory-probe

# 由用户执行：直接提交百舸正式训练，等待平台调度；不自动运行显存探测。
bash scripts/submit_baige_train.sh train-v5-video-27b-hsdp2
```

2026-12-14 按用户要求完成正式提交准备，尚未提交排队。已查询当前队列 `aihcq-7b1htq4f369f`（北京-A800-F），每台主机128核CPU、1024 GiB RAM和8张A800-SXM4-80GB；本实验固定申请单机4张GPU、512 GiB RAM、64核CPU，另设置64 GiB的 `/dev/shm` 容量（共享内存实际占用也计入RAM，不是额外申请64 GiB RAM）。资源数集中在 `scripts/v5_video_27b_config.sh`。

`scripts/submit_baige_train.sh` 为本实验调用 `scripts/baige_hsdp_job.py` 生成 `tmp/<任务名>/baige_job.json`；`DRY_RUN=1` 只写入预览，正式提交通过 `aihc job create -f` 使用同一格式的JSON，确保 `memory=512` 真正进入 `jobSpec.resources`。模板字段依据 [百舸官方CLI文档](https://cloud.baidu.com/doc/AIHC/s/Tm7x702fo)，不是通过容器环境变量声明内存。PFS挂载、数据版本、二维mesh、checkpoint路径、3轮保存策略保持本实验配置。

默认GPU资源键为 `baidu.com/a800_80g_cgpu`，与已查询的队列一致。`BAIGE_GPU_RESOURCE` 仅用于指定平台实际存在且与队列匹配的其他资源键；当前队列没有A100资源。资源查询为调度额度，不代表未来容器实际空闲RAM；512 GiB是为约210 GiB初始CPU权重及额外开销留余量，尚未测量27B GPU/RAM峰值或吞吐。跳过GPU显存探测是本次用户选定的提交方式。

CPU预检与命令预览位于 `tmp/<训练任务名>/`。独立四CPU进程检查入口为：

```bash
.venv/bin/python tests/check_hsdp2_distributed.py \
  --output tmp/ei-songlinze-qwen35-sft-20261214-v5-27b-r16-448-hsdp2/cpu_distributed
```

该检查需要本机Gloo通信，只创建随机初始化的小Qwen，不加载正式27B权重，也不执行GPU计算。

加入 `--bf16` 并将输出改为 `cpu_bf16/`，可复查BF16基座、FP32 LoRA的混合精度路径。

## 显存探测

从原最长主窗口、最多帧数与最长计数探测清单生成独立输入，保留完整片段和采样率。每个长样本在每个rank上累积4个微批次，然后更新一次；重复两轮，覆盖Adam初始化后的训练峰值，保持正式训练的有效batch16。探测输入及哈希位于 `tmp/<探测任务名>/inputs/`，不修改冻结数据。

探测不保存checkpoint，每步对原小份探测清单做loss验证，其中包含最长验证计数片段。4个rank分别保存GPU显存记录；运行时回调还会核验分片组和复制组、DTensor placements、LoRA训练范围及视觉冻结状态。组配置错误会立即报错，避免实际退回四片或普通DDP。

## FSDP2和LoRA适配

当前安装的Trainer会将自动包装策略替换为PEFT的FSDP1 callable，Accelerate的FSDP2转换器无法直接识别。`hsdp2_experiment.install_fsdp2_interop()`仅在显式启用本实验、且模型为qwen3_5时适配：

- 每个语言decoder单独分片，FP32的LoRA线性层另成分片单元，使其与BF16冻结权重保持各自的原始dtype。
- decoder使用FSDP激活检查点重算，保留dropout RNG；关闭普通gradient_checkpointing，避免两套重算同时启用。
- 视觉参数保持冻结和复制，原生视频分块编码继续使用现有插件。

这些是项目内的进程级适配，不修改虚拟环境包文件。软件版本和相关源码哈希随实验固定；升级PyTorch、Accelerate、Transformers或PEFT后应重新执行兼容性检查。

## 保存与恢复

正式训练明确设置 `save_only_model=false`，每轮保留分片的DCP模型/Adam状态、学习率调度器、Trainer状态和各rank的随机状态。另由所有rank共同收集仅含LoRA的张量，由rank0保存标准 `adapter_model.safetensors` 和 `adapter_config.json`，便于后续推理；不会为导出adapter聚合整套27B冻结权重。

续训应固定原checkpoint绝对路径，通过Swift的 `--resume_from_checkpoint` 恢复，保持四卡、2×2分组、数据及Prompt协议兼容。标准adapter用于推理或新实验初始化，DCP和优化器/调度器/随机状态用于完整续训，不能仅保留adapter后声称支持等价恢复。

验证状态以 `tmp/<训练任务名>/preflight.json` 和 `cpu_distributed/result.json` 为准。CPU小模型检查不能替代正式27B的BF16 CUDA训练和显存探测；本轮准备不代表GPU任务已提交。

## 本轮验证结果

- CPU编码已核对5条新模型代表样本，最长32171 tokens；本地训练/探测和百舸提交预览通过。安装版本中Trainer到Accelerate的实际参数转换也已核对，确认2×2 mesh、复制的视觉侧和分片保存格式。
- 四个CPU进程分别验证FP32与BF16基座+FP32 LoRA两条路径，使用包含Gated DeltaNet及full attention的小型随机Qwen，包含冻结ViT分块编码和模拟训练前置视觉嵌入钩子。
- 4路数据分配、DTensor分片、梯度累积4及跨组同步通过。FP32的60个梯度张量与单模型batch16对照，总体相对L2误差约1.21e-7，更新结果通过严格比较。BF16总体梯度相对L2误差约0.45%；低精度累积存在舍入，不要求逐元素或更新与单模型位级一致，小范数梯度的相对误差更高，原始比较记录保留在 `cpu_bf16/gradient_comparison.json`。
- 两条路径的标准LoRA导出/重新加载、DCP模型和Adam状态恢复后继续更新均通过，冻结基座及视觉参数保持不变。CPU测试用SUM/组大小等价实现Gloo缺少的AVG，并为同步CPU运算补齐空stream/event接口；这些适配只存在于测试进程，正式NCCL代码不受影响。
- 视频加载worker与像素测试2项、历史原生视频评测9项、历史rank16训练入口对照1项通过。

没有提交27B GPU显存探测、正式训练或评测，当前没有27B GPU峰值、吞吐或训练指标。
