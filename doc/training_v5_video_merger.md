# v5-video rank16 + merger 全量微调（2026-12-11）

任务名：`ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger`。从同一 Qwen3.5-4B 基座独立起跑，LLM 保持 v5-video-rank16 的 LoRA，只新增 merger 全量训练。历史基线固定为 `ei-songlinze-qwen35-sft-20261205-v5-video-rank16-retry2/v0-20261205-142100/checkpoint-1407`，不从该 adapter 续训。

| 项目 | 本轮设置 |
|---|---|
| 基座 | `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B` |
| LLM | 原 adapter 的完全相同目标模块正则；rank16 / alpha64 / dropout0.05；LR `1e-4` |
| ViT | 全部冻结，原生视频按完整时间组分块，最多16384个合并前patch |
| merger | `model.visual.merger` 全量更新，27,271,680参数；LR `1e-5`；FP32优化权重 |
| 优化器 | AdamW，与基线相同的betas/eps/weight decay0.1；Swift multimodal仅拆分学习率组 |
| 调度 | 3 epochs，cosine，5% warmup，梯度裁剪1.0 |
| 批次 | 单机4卡，每卡batch1，累积4，有效batch16 |
| 随机性 | seed42 / data_seed42，LoRA初始化及数据打乱沿用基线 |
| 输入 | `data/v5_native_video_rank16`；原生三视角512×512，主窗2FPS，计数4/2/1FPS；每时间组256 tokens |
| 长度/精度 | max_length65536，BF16计算，LLM梯度检查点，packing=false，logits_to_keep=true |
| 验证/保存 | 每100步验证；每轮保存并保留3份；预计1407步，checkpoint-469/938/1407 |

本轮沿用2026-12-10全版本训练排除规则：删除录像起始不完整的 `2321670/2324153`，各1行，再追加2行补齐。四卡清单仍7496行，验证888行保持原始文件字节不变。**因此与历史基线存在两条训练样本及补齐记录的差异，不应宣称严格仅改变merger的消融。** 原始Prompt、assistant答案、窗口、采样和划分均不重建。过滤清单及哈希在预检报告和训练快照中保存。

## 入口与产物

```bash
# CPU检查：对照历史args、原生视频实际编码、微型Qwen/PEFT训练及保存恢复。
bash scripts/run_v5_video_merger.sh preflight

# 预览，不提交。
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v5-video-merger
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-video-merger

# 先执行显存探测，成功并检查峰值后再提交正式训练。
bash scripts/submit_baige_train.sh probe-v5-video-merger
bash scripts/submit_baige_train.sh train-v5-video-merger
```

CPU预检、提交预览、源码及Prompt快照位于 `tmp/ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger/`。显存探测独立写入 `output/ei-songlinze-qwen35-test-20261211-v5-video-r16-merger-memory/`，复用原v5-video最长样本清单，完整跑两遍，关闭验证和保存。正式checkpoint、日志、参数与 `merger_experiment_snapshot/` 写入：

```text
/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/qwen_lora/ei-songlinze-qwen35-sft-20261211-v5-video-r16-merger/
```

本轮使用独立的 `run_v5_video_merger.sh` / `train_v5_video_merger.sh`，保留历史训练入口。启动前保存源码、Prompt、实际过滤清单、验证输入、版本和哈希；保存epoch checkpoint时核对完整merger的6个参数张量。重复启动同一输出目录会拒绝覆盖，应使用独立retry名称和目录。

## 梯度与加载约定

不能仅设置 `freeze_aligner=false` 后使用all-linear目标，否则会向merger添加LoRA。本轮显式使用基线LLM目标正则和 `modules_to_save=['model.visual.merger']`，merger没有LoRA。`qwen35_merger_training.py` 在Swift准备PEFT之前将merger置FP32，并在DDP与优化器初始化之前检查训练参数。

视觉编码沿用上游forward和原始时间组顺序：每块ViT在no_grad下运行，再取其合并前特征，由启用梯度的merger重新投影。该方法会额外执行一次不保留梯度的merger，但无需复制上游ViT实现。merger使用非重入checkpoint控制激活显存；两次checkpoint计算关闭AMP权重缓存，避免no_grad前向与重算产生不同的缓存行为。该插件仅由新实验加载。

CPU验证覆盖分块/整段视觉结果及merger梯度相等、Swift模板scatter与LLM梯度检查点、Swift真实优化器分组、merger和LLM LoRA更新、冻结参数不变、完整adapter保存与恢复，以及HF视频特征接口。启动回调会检查优化器精确覆盖及学习率、首次merger梯度，并在每次保存时核验merger张量。

**后续推理加载需先把基座的merger置FP32，再加载adapter**，避免将FP32训练权重先舍入到BF16。新训练入口的Swift准备钩子已处理训练/adapter加载顺序；独立推理脚本应显式沿用此约定，并安装分块插件：

```python
base.model.visual.merger.float()
model = PeftModel.from_pretrained(base, checkpoint).eval()
```

必须选择已完成的明确checkpoint绝对路径。40条人工benchmark仍作为独立验证，后续对照需报告物体、SOP、可见性类别指标及具体人工原因覆盖。

训练已完成，后续评测固定最终checkpoint-1407。两套评测入口见 [2026-12-13评测说明](evaluation_v5_video_merger_20261213.md)。
