# Qwen3.5-4B 原生视频输入与当前拼图方案

核对日期：2026-12-04。本文说明模型输入方法，不代表当前训练或评测已切换输入格式。

## 资料范围

Qwen3.5-4B 官方模型卡引用的是发布说明。此次没有找到与该 4B 模型对应的独立技术报告，因此以官方 4B 配置、处理器及模型实现为直接依据；《Qwen3-VL Technical Report》仅用于解释已在 3.5 实现中核实的视频时间戳设计，不能将其全部训练配方、视觉结构和实验结果直接套用到 Qwen3.5-4B，也不能混用 Qwen3.5-Omni 报告。

- [Qwen3.5-4B 官方模型卡与视频调用示例](https://huggingface.co/Qwen/Qwen3.5-4B)
- [Qwen3.5 官方发布说明](https://qwen.ai/blog?id=qwen3.5)
- [4B 模型配置](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json)
- [4B 视频预处理配置](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/video_preprocessor_config.json)
- [Transformers Qwen3VLProcessor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/processing_qwen3_vl.py)
- [Transformers 视频预处理](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py)
- [Transformers Qwen3.5 模型实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
- [Qwen3-VL Technical Report，§2.3、§3.2.7](https://arxiv.org/html/2511.21631v2)

当前仓库安装 Transformers 5.2.0。本地模型的 `preprocessor_config.json` 指定 `Qwen3VLProcessor`，视频配置指定 `Qwen3VLVideoProcessor`。上述在线实现可能随版本更新，复现实验时应同时保存本地依赖版本及处理配置。

## 原生视频输入流程

```text
视频文件 / 带真实时间信息的采样帧
  → 解码并按时间采样
  → 调整分辨率、标准化
  → 时空 patch 投影与视觉编码
  → 空间特征合并、投影到语言模型维度
  → 时间戳文本与视觉 token 按时间交错排列
  → 与任务 Prompt 一起进入语言模型
  → 生成答案
```

模型不直接理解 MP4 压缩码流。视频处理器将选中的帧转换为 `pixel_values_videos` 和 `video_grid_thw`；图像路径对应 `pixel_values` 和 `image_grid_thw`。

### 采样与时空编码

官方调用示例使用 `fps=2`，且允许修改采样策略。2 FPS 是处理器的默认设置，不是模型的能力上限，也不意味着读取原视频所有帧。

本地及官方 4B 配置一致：

- `patch_size=16`：空间 patch 为 16×16 像素。
- `temporal_patch_size=2`：相邻两个采样帧的对应区域联合投影。
- `spatial_merge_size=2`：将 2×2 空间特征合并为一个语言侧视觉 token。

设实际缩放后的帧大小为 H×W，采样帧数为 N，则忽略文字及分隔符时，视觉 token 数约为：

```text
ceil(N / 2) × (H / 32) × (W / 32)
```

尺寸实际由处理器对齐；不足一组的尾帧会按实现补齐。公式用于预算，不替代实际编码长度检查。“两帧”是局部 patch 编码单位，不是模型只能理解两帧。视觉编码后，更长时序关系由语言模型结合整段 token 序列处理。

### 时间戳

处理器根据真实帧索引与 FPS 计算每个时间组的时间戳，并在其视觉 token 前插入文本，例如：

```text
任务说明
<0.5 seconds> <vision_start> [时间组 1 的视觉 tokens] <vision_end>
<1.5 seconds> <vision_start> [时间组 2 的视觉 tokens] <vision_end>
……
答案
```

这是结构示意，时间点由实际采样决定。直接传入已采样帧时必须保留真实 FPS 和帧索引元数据，避免处理器使用错误的默认 FPS。窗口裁剪后的相对时间与 episode 绝对时间必须显式对应，例如 `episode_time = clip_time + clip_start_s`。

## 推理调用

官方模型卡提供 OpenAI 兼容接口示例。服务端需先按对应引擎文档启用视频输入；模型卡中 vLLM 的可调帧采样示例使用 `--media-io-kwargs '{"video": {"num_frames": -1}}'`。

```python
from openai import OpenAI

client = OpenAI()  # 由环境配置服务地址和凭据
response = client.chat.completions.create(
    model="Qwen/Qwen3.5-4B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": "https://example.org/clip.mp4"}},
            {"type": "text", "text": "Describe the actual actions and their completion states."},
        ],
    }],
    max_tokens=8192,
    temperature=0,
    extra_body={
        "mm_processor_kwargs": {"fps": 2, "do_sample_frames": True},
        "chat_template_kwargs": {"enable_thinking": False},
    },
)
print(response.choices[0].message.content)
```

将示例地址替换为服务端可访问的视频。采样参数和 thinking 开关的接口名称依赖服务框架，上述格式来自官方模型卡的 vLLM 示例；不能假设所有服务端通用。自定义原始帧输入时，应使用支持视频及元数据的 processor 路径，而不是将帧误标成彼此独立的 image。

## 训练时如何使用

原生视频 SFT 的输入侧应复用推理时的视频解码、采样、分辨率、时间戳和 chat template；目标侧提供教师答案。语言模型学习在视频与任务条件下预测答案 token。视频输入不是“每看一帧就必须输出并锁定一个标签”。

同一次请求生成答案时，采样视频已进入上下文，答案可以利用该请求内较早与较晚的画面。若把同一 episode 拆成独立训练样本，模型不会自动跨样本保留视觉状态；需要显式传入历史文字、旧图像或视频。

冻结视觉编码器仍允许视觉特征进入语言模型；是否更新视觉编码器、merger/aligner 或语言 LoRA 是另一个训练配置问题。更换为原生视频输入不等同于必须解冻视觉编码器。

## 当前仓库实际输入

v5 主窗口按时间采样后，将最多四个时刻横向排列，每个时刻将 HEAD、左腕、右腕纵向排列。一张完整拼图包含最多 12 个视图小画面。模型收到多张 image 及说明列顺序、时间戳的文字；原生视频的跨帧 patch 路径没有被使用。

- 每张拼图上限为 512 个视觉 token，预算覆盖整张图，不是每个小画面各有 512 tokens。
- 训练和当前评测的序列上限为 65536；官方模型支持更长上下文不代表当前运行自动使用它。
- ViT 分批编码用于控制显存，编码后仍拼接回同一个语言输入；它不等同于 episode 分窗，也不自动提供跨请求记忆。
- 训练时沿用 Astra 动作历史；已有闭环评测以模型动作历史替换该段，并使用模型计数定位与恢复。

相关代码：`scripts/train.sh`、`scripts/qwen_training_length.py`、`scripts/window_inputs.py`、`scripts/qwen_protocol.py`、`scripts/evaluate_v4_episodes.py`、`scripts/qwen35_chunked_vision.py`。

## 分窗的纠错边界

如果旧窗口画面已退出上下文，只保留错误文字，后续窗口通常无法可靠修正过去；已保存标签也不会自动回写。后续重叠画面或终态可能提供部分新证据，但不能凭空恢复已丢失动作。

即使改成原生视频，每个窗口仍是独立请求时，也存在这一限制。加入模型历史训练可以降低对错误历史的盲目信任，不能替代视觉回看。真正的跨窗口纠错需要保存可检索旧帧/短片段及其时间位置，并允许修改旧结论。

## 建议的输入消融

保持窗口、任务定义和标签协议一致：

1. A：沿用当前四时间点横向拼图。
2. B：每个时间点只拼接同步三视角，形成一帧，再沿时间组成视频走原生路径。

匹配采样时刻及总视觉 token 预算，分别记录空间分辨率、实际帧数和编码长度。原生输入未必在相同预算下更优，需实测。正式 SFT 与评测应使用同一输入方案；仅切换现有 image adapter 的推理输入只能作为诊断探针。

优先比较动作完成状态、重复计数、时间定位及小部件可见性。输入改变的收益与跨窗口回看纠错的收益应分开评估。
