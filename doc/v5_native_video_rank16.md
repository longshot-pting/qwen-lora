# v5-rank16 三视角原生视频实验

实验从 Qwen3.5-4B 基座独立训练，复用 v5 的训练/验证划分、子任务窗口、Astra 历史、计数定位与 assistant 答案。模型使用 rank 16、alpha 64 的 all-linear LoRA，冻结 ViT 和 aligner。正式训练与 v5-rank16 共用优化器、学习率、随机种子、四卡批次、三轮训练和评估频率。

## 数据与输入

数据已发布到 `data/v5_native_video_rank16`。训练 7,493 条，验证 888 条。四卡训练复用 v5 的 3 条补齐记录，共 7,496 行。每条 JSONL 使用一个 `<video>`，并在 `videos` 中引用有内容哈希的 `.clip.json`。描述文件保存三路源 MP4 的路径和全精度采样时刻。训练插件用 PyAV 就地解码，运行环境需能读取同一 PFS 上的源视频。

主窗口沿用 v5 的实际 2 FPS 采样点、strict80/core4 边界和上下文，按绝对时刻并入首尾帧并去重。计数复核复用 v5 实际 4/2/1 FPS 采样记录。每路选择离目标时间最近的解码帧；每个时间组的时间戳使用胸部画面的原始 PTS 换算为任务绝对时间，处理器关闭二次抽帧。原生处理器将每组首尾帧时间取中点并显示一位小数。

合成帧为 512×512，胸部占上方 512×288，左、右腕在下方各占 256×144。保持各相机宽高比，垂直居中留黑。合成后每个时间组共 256 个空间位置。ViT 按完整时间组分批，每批上限 16,384 patches；编码后的视觉特征按原顺序送入同一个语言模型窗口。

## 本地验证

全量配对核对了 8,381 个 assistant 答案，检查了 7,668 路源视频的可读文件头与末端时间覆盖。CPU 用实际 ms-swift 训练模板编码了 5 条代表样本，包括以下边界样本。检查覆盖视频网格、时间戳、视觉 token 数、答案监督范围。全量保守预算最大为 42,493 tokens。

| 样本 | 采样帧 | 时间组 | 实测含答案序列长度 |
|---|---:|---:|---:|
| 主窗口，episode 2307493 | 161 | 81 | 24,863 |
| 主窗口，episode 2356265 | 161 | 81 | 25,580 |
| 计数复核，episode 2288060 | 269 | 135 | 36,491 |

训练模板和 HF 视频特征接口的分块测试使用小型 Qwen3.5 ViT，比较分块与整段视觉输出。四卡探测数据包含最多帧数及最大预算对应的三条独立样本，包含一条验证集计数样本。探测在独立目录运行并关闭 checkpoint 保存；正式训练从基座开始。GPU 峰值、训练吞吐和质检指标留待实际运行测量。

复查现有数据及代表样本可运行

```bash
OMP_NUM_THREADS=2 .venv/bin/python scripts/check_v5_native_video.py --encode
```

在百舸预览探测与正式训练配置可运行

```bash
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v5-video-rank16
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v5-video-rank16
```

如需在新的目录复建数据，使用 `scripts/prepare_v5_native_video.py --output <新目录>`。本地训练及探测分别由 `bash scripts/run_v5_native_video.sh train` 和 `bash scripts/run_v5_native_video.sh memory-probe` 启动。

## 视频模型闭环评测

入口为 `scripts/run_v5_native_video_evaluation.sh`，协议为 `qwen_v5_native_video_episode_closed_loop_v1`。默认模型固定为 retry2 的最终 `v0-20261205-142100/checkpoint-1407`，与 v5 使用最终 checkpoint 的选择规则一致。

测试集直接复用 `data/fine_label_v5_eval_20261203` 冻结快照：256 个 episode、888 条评分样本，其中主窗口 664 条、计数复核 224 条。跨版本子集仍为 180 个 episode / 624 条，其余 76 个 episode / 264 条。启动时逐行核对视频版验证输入的答案、Prompt 转换、相机和采样时刻，评分保留 v5 的行号和参考样本哈希。

评测的全精度采样时刻读取自训练时生成的 `.clip.json`，其内容哈希文件名由已固定 SHA-256 的视频版 `val.jsonl` 引用。预检先验证描述文件内容哈希，再对照冻结 v5 参考重建 Prompt、核对采样说明和首尾时刻、三路相机、episode ID、样本类型及 assistant 答案。评测无需读取 `source_sampling` / `training_sampling` 指向的教师中间目录；这些字段仍保留来源记录。原始数据生成入口 `prepare_v5_native_video.py` 继续读取源采样文件。

主窗口删除 Astra 历史后绑定模型实际生成的累计历史，输入三视角原生视频。计数定位、候选筛选、恢复、无法定位时的 uncertain 结果、格式错误后的 episode 停止规则和评分均复用 v5 闭环流程。恢复与 v5 的 `count_observation_v1` 一样使用当前主窗口的采样画面，视频版包含并入的首尾时刻。计数片段由模型定位得到的 Subtask 区间加原有上下文产生，使用 v5 的 inclusive linspace 和 4/2/1 FPS；直接生成 `.clip.json`，不渲染中间 JPEG 拼图，不使用参考计数位置。计数 Prompt 保持 observation-only，由程序根据 observed_count 派生 verdict。

每个视频时间组 256 个空间位置，绝对任务时间戳，ViT 最大 16384 pre-merge patches。四卡独立副本，完整 episode 分卡，串行处理各窗口。BF16、非 thinking、temperature=0、最大输出 8192、序列上限 65536，与 v5 一致。闭环动态计数区间可能与教师片段不同，按实际长度执行上限检查，不静默降低帧率。

原生视频通过 PyAV 解码，计数区间计算仍调用 `ffprobe` 读取三路源视频时长。`run` 和 `resume` 在加载模型前通过 `scripts/activate_ffmpeg.sh` 激活并检查共享盘的 `.cache/ffmpeg-runtime/bin`；可用 `FFMPEG_BIN_DIR` 指定其他运行时。`preflight`、`DRY_RUN=1` 的 `run` 和 `merge` 不需要 FFmpeg。

```bash
# CPU 预检：固定 checkpoint、测试输入、媒体属性、代码版本和四卡分片。
bash scripts/run_v5_native_video_evaluation.sh preflight

# 提交预览，不启动 GPU 任务。
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5-video-rank16

# 提交一机四卡闭环评测。
bash scripts/submit_baige_train.sh eval-v5-video-rank16

# 已分配四卡的环境中直接运行。
bash scripts/run_v5_native_video_evaluation.sh run
```

默认任务名与本地输出均指向 `ei-songlinze-qwen35-test-20261207-v5-video-rank16-closedloop-retry1`，输出目录为同名 `output/` 子目录。正式提交入口为 `scripts/submit_baige_train.sh eval-v5-video-rank16`，无需临时封装或额外路径环境变量。后续验证继续读取 `data/fine_label_v5_eval_20261203` 冻结参考和 `data/v5_native_video_rank16/val.jsonl` 视频清单，三路源视频位于整合集的 `videos/<episode_raw_id>/`。预检后可直接 `run`，会验证并复用计划。已有 episode 输出使用 `resume`。`merge` 只合并完整提交的 episode，不加载模型。每个 episode 保存实际输入 messages / videos、原始输出、计数采样描述和提交哈希；产出 `predictions.jsonl`、`metrics.json`、`metrics.csv`、`semantic_review.html`。复核页展示实际视频描述中的完整采样时刻和三路源视频链接，参考拼图作为独立对照。

```bash
# 本地续跑或合并。
bash scripts/run_v5_native_video_evaluation.sh resume
bash scripts/run_v5_native_video_evaluation.sh merge

# 百舸续跑：显式指回原结果目录，并使用新任务名。
BAIGE_JOB_NAME=ei-songlinze-qwen35-test-20261207-v5-video-rank16-closedloop-retry2 \
BAIGE_EVAL_ACTION=resume \
BAIGE_EVAL_OUTPUT="$PWD/output/ei-songlinze-qwen35-test-20261207-v5-video-rank16-closedloop-retry1" \
  bash scripts/submit_baige_train.sh eval-v5-video-rank16
```

本地可设置 `EVAL_ADAPTER`、`EVAL_VIDEO_DATASET`、`EVAL_OUTPUT`、`EVAL_BUNDLE_DIR`、`EVAL_DEVICES` 和 `EVAL_MAX_NEW_TOKENS`。百舸支持 `BAIGE_EVAL_ADAPTER`、`BAIGE_EVAL_VIDEO_DATASET`、`BAIGE_EVAL_OUTPUT`、`BAIGE_EVAL_BUNDLE_DIR`，路径须为绝对路径。切换 checkpoint、代码或已固定输入需要使用新输出目录。评测启动器沿用共享 CUDA_HOME 修复，以兼容当前安装了 DeepSpeed 的环境。

2026-12-07 修复了原生视频入口缺少 FFmpeg 初始化及预检依赖已删除教师采样目录的问题。正式入口与本地评测入口的默认目录已同步为 `output/ei-songlinze-qwen35-test-20261207-v5-video-rank16-closedloop-retry1`，原失败目录及已完成结果保留。代码哈希已变化，不能直接对原失败计划执行 `resume`。本轮提交前预检及四卡提交预览可运行：

```bash
bash scripts/run_v5_native_video_evaluation.sh preflight
DRY_RUN=1 bash scripts/submit_baige_train.sh eval-v5-video-rank16
```

指标仍衡量与冻结 Astra 标签的一致性，无法定位、格式无效和依赖失败样本保留在分母中，动作描述与证据需要人工语义复核。

本地已通过全量 CPU 预检、提交命令预览和闭环回归测试。实际 Swift `transformers` 模式编码验证了 episode 2288060 的主窗口、恢复和最长验证计数片段：分别为 31 / 31 / 269 帧、7274 / 4579 / 36320 输入 tokens，时间组网格均为 `[T,32,32]`，每组 256 个视频 tokens，计数绝对时间戳为 90.4–357.0 秒。主窗口验证使用模拟的模型历史，不传当前参考答案。结果记录于 `tmp/v5_native_video_eval_encoding.json`。本地无 GPU，尚未执行模型生成或提交正式评测。
