# v7 全视频分类与错误证据联合训练

本轮将逐 L2 标注聚合为 episode 级目标。第一阶段一次输入整段视频的 2 FPS、四时刻三视角拼图，用新增分类头输出六项标签，用原语言头输出错误证据及计数复核段定位。第二阶段计数复核的数据、提示词、答案和自回归语言损失沿用 v5。初始准备范围为数据、代码、CPU 校验和提交预览；随后用户提交的首次 GPU 训练失败，排查与修复记录见文末。

当前默认使用 **r2 提示词修订版**：将遗留的 “Return independent object correctness, operated-object visibility, and SOP labels.” 改为 “Assess object correctness, operated-object visibility, and SOP compliance independently.”，避免要求语言头返回分类标签。只修改这一句；分类标签、assistant 目标、计数数据、采样与模型损失配置不变。原 r1 数据保留，r2 的图片绝对路径及 `episodes` 链接复用 r1 的冻结媒体，不能单独删除原媒体目录。修订来源和替换记录见 `prompt_revision.json`。

2026-12-10 新增**全视频 NA→0 标签修订版** `data/fine_label_v7_fullvideo_joint_20261210_na0/`，详见下节。已有训练、评测及默认入口仍固定 r2，以保留历史实验的输入和指标口径；新修订尚未训练。

## 全视频 NA→0 标签修订（2026-12-10）

全视频六项检查回答该类错误是否存在，因此先按原优先级聚合，再将结果 `not_applicable` 映射为 `0`。`unknown` 保留；不修改来源数据中的逐 L2 标签，也不改变 v6 的窗口聚合规则。不存在适用操作不直接构成这些错误，所需操作未开始由漏步骤独立判断。

本次从冻结 r2 创建独立目录，训练集 80/2300 条 episode 的 89 个标签、验证集 10/256 条 episode 的 13 个标签发生映射。命名标签、分类编码、混合训练清单、四卡补齐、显存探测样本及溯源记录同步更新，Prompt 的全视频标签定义同步修订。错误证据、计数输入与答案、媒体、划分、`unknown` 和其余标签保留。分类头保持原 23 维及编码，本次仅调整标签；新数据不再使用 `not_applicable` 类作监督目标。

新数据已通过 2556 条 episode 的原始标签重聚合与逐条差异审计、114024 张图片的 SHA256/尺寸核验及 4506 条样本的实际 Swift CPU 编码，状态为 `ready`，最大序列为 116035 tokens，无超限。数据迁移、窗口聚合和旧版评测兼容性共 18 项测试通过；原 L2 来源哈希、计数文件及旧 r2 冻结合约核验通过。审计记录见 `tmp/ei-songlinze-qwen35-test-20261210-v7-na0/revision_audit.json`。

```bash
# 已生成；禁止覆盖现有冻结目录。复建时为 --dataset 指定另一独立目录。
.venv/bin/python scripts/fullvideo_joint_dataset.py revise-episode-labels \
  --parent data/fine_label_v7_fullvideo_joint_20261209_r2 \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_na0
.venv/bin/python scripts/fullvideo_joint_dataset.py validate \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_na0 --encoding-workers 4
.venv/bin/python scripts/fullvideo_joint_dataset.py check \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_na0
```

从原始 v5 数据新建全视频计划时，可使用 `plan --episode-na-zero --dataset <新目录>`。Python 聚合接口为 `aggregate_episode(..., not_applicable_to_zero=True)`；不传该参数时保留旧规则，确保历史评测可复现。新修订记录见数据目录的 `episode_label_revision.json`。后续训练需显式指定此数据目录及独立任务名、checkpoint 目录；评测使用对应的全视频映射规则和独立产物目录，不覆盖历史结果。

## 人工标签覆盖全视频 unknown（2026-12-10）

在 NA→0 修订上新增独立目录 `data/fine_label_v7_fullvideo_joint_20261210_na0_human/`。人工标签使用 v5 冻结来源的 `bench_selected.json`，包含全部 2556 条 episode 的物体、可见性和 SOP 三项人工 pass/fail，已与整合来源清单核对。不使用与训练集无重叠的 40 条 benchmark 标签替代本批人工标签。

仅覆盖全视频聚合后的 `unknown`：物体与可见性按对应人工标签映射为 pass→0、fail→1；人工 SOP 为 pass 时，错序、执行错误、额外动作和遗漏中的 unknown 可置 0。人工 SOP 为 fail 不指明错误子类型，也可能仅为计数异常，因此不将其同时广播为四项错误。

本轮覆盖 453 个标签，训练/验证分别为 407/46 个，涉及 324 条 episode；其中 448 个置 0，5 个置 1。剩余 289 个 unknown 为人工 SOP fail 下的未决子项：错序 39、执行错误 200、额外动作 16、遗漏 34，待有细分人工标签或原因后再处理。已确定的 0/1、L2 细标签、计数样本及原始语言证据保留。

5 个新增物体错误正类（1179680、2070627、2305153、2305157、2363475）只有人工 episode 标签，缺少对应的局部 expected/observed；本轮未编造理由，记录于 `human_label_revision.json` 的 `positive_labels_without_language_evidence`。这些分类标签的人工来源已固定，语言证据尚未补齐。

```bash
# 已生成；复建必须另选独立 --dataset，不能覆盖冻结目录。
.venv/bin/python scripts/revise_fullvideo_human_labels.py \
  --parent data/fine_label_v7_fullvideo_joint_20261210_na0 \
  --human-labels data/fine_label_v5_20261202_count_fps421/bench_selected.json \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_na0_human
.venv/bin/python scripts/fullvideo_joint_dataset.py check \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_na0_human
```

修订仅改变分类目标与对应元数据，全部 messages、图片路径和 assistant 答案与父版本相同，因此复用父版本已验证的媒体和 CPU token 预算（最大 116035），不声称重新编码或重新观看视频。数据内保存人工标签快照、SHA256、逐项覆盖清单 `human_unknown_overrides.jsonl` 与未决清单 `human_unknown_unresolved.jsonl`。尚未训练，现有训练与评测入口仍固定原 r2；后续使用新数据需独立任务名及对应评测真值。

本轮 3 项人工覆盖测试及 6 项原全视频数据回归测试通过。独立审计检查全部 2556 条 episode、各导出文件合计 11098 行，确认仅分类 unknown 发生约定修改，原 L2 来源哈希与计数文件保留，人工快照与整合来源一致。审计及训练输入快照保存在 `tmp/ei-songlinze-qwen35-test-20261210-v7-human-unknown/`。

## 按宽松口径处理 unknown（2026-12-10）

用户明确将滑块末端、按钮行程、衣物接触面、旋转角度等微细条件不能确认，以及采样/遮挡导致操作细节无法核实、无法辨认是否额外操作的 unknown 改为通过；仍限全视频聚合数据。新增独立目录 `data/fine_label_v7_fullvideo_joint_20261210_human_relaxed/`，父版本为上一节的人工覆盖版。

三路审阅逐项检查剩余 289 个 unknown 的完整相关动作描述与后续状态，252 项置 0：执行错误 185、错序 29、额外动作 16、遗漏 22。另按用户确认的“仅原本 unknown 的物体项”范围，将 NA→0 基线中原为物体 unknown、当前可见性为错误的 4 项（1179680、2305153、2305157、2363475）置为 0，覆盖其上一版仅有人工作出总项判错的分类目标；其他有明确物体错误证据的正类保留。

本轮共改动 256 个分类标签（训练 235、验证 21），涉及 200 条 episode。剩余 37 个 unknown，分布于 23 条训练视频：执行错误 15、错序 10、遗漏 12，额外动作 unknown 已清零，验证集六项均无 unknown。剩余项主要是整个步骤是否开始、两个独立开合阶段及全局顺序无法对齐，不仅是末端/角度等细节问题。当前清单为 `remaining_unknown.jsonl`；继承的 `human_unknown_unresolved.jsonl` 只表示上一轮人工覆盖后的历史未决项。

原始响应也已核对：本次对应的 410 个原始非末窗 unknown 检查记录，单独理由均为空；这些项依据 `observed_actions` 中的解释审阅，遗漏项使用其直接 `final_omission.reason`。逐项决策、依据和上下文分别冻结为 `relaxed_unknown_decisions.jsonl`、`relaxed_label_overrides.jsonl`、`unknown_review_context.jsonl`。本轮未重新观看视频或调用标注模型。

人工 `target_object_label=fail` 只提供整段物体异常判断，不提供局部错误原因。因此仍有 `2070627` 保留人工物体错误 1，但没有相应 expected/observed；其余 4 个原本缺理由的人工物体正类已按上述可见性规则置 0。当前 `evidence_supervision_complete=false`，这一条不应被当成原因齐全的联合监督样本；本轮不补造理由，也未修改训练损失。

```bash
# 使用已冻结的审阅清单复建时必须指定新的目标目录。
.venv/bin/python scripts/revise_fullvideo_relaxed_unknowns.py \
  --parent data/fine_label_v7_fullvideo_joint_20261210_na0_human \
  --baseline data/fine_label_v7_fullvideo_joint_20261210_na0 \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_human_relaxed_rebuild \
  --decisions data/fine_label_v7_fullvideo_joint_20261210_human_relaxed/relaxed_unknown_decisions.jsonl \
  --review-context data/fine_label_v7_fullvideo_joint_20261210_human_relaxed/unknown_review_context.jsonl
.venv/bin/python scripts/fullvideo_joint_dataset.py check \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_human_relaxed
```

L2、已确定且有证据的异常、计数、messages、图片路径、assistant 原始理由均保留。因文字和媒体没有变化，复用父版本的已验证 token 预算（最大 116035），不重复声称重新编码。新修订尚未训练，现有默认训练及评测仍指向历史 r2。

宽松规则与原数据迁移共 12 项回归测试通过。全量差异审计确认 2556 条 episode 及全部导出目标满足本轮规则，原 L2 来源及原始教师归档哈希、计数、文字和媒体引用均保留。审计与输入快照保存于 `tmp/ei-songlinze-qwen35-test-20261210-v7-relaxed-unknown/`。

## 剩余 unknown 的原视频复核（2026-12-10）

用户要求对剩余 37 个 unknown 及缺原因的人工物体正类 `2070627` 查看原视频，能确认错误则补理由，人工正类没有明显错误则通过。三路 agent 分别审阅 8 条，共 24 条 episode、38 项目标。均查看完整时间范围的三视角概览，并在相关动作处加密至 2 FPS 或查看 854×480 原帧；实际查看 331 张拼图/原帧。使用原始三路 MP4 解码，没有重新调用标注模型。对起始已持物、无法区分独立开合阶段等仍无可靠依据的项保留 unknown，不把录像前可能完成的动作直接判遗漏。

新数据为 `data/fine_label_v7_fullvideo_joint_20261210_video_review/`，父版本为上一节宽松版。原 37 个 unknown 中 20 个置 0、2 个置 1，15 个保留，分布于 10 条训练视频：错序 5、执行错误 2、遗漏 8。人工物体正类 `2070627` 在原视频中未发现明确错误对象特征，按用户特别口径改 0；这不表示已严格辨认该织物的全部类别属性。新版本所有分类正类均有非空 expected/observed，`evidence_supervision_complete=true`，不再有只有人工总标签却缺少原因的正类。

新增错误及训练证据：

| Episode | 全视频标签 | 原视频依据 |
|---|---|---|
| 2366386 | final_omission=1 | 124.5–142.5 秒仅拿起、转动和放回整支荧光笔，粉帽一直附在同一笔端，至 148.23 秒末段未见拔帽或盖回；两项遗漏分别提供 expected/observed，subtask_index 为 null。未开始动作不重复标执行错误。 |
| 2305443 | wrong_execution=1 | 31.77–53.80 秒双手反复旋拧黑色主盖，松手时仍附在杯口，随后转去刷桌；按已开始但未完成处理，证据定位到 L2-5。不以螺纹细节或精确转角为依据，另保留无法分辨独立开合阶段的遗漏 unknown。 |

判错同步更新分类编码、`target_provenance.jsonl` 和 assistant 的 `error_evidence`，共新增三条错误证据；通过和仍未知的观察依据只存审阅记录，不作为语言错误证据。其余标签、L2、计数、视觉输入、Prompt 和数据划分保留；验证文件与父版本完全一致。

`video_reviews.jsonl` 保存逐项裁决、理由、查看路径及时间范围，`video_review_evidence.jsonl` 区分 error 与 supporting_observation；`remaining_unknown.jsonl` 和 `video_review_remaining_unknown.jsonl` 均为当前 15 项，原 37 项另存 `pre_video_review_remaining_unknown.jsonl`。331 张已查看图片复制冻结于 `video_review_media/`，由 `video_review_media_manifest.json` 保存 SHA256；72 个原始视频的 SHA256 固定在 `video_review_source_videos.jsonl`。

三路 agent 随后对关键短段补充 4–8 FPS 及原尺寸帧复核，累计实际查看 427 张图片，38 项裁决均未改变。补充记录、采样区间和新增图片独立保存在 `output/ei-songlinze-qwen35-test-20261210-v7-video-review-dense/`，其中 `dense_video_reviews.jsonl` 为完整的最终审阅记录，`audit.json` 记录与冻结数据无标签差异；未覆盖已冻结数据。较高采样率仍无法恢复录制开始前的动作或所有视角均被遮挡的关键阶段，因此 15 项继续保留 unknown。

```bash
# 已生成；复建时使用独立目标目录，不覆盖冻结数据。
.venv/bin/python scripts/revise_fullvideo_video_reviews.py \
  --parent data/fine_label_v7_fullvideo_joint_20261210_human_relaxed \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_video_review_rebuild \
  --reviews data/fine_label_v7_fullvideo_joint_20261210_video_review/video_reviews.jsonl \
  --source-videos data/fine_label_v7_fullvideo_joint_20261210_video_review/video_review_source_videos.jsonl
.venv/bin/python scripts/fullvideo_joint_dataset.py check \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_video_review
```

新增错误理由的两个训练样本完成实际 Swift CPU 编码：2305443 为 30857 tokens，2366386 为 44833；其他文字未变的样本复用已验证预算，最大仍为 116035，无超限。独立审计核对全部 2556 条 episode、20716 行导出内容、视频哈希、冻结图片与正类证据一致性，相关 15 项回归测试通过。审计和输入快照位于 `tmp/ei-songlinze-qwen35-test-20261210-v7-video-review/`。新修订尚未训练，既有模型、评测及默认入口仍固定历史 r2。

## 用户阅片裁决与全版本训练排除（2026-12-10）

用户查看原视频后，进一步裁决如下。新版本为 `data/fine_label_v7_fullvideo_joint_20261210_user_review/`，父版本为上一节 `video_review`；本轮根据用户明确判断修改全视频聚合标签，不回写来源 L2。

| Episode | 最终裁决 |
|---|---|
| 2282792 | 包裹/调整算通过，遗漏置 0。 |
| 2321670、2324153 | SOP 分别为“拿起瓶子，拧开瓶盖。”和“拿起眼镜，把它挂到钥匙收纳架上。”；起始拿起未录到，从所有版本的有效训练输入排除。 |
| 2273739 | 两种白棉材质不再细分核实，顺序置 0。 |
| 2278921 | 钱包顺序、遗漏均置 0。 |
| 2305443 | 取盖未完成的执行错误 1 保留；用户确认没有取下，也没有独立旋回操作，遗漏置 1，并补旋回步骤 expected/observed。 |
| 2333450 | 两盒各开盖、扣回一次，遗漏置 0；用户确认先餐具图案盒、后方盒，顺序置 1，补逆序证据。 |
| 2177556 | 用户确认音量轮漏操作，遗漏置 1，补对应 SOP 子句和观察依据。 |
| 2171465 | 壶盖动作不可见，object_visible=1，其余五项均置 0；同时撤销原 extra_action=1 及其语言错误证据。 |
| 2144971 | 用户确认只转动密码轮，按执行错误置 1，补锁端拔出、插回未完成的理由；用户明确顺序置 0。 |

`2333450` 的原 SOP 是“取下方形保鲜盒的盖子。盖好方形保鲜盒的盖子。取下餐具图案保鲜盒的盖子。盖好餐具图案保鲜盒的盖子。”；`2144971` 的原 SOP 是“从密码锁锁孔中拔出锁端。将锁端插回密码锁锁孔。将最靠近锁孔的密码轮向前拨一格，锁住锁端。旋好水瓶盖。”。裁决保留在 `user_video_adjudications.json`，明确区分用户裁决与上一轮 agent 的不确定观察；不将用户确认伪装成额外模型标注。

原 15 个 unknown 中，9 项改 0、4 项改 1，其余两项随 episode 排除；另撤销 1 个已有额外动作正类。新版训练为 2298 条 episode / 4024 条样本，四卡导出也是 4024 行；验证 256 条 episode / 480 条样本，文件与父版本完全一致。六项 unknown 均为 0，正类原因齐全。`remaining_unknown.jsonl` 和 `video_review_remaining_unknown.jsonl` 为空，上一轮 15 项清单另存 `pre_user_video_remaining_unknown.jsonl`。新版本的训练样本、manifest、episode ID、token 预算及媒体计划均排除两条视频；原媒体和 L2 标注来源未修改。

全版本排除通过 `data/training_exclusions.json` 和 `scripts/training_exclusions.py` 实施。已冻结的旧版 `train*.jsonl` 保留作历史来源，每版另生成 `training_inputs/<内容标识>/` 下的有效训练导出；两个训练启动器均在协议校验后、传给 Swift 前强制过滤，并在正式任务中保存最终训练文件、排除名单、匹配索引和脚本快照。v5/v6 的哈希图片通过 manifest 逐行对齐定位，原生视频通过 `.clip.json` 的 episode ID 定位，所有窗口、计数样本和填充副本均按同一名单过滤；验证数据不参与过滤。新增或修改训练数据后必须重建匹配索引，旧索引不匹配时会停止启动，避免排除规则静默失效。

v6 的冻结合约还包含 `train.sh` 的源码哈希。为接入同一排除规则，启动器生成 `training_protocols/<内容标识>/` 独立合约版本：所有数据、Prompt、验证文件及其他源码仍须匹配旧版哈希；仅允许训练脚本新增三段明确的排除集成代码，去掉这三段后必须逐字节恢复原脚本。原合约不修改，新的合约及实际过滤输入随任务固定。v5 拼图、v5 原生视频、v6 和 v7 的实际 `DRY_RUN=1` 命令均已核对，Swift 的 `--dataset` 指向过滤后的文件。

```bash
# 当前修订已生成；复建需使用新的目标目录。
.venv/bin/python scripts/revise_fullvideo_adjudications.py \
  --parent data/fine_label_v7_fullvideo_joint_20261210_video_review \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_user_review_rebuild \
  --adjudications data/fine_label_v7_fullvideo_joint_20261210_user_review/user_video_adjudications.json
# 新数据导出完成后，更新全版本训练排除匹配索引及有效输入。
.venv/bin/python scripts/training_exclusions.py --build-index --materialize-all \
  --report tmp/training_exclusion_inputs.json
.venv/bin/python scripts/fullvideo_joint_dataset.py check \
  --dataset data/fine_label_v7_fullvideo_joint_20261210_user_review
```

5 个变更答案实际完成 Swift CPU 编码：2144971 为 6516 tokens，2171465 为 15831，2177556 为 19727，2305443 为 30922，2333450 为 19293；全量最大仍为 116035。20 项相关回归测试通过。全版本共检查 52 份有效训练/探测输入，其中 28 份排除了目标样本，独立核验 159596 行有效导出及 7478 个原生视频描述文件，均未混入这两条 episode。本轮尚未训练，旧 checkpoint 和评测结论保留；默认训练数据版本仍固定历史 r2，但所有版本经公共启动器训练时均执行排除名单。全版本导出清单与独立审计在 `output/ei-songlinze-qwen35-test-20261210-v7-user-review/`。

## 输入、标签与文本

- 数据目录：`data/fine_label_v7_fullvideo_joint_20261209_r2/`；冻结来源为 `data/fine_label_v5_20261202_count_fps421/`。保留原 train/val episode 划分。
- 每 0.5 秒采样一次。每张拼图四列时间点，每列按 HEAD、LEFT、RIGHT 纵向排列；每个视角 320×180，保留独立首尾帧和时间标记。
- 输入包含 SOP、全 episode 的 L2 时间边界、计数动作要求及全视频拼图。没有教师动作历史，不监督 `observed_actions`。
- 分类目标放在样本顶层 `classification_labels`，不序列化到提示词或 assistant 文本中。以下偏移均为左闭右开。

| 检查项 | logit 范围 | 类别顺序 |
|---|---|---|
| `object_error` | `[0,4)` | `0, 1, unknown, not_applicable` |
| `object_visible` | `[4,8)` | 同上；`1` 表示不可见错误 |
| `wrong_order` | `[8,12)` | 同上 |
| `wrong_execution` | `[12,16)` | 同上 |
| `extra_action` | `[16,20)` | 同上 |
| `final_omission` | `[20,23)` | `0, 1, unknown` |

前五项聚合优先级与 v6 一致：`1 > unknown > 0 > not_applicable`。仅当没有错误、没有未知且至少有一个适用正常判断时，episode 才聚合为 0。遗漏使用原末窗口的整体标注。20 条历史 `unfinished_actions` 回填到 `wrong_execution=1`。

保留所有判错项的原始 `expected` / `observed`，以及来源 `subtask_index`，不改写或生成新证据。漏步骤原标注采用 `sop_step -> expected`、`reason -> observed`，因为未发生的动作没有所在 L2，索引设为 `null`。历史未完成动作保留原执行 L2。`count_locations` 按 `action_id` 合并、去重并排序全部执行 L2；不将第二阶段计数结果混入第一阶段标签。

语言目标示例：

```json
{
  "error_evidence": {
    "object_error": [
      {"subtask_index": 7, "expected": "Use the fan casing.", "observed": "The operator wiped a different appliance."}
    ]
  },
  "count_locations": [{"action_id": "C1", "subtask_indexes": [6, 7]}]
}
```

示例只说明格式。无判错项时 `error_evidence={}`，仍监督计数段定位及 JSON 结构。未知状态不伪造错误证据。

## 模型与损失

保留 Qwen3.5-4B 的视觉编码器、语言主干和原语言输出头，新增 `Linear(2560,23,bias=True)`，共 58,903 个参数。23 维切成 `[4,4,4,4,4,3]`，分别计算交叉熵；不是对 23 个类别做一个 softmax。

分类头读取 **assistant 正文之前最后一个 token** 的主干隐藏状态。该状态已读取整个视觉前缀，但无法读取教师错误原因。训练和推理使用相同前缀；不需要新增特殊 token，也不启用全部层的 hidden-state 输出。

默认损失权重：

```text
全视频样本：mean(六项 CE) + 0.2 × 原语言 CE
计数复核样本：原语言 CE
```

0.2 是本轮用于优先监督分类的初始实验配置，并非已验证的最优权重。六项等权，不额外加类别权重。原语言损失沿用 Swift 的 token 归一化；分类损失按实际梯度累积 microbatch 数归一化，避免累积步数使分类权重翻倍。计数样本的六个分类目标全部为 `-100`，分类梯度为零，语言损失系数仍为 1。

LoRA 训练语言主干，rank16 / alpha64；冻结 ViT 和 aligner。`quality_head` 通过 `modules_to_save` 全参数训练并随 adapter 保存。加载时必须先加载本轮插件，再创建基础模型和加载 adapter；仅加载旧版基础模型会丢失新增结构。每个 checkpoint 另保存 `joint_head_config.json`，包含类别顺序、池化位置和损失权重。

语言证据和分类共享主干，但语言生成不以标准分类标签作为额外输入。两路输出可能不一致，后续评测应单独报告分类指标及“分类与证据不一致”情况，不能用原因文本覆盖分类结果。

推理分类可调用 `fullvideo_joint_model.classify_prefix(model, inputs)`：模型设为 eval，输入为不含 assistant 答案、已放到模型设备上的推理 batch。该函数返回六组标签与概率。错误证据和第二阶段计数仍用普通语言生成；不要把训练用的绝对 `quality_positions` 传给逐 token 缓存生成。本轮未准备完整闭环 GPU 评测作业。

## 数据规模与配置

| 项目 | train | val |
|---|---:|---:|
| 全视频 episode | 2300 | 256 |
| 保留的计数复核样本 | 1726 | 224 |
| 混合样本 | 4026 | 480 |

`train_4gpu.jsonl` 额外复制前两条 episode，补齐到 4028 行，沿用四卡数据对齐方式。主阶段从多个窗口缩成一次请求，因此两阶段的样本占比会改变；计数样本本身及每轮原始数量保持不变。

训练从原始 `Qwen3.5-4B` 开始，使用四张 A800 80GB、BF16、每卡 batch 1、梯度累积 4、有效 batch 16、3 epochs、学习率 1e-4、cosine、warmup 0.05、AdamW、weight decay 0.1、梯度裁剪 1.0、seed 42。每 100 步验证，每轮保存，保留 3 个 checkpoint。不做 packing，序列上限 131072，图片上限 512 token，冻结视觉编码按 16384 patches 分块。

正式任务：`ei-songlinze-qwen35-sft-20261209-v7-full2fps-joint23-r2`。

正式 checkpoint 位于 `QWEN_CHECKPOINT_ROOT/<任务名>/`，不能写入仓库 output。独立显存探测任务为 `ei-songlinze-qwen35-test-20261209-v7-full2fps-j23-r2-memory`，输出位于仓库 output，同一最长 episode 在四卡上运行两次优化器更新，不保存 checkpoint。旧 v6 probe 成功不代表新增结构已通过 GPU 验证。

## 准备与校验入口

```bash
# 从原已校验版本生成 r2（已完成，不要重复执行）：
# .venv/bin/python scripts/fullvideo_joint_dataset.py revise-prompt --parent data/fine_label_v7_fullvideo_joint_20261209
# 从零构建新目录时才使用 plan/render；中断后使用 render 继续，不覆盖既有计划。
.venv/bin/python scripts/fullvideo_joint_dataset.py plan
.venv/bin/python scripts/fullvideo_joint_dataset.py render --workers 32
.venv/bin/python scripts/fullvideo_joint_dataset.py validate
bash scripts/run_v7_experiment.sh preflight
.venv/bin/python -m unittest discover -s tests -p 'test_fullvideo_joint*.py' -v

# 只生成提交预览，不调用 GPU 提交接口。
DRY_RUN=1 bash scripts/run_v7_experiment.sh train
DRY_RUN=1 bash scripts/submit_baige_train.sh probe-v7
DRY_RUN=1 bash scripts/submit_baige_train.sh train-v7
```

`check` 拒绝仅生成计划、尚未完成渲染或全量 CPU 编码校验的数据。数据快照包含来源 hash、标签与媒体计划 hash、逐 episode 聚合依据、图片 hash、token 长度及计数原样核验。训练入口保存数据摘要和源码快照。复用运行目录或改变配置须另立任务名。

CPU 模型测试覆盖六组 CE、计数屏蔽、答案变化不影响分类前缀、分类梯度回传至 LoRA、分类头保存恢复及真实 Swift trainer 的联合损失。小模型 CPU 测试不代表 4B 模型的 GPU 显存、速度或效果。CPU trainer 测试禁用无关的可选 DeepSpeed 发现，因为本轮 LoRA 不使用 DeepSpeed，而沙箱无法读取其发现流程所需的宿主进程信息。

v7 使用专用 `train_v7.sh`，由既有训练入口派生；公共 `train.sh` 与 v6 已冻结 SHA256 完全一致，避免新增插件破坏旧实验的合约检查。云提交仍统一经过 `submit_baige_train.sh`。

## 本轮准备结果（2026-12-09）

全量数据状态为 `ready`：2556 个 episode，共 114024 张图，约 27GB。图片 SHA256 与尺寸核验通过，4506 个原始混合样本全部完成实际 Swift 模板 CPU 编码，没有截断。最大序列长度：训练全视频 116027、验证全视频 104154、训练计数 30088、验证计数 33730，均低于 131072。

最长训练 episode 为 2370918，398.63 秒，202 张图片。分类位置为第 115844 个零基 token；训练和推理前缀均为 115845 token，逐 token 相等。新分类头不会读到教师错误证据。

初始准备时数据测试 4 项及模型测试 4 项通过。真实 Swift CPU trainer 完成一次包含全视频/计数两种 microbatch 的优化器更新；计数损失与原 Swift 实现相等，分类梯度累积缩放符合配置。使用小型随机模型，未加载生产 4B 权重。当时仅生成四卡训练与 probe 提交预览；后续 GPU 训练状态见下文。

本轮预检与提交预览保存在 `tmp/v7-fullvideo-joint23-r2/`。最终数据状态和全量 token 上限以数据目录的 `validation_report.json` 为准。

## 首次训练失败与修复（2026-12-09）

云作业 `job-zly8eop4t3ze`，任务名 `ei-songlinze-qwen35-sft-20261209-v7-full2fps-joint23-r2`，在 `0/756` 步失败。四个 rank 均报：

```text
TypeError: Qwen3_5CausalLMOutputWithPast.__init__() got an unexpected keyword argument 'classification_logits'
```

日志来源为 `tmp/v7-failed.json`。插件在原 Qwen 输出对象中动态增加了 `classification_logits` 键，但没有在输出 dataclass 中声明该字段。DDP 在 `_post_forward` 中展开、重组输出，Transformers 调用原输出类型的构造函数，因不接受该字段而失败。原单进程 CPU 测试未覆盖 DDP 的输出重组路径。此次日志没有 OOM，且尚未完成第一次优化器更新；`last_model_checkpoint` 和 `best_model_checkpoint` 均为 `None`，不能从该任务续训。基础模型加载时 `quality_head` 的 MISSING 提示是新分类头初始化，不是此次失败原因。

修复在 `fullvideo_joint_plugin.py` 中增加继承原 Qwen 输出类型的 `Qwen3_5JointOutputWithPast`，正式声明 `classification_logits` 并使用该类型返回。分类结构、损失权重、数据及计数复核均不变，无需重建数据。

修复后 5 项 CPU 模型测试通过。新增回归先使用 PyTorch DDP 实际的 flatten/unflatten 函数复现旧实现报错，再验证新输出能够重组、经过 Accelerate 的 BF16→FP32 转换，并将联合损失梯度回传到分类头和主干。该测试覆盖本次失败路径，尚不代表四卡 GPU 完整训练已验证。

排查日志、模型测试结果和重试提交预览保存在 `tmp/v7-failure-audit/`。原任务目录保留，重试使用独立名称及 checkpoint 目录：

```bash
# 提交预览已验证；实际提交时去掉 DRY_RUN=1。
DRY_RUN=1 BAIGE_JOB_NAME=ei-songlinze-qwen35-sft-20261209-v7-full2fps-joint23-r2-retry1 \
  bash scripts/submit_baige_train.sh train-v7
```

本次排查未提交 GPU 重试。


## 成功训练结果（2026-12-10）

`ei-songlinze-qwen35-sft-20261209-v7-full2fps-joint23-r2-retry1` 已成功完成 3 epochs / 756 steps，耗时 8 小时 35 分 9 秒。三轮权重分别为 `v0-20261209-134429/checkpoint-{252,504,756}`，均保留。日志、train.completed 和 checkpoint 状态一致，所统计指标均为有限值。

| 训练指标（每轮 252 个 step 日志的算术平均） | 第 1 轮 | 第 2 轮 | 第 3 轮 |
|---|---:|---:|---:|
| 联合总 loss | 0.9269 | 0.6356 | 0.4889 |
| 六项分类 CE | 0.6419 | 0.4228 | 0.2661 |
| 错误证据语言 loss（训练日志尺度） | 0.1986 | 0.1666 | 0.1582 |
| 计数语言 loss（训练日志尺度） | 0.2822 | 0.1898 | 0.1573 |
| Teacher-forced token accuracy | 75.69% | 79.88% | 81.50% |

训练 loss 持续下降；第三轮训练分类 CE 从 0.4228 降到 0.2661，但验证分类 CE 在 step 500 之后回升，显示分类部分出现过拟合迹象。验证语言损失仍缓慢改善。

| 验证指标 | step 100 | step 500（总 loss 最低） | step 756（最终） |
|---|---:|---:|---:|
| 联合总 loss | 0.8271 | 0.6528 | 0.6821 |
| 分类 CE | 0.6542 | 0.4963 | 0.5560 |
| 错误证据语言 loss | 0.8436 | 0.7412 | 0.7342 |
| 计数语言 loss | 0.8319 | 0.6622 | 0.6583 |
| Teacher-forced token accuracy | 76.06% | 78.87% | 79.06% |

step 500 未保存权重，不能将其指标标为 checkpoint-504 的实测验证结果。最终总 loss 比最低值高约 4.49%，分类 CE 高约 12.03%。v7 总 loss 混合了分类 CE、0.2 倍证据语言损失和计数语言损失，不能与 v6 的纯语言 loss 直接作数值比较。训练 LM 分项日志还包含梯度累积组内 token 归一化，不能直接拿其绝对值与验证 LM loss 比较；表中的轮均值只用于同一日志口径的趋势描述。

| 分类项 | 最终验证准确率 | 全部预测正常的准确率 |
|---|---:|---:|
| 物体正确性 | 82.42% | 82.03% |
| 物体可见性 | 87.11% | 87.50% |
| 步骤顺序 | 84.38% | 85.16% |
| 执行方式 | 72.27% | 73.44% |
| 额外动作 | 85.94% | 86.72% |
| 漏步骤 | 87.50% | 86.33% |

多数项接近多数类基线；高准确率本身不能证明模型能检出异常，也不能据此断言模型全预测正常。日志未提供分类混淆矩阵或错误类 recall，需要正式推理评测确认。额外动作在 step 100–500 的准确率恒为 86.72%，也是需要检查的信号。

四卡峰值 allocated 为 66.68 / 68.73 / 62.68 / 59.52 GiB；峰值 reserved 为 70.56 / 72.18 / 66.40 / 62.51 GiB。学习率峰值 1e-4，最终降为 0。显存峰值来自各 rank 的 gpu_memory 日志，不只引用 rank 0。

可复现分析：`.venv/bin/python scripts/analyze_v7_training.py`。完整指标在 `output/v7_training_analysis_20261210/{summary.json,train_steps.csv,validation.csv}`，曲线为 [PNG](../output/v7_training_analysis_20261210/training_curves.png) / [SVG](../output/v7_training_analysis_20261210/training_curves.svg)。

下一步使用与 v6 相同的 256 个验证 episode，评测最终 checkpoint-756；协议、差异及提交命令见 [v7 验证集评测说明](evaluation_v7_fullvideo_joint23.md)。
