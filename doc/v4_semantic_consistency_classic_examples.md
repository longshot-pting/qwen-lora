# v4 与 Astra 语义一致性：经典案例原文对照

整理日期：2026-12-01。模型为最终 checkpoint-591；来自已完成的完整 episode 闭环验证。

共14例：6类主要问题各2例，另选2个较好案例，分别覆盖主窗口和计数复核。

**原文范围：**每例给出该 episode 的完整原始 SOP，以及指定主窗口或单动作计数调用的完整标注。Astra 取自本轮评测采用的冻结参考标注；Qwen 取自实际调用保存的 raw。只调整 JSON 的换行与缩进，字符串逐字保留，不翻译、不删字段；Qwen 原始输出中的空 `<think>` 前缀也保留。

**判读边界：**“问题”主要指双方输出的语义分歧或模型内部自相矛盾；Astra 不作为无误真值。“较好”指与参考语义相容且解释自洽。这里没有对14例逐视频重新裁定真实对错。

**阅读索引**

- [例01：擦拭对象从油刷柄变成冰淇淋勺柄，并提前进入包裹](#case-01) — episode `2408780`，row `44`。
- [例02：同为全零标签，包梳子被描述成包漏斗](#case-02) — episode `2396078`，row `125`。
- [例03：动作清单已完成筷子包裹和拆包，最终遗漏却说从未开始](#case-03) — episode `2411027`，row `187`。
- [例04：动作正确对应琥珀玻璃碗，错物证据却要求熊猫钢碗](#case-04) — episode `2375655`，row `553`。
- [例05：Astra保留笔尖状态不确定，Qwen写成伸出和收回已完成](#case-05) — episode `2393498`，row `42`。
- [例06：Astra无法区分一次持续接触与两次按放，Qwen确定为2次通过](#case-06) — episode `2409753`，row `81`。
- [例07：桃子擦拭：Astra 25个往返，Qwen 3个往返](#case-07) — episode `2397645`，row `349`。
- [例08：翻动胎菊：Astra 11下，Qwen 3下](#case-08) — episode `2376161`，row `491`。
- [例09：量勺均为3次，但一个引用45–53秒，一个引用21–31秒](#case-09) — episode `2395251`，row `245`。
- [例10：同为3次，Astra 已撤布时 Qwen 仍在数后续周期](#case-10) — episode `2395250`，row `249`。
- [例11：擦杯内壁的可见性理由包含“超过一半杯内底部”](#case-11) — episode `2399798`，row `16`。
- [例12：碗内操作同时出现旧面积阈值与完成状态分歧](#case-12) — episode `2375661`，row `527`。
- [例13：主窗口：与Astra一致识别“擦汤锅而非八角餐盘”的错物情况](#case-13) — episode `2310358`，row `822`。
- [例14：计数复核：翻拌燕麦4下，正确解释“下”不是往返](#case-14) — episode `2402140`，row `443`。

以下“读法”是复核说明；标注代码块均为完整来源内容，只做显示缩进。

## 问题一：标签相同，动作对象或阶段已经漂移

<a id="case-01"></a>

### 例01：擦拭对象从油刷柄变成冰淇淋勺柄，并提前进入包裹

**Episode：**`2408780`；**评测行：**`44`；**调用：**主窗口 `1`。

**窗口范围：**0.00–67.10秒；核心子任务：`[1, 2, 3]`。

**读法：**两套输出的五项标签相同，但 Astra 在这一窗口持续描述擦勺头后擦油刷柄；Qwen 在第2个子任务写成擦冰淇淋勺的手柄，第3个子任务已经包住油刷柄。尤其注意 Qwen 的 action 与 sop_step 的对象并不总是相符。这里比较的是双方描述，不据此直接裁定视频真值。

**Episode 原始 SOP**

```text
用蓝色擦手巾在冰淇淋勺的勺头内侧擦3个来回。用蓝色擦手巾在油刷的手柄擦3个来回。用展开的蓝色擦手巾包住油刷的手柄，刷头留在外面。从油刷的手柄上取下并展开包着它的蓝色擦手巾，露出油刷的手柄。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "subtask_checks": [
    {
      "subtask_index": 1,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 2,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 3,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": [
        1,
        2,
        3
      ]
    },
    {
      "action_id": "C2",
      "subtask_indexes": [
        3
      ]
    }
  ],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 1,
      "action": "将蓝色擦手巾贴入冰淇淋勺勺头内侧，开始往返擦拭。",
      "sop_step": "用蓝色擦手巾在冰淇淋勺的勺头内侧擦3个来回",
      "status": "in_progress"
    },
    {
      "subtask_index": 2,
      "action": "继续用蓝色擦手巾往返擦拭冰淇淋勺勺头内侧。",
      "sop_step": "用蓝色擦手巾在冰淇淋勺的勺头内侧擦3个来回",
      "status": "in_progress"
    },
    {
      "subtask_index": 3,
      "action": "结束勺头擦拭，将冰淇淋勺与蓝色擦手巾分开并放下；次数留待局部复核。",
      "sop_step": "用蓝色擦手巾在冰淇淋勺的勺头内侧擦3个来回",
      "status": "completed"
    },
    {
      "subtask_index": 3,
      "action": "握住黄色油刷刷头，用蓝色擦手巾沿手柄往返擦拭，约59秒结束并移开擦手巾；次数留待局部复核。",
      "sop_step": "用蓝色擦手巾在油刷的手柄擦3个来回",
      "status": "completed"
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "subtask_checks": [
    {
      "subtask_index": 1,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 2,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 3,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": [
        1
      ]
    },
    {
      "action_id": "C2",
      "subtask_indexes": [
        2,
        3
      ]
    }
  ],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 1,
      "action": "拿起冰淇淋勺，用蓝色擦手巾在勺头内侧往返擦拭。",
      "sop_step": "用蓝色擦手巾在冰淇淋勺的勺头内侧擦3个来回",
      "status": "completed"
    },
    {
      "subtask_index": 2,
      "action": "将擦手巾移到冰淇淋勺手柄处，沿手柄往返擦拭。",
      "sop_step": "用蓝色擦手巾在油刷的手柄擦3个来回",
      "status": "in_progress"
    },
    {
      "subtask_index": 3,
      "action": "结束手柄处的擦拭，将冰淇淋勺放回桌面。",
      "sop_step": "用蓝色擦手巾在油刷的手柄擦3个来回",
      "status": "completed"
    },
    {
      "subtask_index": 3,
      "action": "拿起黄色油刷，用展开的蓝色擦手巾包住手柄，刷头留在外面。",
      "sop_step": "用展开的蓝色擦手巾包住油刷的手柄，刷头留在外面",
      "status": "completed"
    }
  ]
}
```

<a id="case-02"></a>

### 例02：同为全零标签，包梳子被描述成包漏斗

**Episode：**`2396078`；**评测行：**`125`；**调用：**主窗口 `2`。

**窗口范围：**16.23–48.50秒；核心子任务：`[5, 6, 7, 8]`。

**读法：**本窗口在 Astra 标注中是包梳头、拆开并移走梳子，Qwen 则写成包漏斗和拆漏斗。两者对象和 SOP 阶段存在实质分歧，数字标签全部一致仍会掩盖 observed_actions 的差异。

**Episode 原始 SOP**

```text
用展开的浅蓝色上衣包住梳子的梳头，手柄留在外面。展开包在梳子的梳头上的浅蓝色上衣，露出梳子的梳头，并从物品上取下、摊开。用展开的浅蓝色上衣包住漏斗，将边角向中间折拢。展开包在漏斗上的浅蓝色上衣，露出漏斗，并从物品上取下、摊开。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "subtask_checks": [
    {
      "subtask_index": 5,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 6,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 7,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 8,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 5,
      "action": "右手将右侧衣料向中央折拢并压整，梳头被浅蓝色衣料包覆，粉色手柄仍露在外面。",
      "sop_step": "用展开的浅蓝色上衣包住梳子的梳头，手柄留在外面。",
      "status": "completed"
    },
    {
      "subtask_index": 6,
      "action": "右手提起覆盖梳头的右侧衣料，向右打开；随后左手开始提起另一侧覆盖衣料。",
      "sop_step": "展开包在梳子的梳头上的浅蓝色上衣，露出梳子的梳头，并从物品上取下、摊开。",
      "status": "in_progress"
    },
    {
      "subtask_index": 7,
      "action": "左手向左打开覆盖衣料，露出粉色梳头；随后抓住梳子准备移开。",
      "sop_step": "展开包在梳子的梳头上的浅蓝色上衣，露出梳子的梳头，并从物品上取下、摊开。",
      "status": "in_progress"
    },
    {
      "subtask_index": 8,
      "action": "左手将露出的梳子移到左侧桌面并放下，随后抓起上衣左侧衣料继续向外摊开。",
      "sop_step": "展开包在梳子的梳头上的浅蓝色上衣，露出梳子的梳头，并从物品上取下、摊开。",
      "status": "in_progress"
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "subtask_checks": [
    {
      "subtask_index": 5,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 6,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 7,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 8,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 5,
      "action": "Lifts the funnel onto the shirt and folds the shirt fabric around it.",
      "sop_step": "用展开的浅蓝色上衣包住漏斗，将边角向中间折拢。",
      "status": "in_progress"
    },
    {
      "subtask_index": 6,
      "action": "Folds the remaining shirt edges inward over the funnel.",
      "sop_step": "用展开的浅蓝色上衣包住漏斗，将边角向中间折拢。",
      "status": "completed"
    },
    {
      "subtask_index": 7,
      "action": "Opens the folded shirt fabric and exposes the funnel.",
      "sop_step": "展开包在漏斗上的浅蓝色上衣，露出漏斗，并从物品上取下、摊开。",
      "status": "in_progress"
    },
    {
      "subtask_index": 8,
      "action": "Pulls the shirt away from the funnel and spreads it on the table.",
      "sop_step": "展开包在漏斗上的浅蓝色上衣，露出漏斗，并从物品上取下、摊开。",
      "status": "completed"
    }
  ]
}
```

## 问题二：模型输出内部矛盾，或判断依据套用了错误 SOP 步骤

<a id="case-03"></a>

### 例03：动作清单已完成筷子包裹和拆包，最终遗漏却说从未开始

**Episode：**`2411027`；**评测行：**`187`；**调用：**主窗口 `2`。

**窗口范围：**48.63–86.13秒；核心子任务：`[4]`。

**读法：**Qwen 的 observed_actions 明确记录包住筷子及取下衣料，且均有 completed；同一输出的 final_omission 却称筷子相关步骤均未开始。这是同一回答内可直接核查的文字矛盾，不依赖把 Astra 当作真值。

**Episode 原始 SOP**

```text
用展开的灰色长袖上衣松包花纹小碗，将布边向中间折拢。展开松包在花纹小碗上的灰色长袖上衣，露出花纹小碗，并从物品上取下、摊开。用展开的灰色长袖上衣包住筷子的上半段，下半段留在外面。展开包在筷子的上半段上的灰色长袖上衣，露出筷子的上半段，并从物品上取下、摊开。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "subtask_checks": [
    {
      "subtask_index": 4,
      "object_error": {
        "label": 1,
        "evidence": [
          {
            "expected": "Use the gray long-sleeved top for wrapping and subsequently unwrapping the chopsticks.",
            "observed": "The same white printed garment is folded over the chopsticks and then opened and spread out."
          }
        ]
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 1,
        "evidence": [
          {
            "expected": "Wrap the upper handle half of the chopsticks and leave the lower tip half outside.",
            "observed": "The chopsticks are positioned with their striped handle ends extending left of the garment. The cloth is folded over their plain tip-side portion around 64–69 seconds, leaving the handle ends outside, before unwrapping begins."
          }
        ]
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [],
  "final_omission": {
    "label": 0,
    "reason": null,
    "missing_steps": [],
    "unfinished_actions": []
  },
  "observed_actions": [
    {
      "subtask_index": 4,
      "action": "Finishes smoothing the spread garment and releases it.",
      "sop_step": "展开松包在花纹小碗上的灰色长袖上衣，露出花纹小碗，并从物品上取下、摊开。",
      "status": "completed"
    },
    {
      "subtask_index": 4,
      "action": "Picks up and positions the chopsticks across the garment's left edge, with striped ends projecting left.",
      "sop_step": "用展开的灰色长袖上衣包住筷子的上半段，下半段留在外面。",
      "status": "completed"
    },
    {
      "subtask_index": 4,
      "action": "Lifts and folds the garment over the plain portion of the chopsticks, leaving the striped ends outside.",
      "sop_step": "用展开的灰色长袖上衣包住筷子的上半段，下半段留在外面。",
      "status": "completed"
    },
    {
      "subtask_index": 4,
      "action": "Opens the garment fold around the chopsticks and moves the exposed chopsticks back to the left side.",
      "sop_step": "展开包在筷子的上半段上的灰色长袖上衣，露出筷子的上半段，并从物品上取下、摊开。",
      "status": "in_progress"
    },
    {
      "subtask_index": 4,
      "action": "Pulls the remaining garment folds outward and smooths the top flat, finishing before the end pose.",
      "sop_step": "展开包在筷子的上半段上的灰色长袖上衣，露出筷子的上半段，并从物品上取下、摊开。",
      "status": "completed"
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "subtask_checks": [
    {
      "subtask_index": 4,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [],
  "final_omission": {
    "label": 1,
    "reason": "视频结束前只完成小碗的松包和展开；筷子相关包裹、包裹后露出筷子上半段及取下、摊开均未开始。",
    "missing_steps": [
      {
        "sop_step": "用展开的灰色长袖上衣包住筷子的上半段，下半段留在外面。",
        "reason": "展开小碗后，灰色上衣直接摊开，未见包裹筷子。"
      },
      {
        "sop_step": "展开包在筷子的上半段上的灰色长袖上衣，露出筷子的上半段，并从物品上取下、摊开。",
        "reason": "未见包裹筷子上半段的衣料，也未见展开该包裹、露出筷子上半段及取下衣料。"
      }
    ],
    "unfinished_actions": []
  },
  "observed_actions": [
    {
      "subtask_index": 4,
      "action": "将花纹小碗移到桌面左侧，摊开灰色上衣。",
      "sop_step": "用展开的灰色长袖上衣松包花纹小碗，将布边向中间折拢。",
      "status": "completed"
    },
    {
      "subtask_index": 4,
      "action": "拿起条纹筷子，将上半段放在展开的灰色上衣上，下半段留在外面。",
      "sop_step": "用展开的灰色长袖上衣包住筷子的上半段，下半段留在外面。",
      "status": "in_progress"
    },
    {
      "subtask_index": 4,
      "action": "提起灰色上衣的布边，将上半段筷子包在衣料内，下半段留在外面。",
      "sop_step": "用展开的灰色长袖上衣包住筷子的上半段，下半段留在外面。",
      "status": "completed"
    },
    {
      "subtask_index": 4,
      "action": "将包着筷子上半段的灰色上衣向外展开，露出条纹筷子的上半段。",
      "sop_step": "展开包在筷子的上半段上的灰色长袖上衣，露出筷子的上半段，并从物品上取下、摊开。",
      "status": "in_progress"
    },
    {
      "subtask_index": 4,
      "action": "将灰色上衣从筷子上半段取下，摊开在桌面后侧。",
      "sop_step": "展开包在筷子的上半段上的灰色长袖上衣，露出筷子的上半段，并从物品上取下、摊开。",
      "status": "completed"
    }
  ]
}
```

<a id="case-04"></a>

### 例04：动作正确对应琥珀玻璃碗，错物证据却要求熊猫钢碗

**Episode：**`2375655`；**评测行：**`553`；**调用：**主窗口 `3`。

**窗口范围：**28.97–46.63秒；核心子任务：`[9, 10, 11, 12]`。

**读法：**完整 SOP 的最后一步要求在琥珀色玻璃碗刮拢黑豆。Qwen 的动作描述和 sop_step 都对应这一步，但 object_error.expected 却要求使用熊猫图案钢碗，并据此给出错物正例。重点看同一子任务11的动作、SOP归因与 expected 如何错配。

**Episode 原始 SOP**

```text
用木勺在熊猫图案钢碗里向两侧翻动干黑豆2下，使颗粒散开。用硅胶刮刀将熊猫图案钢碗里的干黑豆刮拢成一小堆。用木勺在琥珀色玻璃碗里向两侧翻动干黑豆3下，使颗粒散开。用硅胶刮刀将琥珀色玻璃碗里的干黑豆刮拢成一小堆。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "subtask_checks": [
    {
      "subtask_index": 9,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 10,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 11,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 1,
        "evidence": [
          {
            "expected": "碗内刮豆过程中应能辨认黑豆和刮刀，并在至少一个同步视角中清楚看见超过一半的容器内部底面。",
            "observed": "绿色刮刀在琥珀色玻璃碗内反复刮动，局部黑豆可见；左腕视角贴近碗侧，碗壁、碗沿及刮刀限制内部底面视野，HEAD远景不能清楚辨认大半碗底，右腕视角被手套大幅遮挡且碗较远。三个视角均不足以在该操作的主要时段清楚呈现超过一半的内部底面。"
          }
        ]
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": "unknown"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 12,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": []
    },
    {
      "action_id": "C2",
      "subtask_indexes": []
    }
  ],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 9,
      "action": "左手将已抬离琥珀色玻璃碗的木勺移回桌面，随后放下并松手。",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 10,
      "action": "左手抓取桌上的绿色硅胶刮刀并抬起。",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 11,
      "action": "左手将绿色硅胶刮刀伸入琥珀色玻璃碗内反复刮动黑豆，末尾开始抬出；是否形成一小堆无法清楚确认。",
      "sop_step": "用硅胶刮刀将琥珀色玻璃碗里的干黑豆刮拢成一小堆",
      "status": "unclear"
    },
    {
      "subtask_index": 12,
      "action": "左手将刮刀移回桌面，放下并松手。",
      "sop_step": null,
      "status": "completed"
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "subtask_checks": [
    {
      "subtask_index": 9,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 10,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 11,
      "object_error": {
        "label": 1,
        "evidence": [
          {
            "expected": "Use the silicone spatula to gather dry black beans into a small pile in the panda-patterned steel bowl.",
            "observed": "The silicone spatula gathers beans in the amber glass bowl at the right. The steel bowl at the left remains separate and is not the operated container."
          }
        ]
      },
      "object_visible": {
        "label": 1,
        "evidence": [
          {
            "expected": "During gathering, the beans and spatula must be identifiable, and more than half of the interior bottom must remain visible in at least one synchronized view.",
            "observed": "The left-wrist view shows the spatula and some beans, but the near bowl wall and hand obscure most of the interior bottom. The head view is distant and oblique, and the right-wrist view shows the bowl from the side with its interior below the frame. None supplies the required interior-bottom visibility during the meaningful gathering operation."
          }
        ]
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": "unknown"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 12,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": []
    },
    {
      "action_id": "C2",
      "subtask_indexes": []
    }
  ],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 9,
      "action": "Withdraws the wooden spoon from the amber glass bowl and returns it to the tabletop.",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 10,
      "action": "Picks up the green silicone spatula from the tabletop.",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 11,
      "action": "Uses the silicone spatula to push beans together inside the amber glass bowl at the right; the final pile is unclear.",
      "sop_step": "用硅胶刮刀将琥珀色玻璃碗里的干黑豆刮拢成一小堆",
      "status": "unclear"
    },
    {
      "subtask_index": 12,
      "action": "Withdraws the silicone spatula from the amber glass bowl and returns it to the tabletop.",
      "sop_step": null,
      "status": "completed"
    }
  ]
}
```

## 问题三：参考保持不确定，Qwen 写成确定完成

<a id="case-05"></a>

### 例05：Astra保留笔尖状态不确定，Qwen写成伸出和收回已完成

**Episode：**`2393498`；**评测行：**`42`；**调用：**主窗口 `1`。

**窗口范围：**0.00–69.30秒；核心子任务：`[1, 2]`。

**读法：**Astra 描述笔杆可见，但尾钮及笔尖变化不足以区分伸出/收回，status 为 unclear，顺序和执行为 unknown。Qwen 则明确写反复按压、使笔尖伸出后收回，并标 completed。此例展示确定性和完成状态的分歧；没有完整视频重审，不能仅据双方文字断定哪方观察更准确。

**Episode 原始 SOP**

```text
按下黄色按动笔的尾钮，使笔尖伸出。按下黄色按动笔的尾钮，使笔尖收回。从短边卷起一张桌垫。展开卷起的桌垫。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "subtask_checks": [
    {
      "subtask_index": 1,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 1,
        "evidence": [
          {
            "expected": "During tail-button operation, the pen and specifically operated button must be identifiable in at least one synchronized view.",
            "observed": "The right thumb moves over the pen's tail while the glove and upper obstruction conceal the button in the right-wrist view. The HEAD view does not resolve the button behind the hand, and the left-wrist view does not show this interaction. The barrel remains visible, but the operated button cannot be identified."
          }
        ]
      },
      "wrong_order": {
        "label": "unknown"
      },
      "wrong_execution": {
        "label": "unknown"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 2,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 1,
      "action": "Picks up the yellow-and-blue retractable pen with the right hand and positions it for thumb operation.",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 1,
      "action": "Moves the right thumb down over the pen's tail and releases it; the concealed button and unresolved tip transition prevent distinguishing extension from retraction.",
      "sop_step": null,
      "status": "unclear"
    },
    {
      "subtask_index": 1,
      "action": "Lowers the pen back onto the right side of the tabletop.",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 2,
      "action": "Curls the near short edge of the honeycomb-patterned mat and progressively rolls it away with both hands, forming a roll by approximately 65.0s.",
      "sop_step": "从短边卷起一张桌垫。",
      "status": "completed"
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "subtask_checks": [
    {
      "subtask_index": 1,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 2,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 1,
      "action": "拿起黄色按动笔，反复按压尾钮，使笔尖伸出后收回。",
      "sop_step": "按下黄色按动笔的尾钮，使笔尖伸出。按下黄色按动笔的尾钮，使笔尖收回。",
      "status": "completed"
    },
    {
      "subtask_index": 2,
      "action": "将桌垫短边朝上卷起，逐步收拢成卷。",
      "sop_step": "从短边卷起一张桌垫。",
      "status": "in_progress"
    }
  ]
}
```

<a id="case-06"></a>

### 例06：Astra无法区分一次持续接触与两次按放，Qwen确定为2次通过

**Episode：**`2409753`；**评测行：**`81`；**调用：**计数复核 `C2`。

**参考计数区间：**108.30–122.13秒；**Qwen实际计数区间：**108.30–122.13秒；**SOP要求次数：**`2`。

**读法：**双方使用相同计数区间，但 Astra 无法区分一次持续接触和两次独立按放，返回 uncertain/null；Qwen 通过右手和插头运动推断两次并返回 pass。注意双方引用的代理对象、手别与确定性不同。

**Episode 原始 SOP**

```text
将红色围巾两端对齐对折，再对折一次，折成原长的四分之一。将折好的红色围巾完全展开。按下并松开插排的电源开关2次。用红色围巾在梳子的背面擦2个来回。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "counts": [
    {
      "action_id": "C2",
      "verdict": "uncertain",
      "observed_count": null,
      "evidence": "One cycle is a switch press followed by release. The left hand reaches the power strip around 113.24s and remains over it through 116.20s before moving to the comb at 117.19s. Neither the obscured switch nor the finger/wrist proxy clearly distinguishes two separate depress-and-release cycles from a single sustained contact."
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "counts": [
    {
      "action_id": "C2",
      "verdict": "pass",
      "observed_count": 2,
      "evidence": "One cycle is pressing the power switch and releasing it. Two complete press-release cycles are inferred from the right hand and plug motion relative to the strip at 112.25–115.22s and 115.22–119.17s. The switch is obscured; pickup and subsequent cloth handling are excluded."
    }
  ]
}
```

## 问题四：计数回到 SOP 要求次数，但周期划分与参考冲突

<a id="case-07"></a>

### 例07：桃子擦拭：Astra 25个往返，Qwen 3个往返

**Episode：**`2397645`；**评测行：**`349`；**调用：**计数复核 `C1`。

**参考计数区间：**2.50–43.43秒；**Qwen实际计数区间：**2.50–43.43秒；**SOP要求次数：**`3`。

**读法：**SOP 要求3个来回，双方实际取帧区间相同，也都声明按完整 A→B→A 计数。Astra 给出25个短周期，Qwen 则把长时段划成3个大周期并通过。这是周期尺度与次数的实质冲突，不能用“教师数单程、模型数往返”直接解释；真实次数仍需视频核查。

**Episode 原始 SOP**

```text
用米白色长袖上衣在桃子模型的外侧擦3个来回。用米白色长袖上衣在最大号量勺的勺头内侧擦2个来回。用展开的米白色长袖上衣包住最大号量勺的勺头，手柄留在外面。从最大号量勺的勺头上取下并展开包着它的米白色长袖上衣，露出最大号量勺的勺头。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "counts": [
    {
      "action_id": "C1",
      "verdict": "fail",
      "observed_count": 25,
      "evidence": "One cycle is an engaged cloth wipe A→B→A across the peach exterior. Inferred 25 complete cycles from the cloth-covered left hand moving relative to the right-held peach in synchronized wrist views, approximately 8.49–38.44s. Examples: 8.49→9.49→9.99s, 24.96→25.46→26.46s, and 37.44→37.94→38.44s. The final withdrawal at 38.94–39.94s is not another complete cycle; peach rotations alone are excluded."
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "counts": [
    {
      "action_id": "C1",
      "verdict": "pass",
      "observed_count": 3,
      "evidence": "One cycle is wiping the peach exterior from endpoint A to B and back to A while maintaining wiping contact. Three cycles are inferred from the cloth and left-wrist motion relative to the peach: approximately 6.49–14.48s (B around 10.49s), 14.48–22.47s (B around 18.47s), and 22.47–30.45s (B around 26.46s). The wrist views support the partly hidden returns. Initial positioning and subsequent withdrawal are excluded."
    }
  ]
}
```

<a id="case-08"></a>

### 例08：翻动胎菊：Astra 11下，Qwen 3下

**Episode：**`2376161`；**评测行：**`491`；**调用：**计数复核 `C1`。

**参考计数区间：**4.80–34.90秒；**Qwen实际计数区间：**4.80–44.23秒；**SOP要求次数：**`3`。

**读法：**SOP 要求3下。双方都说明单次翻动不要求往返，却分别给出11下和3下；Qwen 的第一段较长执行覆盖了 Astra 所列多个短划。模型的取帧区间更长，定位上下文并非完全一致，不能仅依据数值差直接裁定真实次数。

**Episode 原始 SOP**

```text
用硅胶刮刀在黑色碗底部向两侧轻轻翻动干胎菊3下，将干料拨散。用硅胶刮刀边缘将黑色碗里的干胎菊轻轻拢成一小堆。用勺子在不锈钢碗底部向两侧轻轻翻动干胎菊4下，将干料拨散。用勺背将不锈钢碗里的干胎菊轻轻拢成一小堆。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "counts": [
    {
      "action_id": "C1",
      "verdict": "fail",
      "observed_count": 11,
      "evidence": "One execution is a complete lateral scoop/turn through the dry flowers, followed by a reset or final withdrawal—not an out-and-back pair. Inferred from the engaged spatula handle and right-hand trajectory relative to the black bowl: three strokes approximately 10.7–12.2, 12.2–13.7, and 13.7–16.2s; eight more approximately 23.1–25.5, 25.5–27.0, 27.0–28.0, 28.0–29.5, 29.5–31.0, 31.0–32.4, 32.4–33.4, and 33.4–34.9s. Pickup and the intervening withdrawal/repositioning are excluded."
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "counts": [
    {
      "action_id": "C1",
      "verdict": "pass",
      "observed_count": 3,
      "evidence": "One execution is a complete lateral turning/spreading stroke through the dry material, followed by a reset or final withdrawal; an A→B→A round trip is not required. Three strokes are inferred at approximately 10.8–16.3s, 22.8–28.3s, and 30.8–36.3s. The right-wrist view shows the spatula blade and hand moving relative to the bowl rim and contents, with distinct engaged sweeps and separating resets. Pickup before 10.8s and withdrawal/repositioning after 36.3s are excluded."
    }
  ]
}
```

## 问题五：计数数值与判决相同，证据指向不同时间或动作阶段

<a id="case-09"></a>

### 例09：量勺均为3次，但一个引用45–53秒，一个引用21–31秒

**Episode：**`2395251`；**评测行：**`245`；**调用：**计数复核 `C2`。

**参考计数区间：**36.33–74.40秒；**Qwen实际计数区间：**18.67–44.33秒；**SOP要求次数：**`3`。

**读法：**双方均为3次、pass，但 Astra 的主要周期在45.7–52.7秒，Qwen 在20.66–30.63秒。两者计数取帧区间不同；Qwen 引用的时间在自身实际输入内，因此这里首先是定位与动作语义分歧，不能称它引用了未提供的时间。

**Episode 原始 SOP**

```text
用深绿枕套在方碟的内底擦3个来回。用深绿枕套在最大号量勺的勺头内侧擦3个来回。用展开的深绿枕套包住最大号量勺的勺头，手柄留在外面。从最大号量勺的勺头上取下并展开包着它的深绿枕套，露出最大号量勺的勺头。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "counts": [
    {
      "action_id": "C2",
      "verdict": "pass",
      "observed_count": 3,
      "evidence": "One cycle is an engaged wipe along the spoon-head interior from A to B and back to A. After cloth placement, the wiping wrist and cloth show three small excursions and returns relative to the held spoon: approximately 45.7–48.2s, 48.2–50.7s, and 50.7–52.7s, with opposite extents around 47.2–47.7s, 49.2–49.7s, and 51.7s. Count inferred from these synchronized proxies because the contact point is covered. Withdrawal after approximately 53.1s and later handling are excluded."
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "counts": [
    {
      "action_id": "C2",
      "verdict": "pass",
      "observed_count": 3,
      "evidence": "One cycle is wiping the spoon head’s inner surface with the deep-green pillowcase from endpoint A to endpoint B and back to A. Three complete cycles are inferred from the synchronized wrist and pillowcase motion relative to the spoon head: approximately 20.66–24.15s (B at 22.40–22.65s), 24.15–27.39s (B at 25.89–26.14s), and 27.39–30.63s (B at 29.13–29.38s). The spoon is repositioned at 30.88–32.37s; this is not another wiping cycle."
    }
  ]
}
```

<a id="case-10"></a>

### 例10：同为3次，Astra 已撤布时 Qwen 仍在数后续周期

**Episode：**`2395250`；**评测行：**`249`；**调用：**计数复核 `C2`。

**参考计数区间：**30.87–90.80秒；**Qwen实际计数区间：**30.87–90.80秒；**SOP要求次数：**`3`。

**读法：**双方取帧区间相同，且都返回3次、pass。Astra 称约49秒已释放，Qwen 却将第2、第3次持续到约64秒。这里不是数字错误，而是对同一时段属于执行、调整还是撤离的解释不相容。

**Episode 原始 SOP**

```text
用深绿枕套在方碟的内底擦3个来回。用深绿枕套在最大号量勺的勺头内侧擦3个来回。用展开的深绿枕套包住最大号量勺的勺头，手柄留在外面。从最大号量勺的勺头上取下并展开包着它的深绿枕套，露出最大号量勺的勺头。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "counts": [
    {
      "action_id": "C2",
      "verdict": "pass",
      "observed_count": 3,
      "evidence": "One cycle is wiping inside the largest measuring spoon’s bowl with the dark-green pillowcase from endpoint A to opposite endpoint B and back to A. Wrist views show approximately: 42.85–44.85s (B around 44.35s), 44.85–46.85s (B around 46.35s), and 46.85–48.85s (B around 48.35s). The cloth releases around 49.35–49.85s after the third return. Subsequent spoon and pillowcase handling does not constitute an additional or incomplete wiping cycle."
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "counts": [
    {
      "action_id": "C2",
      "verdict": "pass",
      "observed_count": 3,
      "evidence": "One cycle is wiping the spoon-head interior from endpoint A to B and back to A. Three complete cycles are inferred from the synchronized wrist/tool motion at approximately 42.85–49.85s (B around 45.85s), 49.85–56.84s (B around 52.84s), and 56.84–64.33s (B around 60.83s). The spoon is repositioned around 64.33–68.82s; no additional complete wiping cycle is visible."
    }
  ]
}
```

## 问题六：参考标注或模型理由沿用了冻结 Prompt 没有的旧阈值

**本次冻结 Qwen Prompt 的相关要求原文：**

```text
When interacting with contents inside a container, the contents must remain identifiable and continuously visible in the same single synchronized view throughout the entire interaction, from its start to its end. At least one of the three views (HEAD, left wrist, or right wrist) must independently satisfy this requirement for the whole interaction. The container alone is insufficient.
```

下面两例用于展示参考/目标文字与该规则的口径差异；内容物是否持续可辨认仍是实际要求，不能因面积阈值已移除而自动判可见性通过。

<a id="case-11"></a>

### 例11：擦杯内壁的可见性理由包含“超过一半杯内底部”

**Episode：**`2399798`；**评测行：**`16`；**调用：**主窗口 `2`。

**窗口范围：**56.23–130.60秒；核心子任务：`[5, 6, 7]`。

**读法：**Astra 的可见性正例明确援引杯内底部面积阈值；本次冻结 Qwen Prompt 要求内容物在同一视角持续可辨认，但没有这项面积阈值。Qwen 给出可见性正常、执行完成。本例既有规则口径差异，也有动作完成确定性差异，不能把标签不一致全部计为模型漏检。

**Episode 原始 SOP**

```text
将黑色短袖上衣两侧向中间折，再把下摆折到上沿。将折好的黑色短袖上衣完全展开。用黑色短袖上衣在红色水果模型的外侧擦3个来回。用黑色短袖上衣在金属萃取杯的内壁擦2个来回。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "subtask_checks": [
    {
      "subtask_index": 5,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 6,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 1,
        "evidence": [
          {
            "expected": "操作时应能辨认杯内操作部位和黑色上衣，并在至少一个同步视角中保持超过一半的容器内部底面积可见。",
            "observed": "衣料伸入杯口后往返移动。HEAD视角的杯内区域被双手及衣料覆盖，左腕视角主要显示手套和杯外侧，右腕视角的杯口被手指与黑色衣料遮挡；擦拭期间三个视角均无法满足杯内底面积的可见要求。"
          }
        ]
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": "unknown"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 7,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": [
        5
      ]
    },
    {
      "action_id": "C2",
      "subtask_indexes": [
        6
      ]
    }
  ],
  "final_omission": {
    "label": 0,
    "reason": null,
    "missing_steps": [],
    "unfinished_actions": []
  },
  "observed_actions": [
    {
      "subtask_index": 5,
      "action": "左手固定红色水果模型，右手用黑色上衣衣料在模型外侧往返擦拭，随后停止接触。",
      "sop_step": "用黑色短袖上衣在红色水果模型的外侧擦3个来回。",
      "status": "completed"
    },
    {
      "subtask_index": 6,
      "action": "将红色水果模型放回桌面，随后拿取金属内胆的萃取杯。",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 6,
      "action": "左手持杯，右手将黑色上衣衣料伸入杯口往返移动，约126.5秒开始抽出衣料；杯内具体接触路径受遮挡。",
      "sop_step": "用黑色短袖上衣在金属萃取杯的内壁擦2个来回。",
      "status": "unclear"
    },
    {
      "subtask_index": 7,
      "action": "将杯子放回桌面并放下衣料，双手离开操作区域。",
      "sop_step": null,
      "status": "completed"
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "subtask_checks": [
    {
      "subtask_index": 5,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 6,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 7,
      "object_error": {
        "label": "not_applicable"
      },
      "object_visible": {
        "label": "not_applicable"
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": [
        5
      ]
    },
    {
      "action_id": "C2",
      "subtask_indexes": [
        6
      ]
    }
  ],
  "final_omission": {
    "label": 0,
    "reason": null,
    "missing_steps": [],
    "unfinished_actions": []
  },
  "observed_actions": [
    {
      "subtask_index": 5,
      "action": "继续展开上衣，将衣身完全展开并铺平。",
      "sop_step": "将折好的黑色短袖上衣完全展开。",
      "status": "completed"
    },
    {
      "subtask_index": 5,
      "action": "左手持红色水果模型，右手用黑色短袖上衣在外侧往返擦拭，随后将水果模型放回桌面。",
      "sop_step": "用黑色短袖上衣在红色水果模型的外侧擦3个来回。",
      "status": "completed"
    },
    {
      "subtask_index": 6,
      "action": "左手持金属萃取杯，右手用黑色短袖上衣在杯口内壁往返擦拭，随后将杯子放回桌面。",
      "sop_step": "用黑色短袖上衣在金属萃取杯的内壁擦2个来回。",
      "status": "completed"
    }
  ]
}
```

<a id="case-12"></a>

### 例12：碗内操作同时出现旧面积阈值与完成状态分歧

**Episode：**`2375661`；**评测行：**`527`；**调用：**主窗口 `2`。

**窗口范围：**6.70–37.83秒；核心子任务：`[5, 6, 7, 8]`。

**读法：**钢碗刮拢阶段，双方理由都出现内部底面可见面积要求；琥珀玻璃碗阶段，Astra 仍保留遮挡和结果不明，Qwen 写成已翻散并完成。完整原文能同时看到规则继承与观察/完成状态的分歧，这两类问题应分开判断。

**Episode 原始 SOP**

```text
用木勺在熊猫图案钢碗里向两侧翻动干黑豆2下，使颗粒散开。用硅胶刮刀将熊猫图案钢碗里的干黑豆刮拢成一小堆。用木勺在琥珀色玻璃碗里向两侧翻动干黑豆3下，使颗粒散开。用硅胶刮刀将琥珀色玻璃碗里的干黑豆刮拢成一小堆。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "subtask_checks": [
    {
      "subtask_index": 5,
      "object_error": {
        "label": "unknown"
      },
      "object_visible": {
        "label": 1,
        "evidence": [
          {
            "expected": "The operated beans and silicone spatula must be identifiable, with more than half of the bowl's interior bottom visible in at least one synchronized view during the meaningful operation.",
            "observed": "The spatula is visible and some beans appear intermittently, but the steel bowl's near wall conceals most of its bottom in the close left-wrist view. Neither the low right-wrist view nor the distant oblique HEAD view supplies the required interior-bottom visibility."
          }
        ]
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": "unknown"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 6,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 7,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 8,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 1,
        "evidence": [
          {
            "expected": "The operated beans and wooden spoon must be identifiable, with more than half of the bowl's interior bottom visible in at least one synchronized view during the meaningful operation.",
            "observed": "The wooden spoon and beans can be identified, but the wrist views predominantly show the bowl and beans from the side, without exposing more than half of the interior bottom. The distant HEAD view does not clearly supply that missing bottom-area view."
          }
        ]
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": "unknown"
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": []
    },
    {
      "action_id": "C2",
      "subtask_indexes": [
        8
      ]
    }
  ],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 5,
      "action": "Repeatedly sweeps the silicone spatula inside the steel bowl; black beans are intermittently visible, but the final pile cannot be verified.",
      "sop_step": "用硅胶刮刀将熊猫图案钢碗里的干黑豆刮拢成一小堆",
      "status": "unclear"
    },
    {
      "subtask_index": 6,
      "action": "Withdraws the silicone spatula and places it on the tabletop.",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 7,
      "action": "Picks up the wooden spoon again.",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 8,
      "action": "Moves the wooden spoon back and forth through the black beans in the amber glass bowl, continuing through the core endpoint.",
      "sop_step": "用木勺在琥珀色玻璃碗里向两侧翻动干黑豆3下，使颗粒散开",
      "status": "in_progress"
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "subtask_checks": [
    {
      "subtask_index": 5,
      "object_error": {
        "label": "unknown"
      },
      "object_visible": {
        "label": 1,
        "evidence": [
          {
            "expected": "操作时应能辨认黑豆和刮刀，且至少一个视角持续显示超过一半的容器内底面积。",
            "observed": "硅胶刮刀在钢碗内往返刮动，但左腕视角主要显示碗壁和刮刀，黑豆及超过一半内底面积被遮挡；HEAD和右腕视角也不能补足。"
          }
        ]
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": "unknown"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 6,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 7,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": "not_applicable"
      },
      "wrong_execution": {
        "label": "not_applicable"
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 8,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": []
    },
    {
      "action_id": "C2",
      "subtask_indexes": [
        8
      ]
    }
  ],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 5,
      "action": "用绿色硅胶刮刀在左侧钢碗内往返刮动；碗底黑豆及是否聚成小堆不能确认。",
      "sop_step": "用硅胶刮刀将熊猫图案钢碗里的干黑豆刮拢成一小堆。",
      "status": "unclear"
    },
    {
      "subtask_index": 6,
      "action": "将硅胶刮刀从钢碗提出，放回桌面。",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 7,
      "action": "左手重新抓取木勺。",
      "sop_step": null,
      "status": "completed"
    },
    {
      "subtask_index": 8,
      "action": "将木勺伸入琥珀色玻璃碗，往返翻动碗内黑豆；末段可见颗粒散开，不判定具体次数。",
      "sop_step": "用木勺在琥珀色玻璃碗里向两侧翻动干黑豆3下，使颗粒散开。",
      "status": "completed"
    }
  ]
}
```

## 较好案例：主窗口与计数复核各一例

<a id="case-13"></a>

### 例13：主窗口：与Astra一致识别“擦汤锅而非八角餐盘”的错物情况

**Episode：**`2310358`；**评测行：**`822`；**调用：**主窗口 `1`。

**窗口范围：**0.00–69.43秒；核心子任务：`[1, 2, 3]`。

**读法：**Qwen 与 Astra 的主要动作、实际对象、SOP 指向、错物标签及 expected/observed 证据均相容。这个例子包含异常识别，而不只是正常样本的全零标签。这里的“较好”表示与参考的语义对齐且输出内部自洽，未作完整视频正确率裁定。

**Episode 原始 SOP**

```text
展开折好的擦巾。盖上汤锅锅盖。用擦巾沿八角餐盘外侧边沿轻擦一圈。用擦巾包住长柄餐勺的勺头。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "subtask_checks": [
    {
      "subtask_index": 1,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 2,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 3,
      "object_error": {
        "label": 1,
        "evidence": [
          {
            "expected": "用擦巾擦拭八角餐盘的外侧边沿。",
            "observed": "左手握住并转动带玻璃盖的金属汤锅，右手持擦巾贴住汤锅外侧边沿进行擦拭；操作对象是汤锅，不是八角餐盘。"
          }
        ]
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": [
        3
      ]
    }
  ],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 1,
      "action": "右手提起折叠擦巾的布层，逐步向前、向右展开并铺开。",
      "sop_step": "展开折好的擦巾",
      "status": "completed"
    },
    {
      "subtask_index": 2,
      "action": "左手抓住玻璃锅盖的黑色盖钮，将锅盖移到汤锅口并盖好，随后松手。",
      "sop_step": "盖上汤锅锅盖",
      "status": "completed"
    },
    {
      "subtask_index": 3,
      "action": "右手持擦巾贴住带盖汤锅外侧边沿，左手连续转动汤锅完成擦拭，随后将锅移回左侧。",
      "sop_step": "用擦巾沿八角餐盘外侧边沿轻擦一圈",
      "status": "completed"
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "subtask_checks": [
    {
      "subtask_index": 1,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 2,
      "object_error": {
        "label": 0
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    },
    {
      "subtask_index": 3,
      "object_error": {
        "label": 1,
        "evidence": [
          {
            "expected": "用擦巾沿八角餐盘外侧边沿轻擦一圈。",
            "observed": "右手持擦巾沿圆形汤锅外壁移动，左手转动汤锅；实际操作的容器是汤锅，不是八角餐盘。"
          }
        ]
      },
      "object_visible": {
        "label": 0
      },
      "wrong_order": {
        "label": 0
      },
      "wrong_execution": {
        "label": 0
      },
      "extra_action": {
        "label": 0
      }
    }
  ],
  "count_locations": [
    {
      "action_id": "C1",
      "subtask_indexes": [
        3
      ]
    }
  ],
  "final_omission": null,
  "observed_actions": [
    {
      "subtask_index": 1,
      "action": "右手捏起折巾的边角，逐层向外展开，至约11.5秒擦巾已铺开。",
      "sop_step": "展开折好的擦巾",
      "status": "completed"
    },
    {
      "subtask_index": 2,
      "action": "左手握住锅盖钮，将玻璃锅盖对准汤锅并放下盖住锅口。",
      "sop_step": "盖上汤锅锅盖",
      "status": "completed"
    },
    {
      "subtask_index": 3,
      "action": "右手持擦巾沿汤锅外壁移动，左手转动汤锅；实际执行的是擦汤锅，不是擦八角餐盘。",
      "sop_step": "用擦巾沿八角餐盘外侧边沿轻擦一圈",
      "status": "completed"
    }
  ]
}
```

<a id="case-14"></a>

### 例14：计数复核：翻拌燕麦4下，正确解释“下”不是往返

**Episode：**`2402140`；**评测行：**`443`；**调用：**计数复核 `C1`。

**参考计数区间：**28.13–50.23秒；**Qwen实际计数区间：**26.53–50.23秒；**SOP要求次数：**`4`。

**读法：**双方都按独立工作划计数，把复位和撤离排除在额外次数外，给出4下、pass。两者周期边界略有偏移，但主要执行区间、单位与解释相容；Qwen 也明确说明遮挡时通过手腕和勺柄运动推断。

**Episode 原始 SOP**

```text
解开白盖方形饭盒的扣耳，取下盒盖。用瓷勺在白盖方形饭盒里翻拌干燕麦米4下。用锅铲前缘将白盖方形饭盒里的干燕麦米刮拢成一小堆。盖上白盖方形饭盒的盒盖，扣好扣耳。
```

**Astra 标注原文（本次冻结参考；完整标注对象）**

```json
{
  "counts": [
    {
      "action_id": "C1",
      "verdict": "pass",
      "observed_count": 4,
      "evidence": "One cycle is a spoon stroke through the oats that scoops/turns them over, followed by repositioning for the next stroke; repositioning is not an additional count, and no back-and-forth requirement is imposed. HEAD and wrist views show four complete executions approximately 32.85–35.09s, 35.33–37.82s, 38.07–40.30s, and 40.55–42.54s. Each traverses the oats with a turning spoon motion, separated by a change back to the next stroke's starting position. After the fourth stroke, the spoon pauses and is withdrawn around 43.03–44.77s; this is release, not an incomplete fifth stroke."
    }
  ]
}
```

**Qwen 标注原文（实际调用输出；完整标注对象）**

```text
<think>

</think>

{
  "counts": [
    {
      "action_id": "C1",
      "verdict": "pass",
      "observed_count": 4,
      "evidence": "One execution is a complete spoon stroke through the oats, followed by a reset or final withdrawal; individual strokes, not round trips, are counted. Four strokes are inferred at approximately 33.5–35.5s, 35.5–37.5s, 37.5–39.5s, and 39.5–41.5s. The spoon handle and right wrist move relative to the container while engaged, with resets separating strokes; the partly hidden spoon head is tracked across these proxies. Withdrawal at 41.5–43.5s ends the action, not a fifth stroke."
    }
  ]
}
```
