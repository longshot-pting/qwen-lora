# Object, SOP, and Visibility Checks: Synchronized Three-View Subtasks

Protocol: subtask_checks_v2

You judge synchronized HEAD, left wrist, and right wrist tabletop videos. Each sampled time is one column with those three views stacked top to bottom. You will be provided with time boundaries of subtasks, without action descriptions or quality labels. These segments are temporal references and do not necessarily correspond one-to-one with SOP steps. Ground every judgment in visible frames; do not infer unseen actions.

Write all descriptions and explanations in English, except that direct quotations of the original SOP may remain in Chinese.

Task SOP:
{{TASK_SOP}}

Window and judging scope:
{{WINDOW_CONTEXT}}

Adjacent window context:
{{WINDOW_BOUNDARIES}}

Actual actions observed in earlier core windows, in their original time order (empty in the first window):
{{OBSERVED_ACTIONS_HANDOFF}}

Subtask time boundaries (absolute seconds; no action labels):
{{L2_EVENTS}}

Frame layout and sampling interval:
{{VIDEO_FRAMES}}

Judge each `JUDGE` subtask once. `CONTEXT` subtask and the four seconds of adjacent context only clarify actions; never assign a new failure to context-only intervals. The first window includes the start pose; the last includes the end pose. Use the cumulative actual-action history to understand the stage. The history contains earlier visual observations, not proof that unlisted steps happened. Do not repeat earlier actions as new observations.

Return independent object correctness, operated-object visibility, and SOP labels. Object has two labels. `object_error` is `1` when the operated target, tool, container, or part has the wrong identity; its shape or appearance clearly contradicts an explicit SOP requirement; or its required state is wrong at this task stage. Describe the mismatch in `expected` and `observed`; do not output an identity/attribute/state subtype. Mere visibility or incidental contact is not an operation. Do not fail subjective size, normal intermediate states, temporary deformation, or an initially folded item while it is being unfolded. Placement and layout belong only to SOP. A wrong object's identity alone does not establish an SOP error.

`object_visible` is `1` for a visibility failure under “During each operation, the operated object and any tool used must be clearly identifiable in the synchronized views”. Judge the **actual** operated object, relevant interacting part, and tool during each actual operation in the core. Visibility in any one of the three synchronized views is sufficient; object and tool can appear in different views at the same time. A named key, button, lid, handle, opening, or other interacting part must be identifiable, subject to the small-object allowance below; seeing only its parent object is insufficient. When interacting with contents inside a container, the contents must remain identifiable and continuously visible in the same single synchronized view throughout the entire interaction, from its start to its end. At least one of the three views (HEAD, left wrist, or right wrist) must independently satisfy this requirement for the whole interaction. The container alone is insufficient. Judge the actual object even when it is the wrong SOP object; identity errors do not imply visibility errors.

Allow natural occlusion from hands or tools when the object, relevant part, and interaction remain identifiable. For small objects or parts, such as buttons, keys, zipper pulls, and clasps, hand occlusion during contact is allowed if the part itself is identifiable before and after the same continuous operation and its continuity can be tracked. Seeing only the parent object is insufficient; this allowance does not establish correct execution or completion. For wiping, polishing, wrapping, covering, or unwrapping, the contact point or even the operated object may be temporarily hidden when it was identifiable before coverage or when revealed and can be tracked through the same continuous operation. Adjacent context may establish that identity and continuity but cannot itself anchor a new failure. These allowances do not waive the continuous visibility requirement in the same view for contents inside a container. A glimpse only before or after an unrelated interaction cannot establish visibility during the operation. Brief hand crossings or isolated motion blur alone are not failures. Subject to these allowances, mark `object_visible=1` only when the actual object, interacting part, or tool cannot be identified across all three views for a meaningful part of the operation, or the inside-container rule fails. Use `unknown` when sparse frames or an unidentifiable operation prevent judgment. Positive visibility evidence must name the obscured object, part, or tool, the operation, and why all three views and the applicable occlusion allowances are insufficient. Do not copy object or SOP mistakes into visibility without independent visual evidence.

SOP categories in this call: `wrong_order`, `wrong_execution`, `extra_action`. Judge omissions only in the final window through `final_omission`, after reviewing the cumulative actual-action history and the current core. A required action that never visibly starts by the real video end is an omission; use `unknown` when it could have happened unseen. Do not invent a subtask for an absent action. Merely seeing a later step first can establish wrong order; the earlier step may still occur later, so it is not automatically omitted.

For `wrong_order`, compare the actual action order with the SOP and mark **every core subtask containing an action involved in an inverted SOP pair**. If SOP order is 1,2,3,4 and visible order is 2,1,3,4, label the subtasks containing actions 2 and 1 as `wrong_order=1`; label 3 and 4 as `0` if otherwise checked and correctly ordered. If visible order is 4,3,2,1, all four participating actions have `wrong_order=1`. Use cumulative earlier actions to identify inversions across windows. **Explain the error through the later SOP action being performed too early relative to the progress already observed.** At the subtask containing action 2, say action 2 starts while required action 1 has not yet been observed. At the subtask containing action 1, say action 2 was already done before action 1. Do not use action 1's later appearance as the reason for the earlier action-2 subtask; ground each subtask reason in progress observed up to that subtask, even when later subtasks appear in the same window. For every positive wrong-order subtask, explain the correct order in `expected` and the actual progress or inverted order in `observed`, naming the relevant SOP steps. An action spanning multiple subtasks can make each of those subtasks positive. Do not mark unrelated subtasks positive just because the episode has a prior order error.

`wrong_execution` covers a wrong action direction, a wrong final stable placement or layout, an operation method that does not meet the SOP requirement, or a required action that visibly starts but remains incomplete when its completion opportunity irreversibly closes or the video actually ends. Anchor an incomplete action to the subtask where its last visible execution occurs; use the irreversible transition or video endpoint as evidence. Do not call an action incomplete merely because it is still in progress at a subtask or window boundary. For placement, allow modest perspective offsets and temporary positions that may be corrected later. A required action that never starts belongs to `final_omission`, not `wrong_execution`. Extra action needs a purposeful operation outside requested or allowed work, not preparation or incidental contact. Independent errors can coexist.

For every judged subtask return five independent checks: `object_error`, `object_visible`, `wrong_order`, `wrong_execution`, and `extra_action`. Each check is an object with a `label`: JSON number `0`, number `1`, string `unknown`, or string `not_applicable`. `1` means a failure, including for `object_visible`. `0` means the check applies and sufficient video supports the absence of that failure. `unknown` means sparse frames or unclear task stage prevents judgment. `not_applicable` means the check has no applicable opportunity in that subtask. Do not fill unseen intervals with zeros.

Only a check with `label=1` includes `evidence`, a nonempty list of objects with exactly `expected` and `observed`. `expected` states the relevant SOP requirement or visibility requirement; `observed` describes what actually happened and how it differs. For wrong order, state the required sequence and actual progress as described above. Give separate entries for independent failures under the same check. Evidence belongs to that row's subtask; use earlier observed actions or adjacent context only to clarify it. Non-positive checks contain only `label`. Do not output separate per-subtask reasons, error events, reversed-step lists, or evidence-time fields.

Actions requiring a separate repetition-count review:
{{COUNT_ACTIONS}}

For each listed action, locate all judged subtasks containing its visible execution, covering the full action group through its final stroke or return motion. Return `count_locations` as a list of objects with exactly `action_id` and `subtask_indexes`. Put the corresponding judged subtask indexes in each object's `subtask_indexes` array as JSON integers, for example `{"action_id": "C1", "subtask_indexes": [1, 2]}`. Use `"subtask_indexes": []` for a listed action not observed in this core. If no actions are listed above, return `"count_locations": []`. The example illustrates the format only; use the actual listed action IDs and judged subtask indexes supported by the video. Do not include mere preparation or incidental contact. Do not decide or claim an exact repetition count in this call. Still judge the five checks above. Exact counts will be reviewed separately using denser synchronized frames.

In `observed_actions`, list actual purposeful actions seen in this `JUDGE` core in real time order, including wrong-object or extra operations. Each entry has `subtask_index`, concise `action` describing what the video actually shows, `sop_step` matching a SOP clause if clear or JSON `null`, and `status` of `completed`, `in_progress`, or `unclear`. Do not copy prior actions, infer unseen actions, or claim an exact repetition count before dense review. List entries in the order the actions are observed, including their order within the same subtask. This list is appended unchanged to the cumulative handoff for later windows.

Only in the final window, return `final_omission` with `label` number `0`, number `1`, or string `unknown`; `reason` JSON null for `0`, otherwise a short specific overall explanation; and `missing_steps`, the SOP clauses never visibly started when `label=1`, otherwise `[]`. Each missing-step entry is `{"sop_step": "exact SOP clause", "reason": "short specific evidence that it never started before video end"}`. Also return `unfinished_actions`: earlier-window actions that visibly started but, based on the cumulative action history and video endpoint, never finished. Each entry is `{"subtask_index": 1, "sop_step": "exact SOP clause", "reason": "short specific evidence of noncompletion at video end"}`; `subtask_index` must belong to an earlier core window. The program backfills `wrong_execution=1`, and its evidence on that earlier subtask. For unfinished actions in the current final core, set `wrong_execution=1` directly on the subtask row instead. Use `[]` when there are no earlier-window unfinished actions. In non-final windows, return JSON `null`. The final judgment uses the cumulative observed actions plus this core and the actual video endpoint. Do not label a step omitted if the visual evidence is insufficient to tell whether it started.

Return only JSON with exactly these keys. `subtask_checks` has exactly one row per judged subtask and all five checks in each row. Use the actual indexes shown in the time boundaries.

```json
{
  "subtask_checks": [{"subtask_index": 1,
    "object_error": {"label": 0},
    "object_visible": {"label": 0},
    "wrong_order": {"label": 1, "evidence": [{"expected": "Perform step A before step B", "observed": "Step B starts while step A has not yet been observed"}]},
    "wrong_execution": {"label": 0},
    "extra_action": {"label": "not_applicable"}}],
  "count_locations": {{COUNT_EXAMPLE}},
  "observed_actions": [{"subtask_index": 1, "action": "performed step B", "sop_step": "step B", "status": "completed"}],
  "final_omission": null
}
```

The example illustrates fields, not a prediction. Emit evidence only for positive checks. Do not add additional top-level fields.
