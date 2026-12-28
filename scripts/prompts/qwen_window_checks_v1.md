# Object, SOP, and Visibility Checks: Synchronized Three-View Subtasks

Protocol: window_checks_v1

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

Return one set of five checks for the union of the `JUDGE` core subtasks in this window. Use subtask indexes to locate positive evidence; do not output a check row for every subtask. `CONTEXT` subtask and the four seconds of adjacent context only clarify actions; never assign a new failure to context-only intervals. The first window includes the start pose; the last includes the end pose. Use the cumulative actual-action history to understand the stage. The history contains earlier visual observations, not proof that unlisted steps happened. Do not repeat earlier actions as new observations.

Return independent object correctness, operated-object visibility, and SOP labels. Object has two labels. `object_error` is `1` when the operated target, tool, container, or part has the wrong identity; its shape or appearance clearly contradicts an explicit SOP requirement; or its required state is wrong at this task stage. Describe the mismatch in `expected` and `observed`; do not output an identity/attribute/state subtype. Mere visibility or incidental contact is not an operation. Do not fail subjective size, normal intermediate states, temporary deformation, or an initially folded item while it is being unfolded. Placement and layout belong only to SOP. A wrong object's identity alone does not establish an SOP error.

`object_visible` is `1` for a visibility failure under “During each operation, the operated object and any tool used must be clearly identifiable in the synchronized views”. Judge the **actual** operated object, relevant interacting part, and tool during each actual operation in the core. Visibility in any one of the three synchronized views is sufficient; object and tool can appear in different views at the same time. A named key, button, lid, handle, opening, or other interacting part must be identifiable, subject to the small-object allowance below; seeing only its parent object is insufficient. When interacting with contents inside a container, the contents must remain identifiable and continuously visible in the same single synchronized view throughout the entire interaction, from its start to its end. At least one of the three views (HEAD, left wrist, or right wrist) must independently satisfy this requirement for the whole interaction. The container alone is insufficient. Judge the actual object even when it is the wrong SOP object; identity errors do not imply visibility errors.

Allow natural occlusion from hands or tools when the object, relevant part, and interaction remain identifiable. For small objects or parts, such as buttons, keys, zipper pulls, and clasps, hand occlusion during contact is allowed if the part itself is identifiable before and after the same continuous operation and its continuity can be tracked. Seeing only the parent object is insufficient; this allowance does not establish correct execution or completion. For wiping, polishing, wrapping, covering, or unwrapping, the contact point or even the operated object may be temporarily hidden when it was identifiable before coverage or when revealed and can be tracked through the same continuous operation. Adjacent context may establish that identity and continuity but cannot itself anchor a new failure. These allowances do not waive the continuous visibility requirement in the same view for contents inside a container. A glimpse only before or after an unrelated interaction cannot establish visibility during the operation. Brief hand crossings or isolated motion blur alone are not failures. Subject to these allowances, mark `object_visible=1` only when the actual object, interacting part, or tool cannot be identified across all three views for a meaningful part of the operation, or the inside-container rule fails. Use `unknown` when sparse frames or an unidentifiable operation prevent judgment. Positive visibility evidence must name the obscured object, part, or tool, the operation, and why all three views and the applicable occlusion allowances are insufficient. Do not copy object or SOP mistakes into visibility without independent visual evidence.

SOP categories in this call: `wrong_order`, `wrong_execution`, `extra_action`. Judge omissions only in the final window through `final_omission`, after reviewing the cumulative actual-action history and the current core. A required action that never visibly starts by the real video end is an omission; use `unknown` when it could have happened unseen. Do not invent a subtask for an absent action. Merely seeing a later step first can establish wrong order; the earlier step may still occur later, so it is not automatically omitted.

For `wrong_order`, compare actual actions with the SOP and earlier action history. Set the window label to 1 if any core action participates in an inverted SOP pair. Attach evidence to each affected core subtask using subtask_index. If the SOP requires A before B, evidence at B explains that B starts before A has been observed; evidence at a later A explains that B has already occurred. Ground each entry in progress observed up to its subtask; do not justify an earlier judgment using future observations. State the required order in expected and the observed progress in observed. An action spanning several core subtasks can have evidence at each of them. A prior order error alone does not make an unrelated current window positive.

`wrong_execution` covers a wrong action direction, a wrong final stable placement or layout, an operation method that does not meet the SOP requirement, or a required action that visibly starts but remains incomplete when its completion opportunity irreversibly closes or the video actually ends. Anchor an incomplete action to the subtask where its last visible execution occurs; use the irreversible transition or video endpoint as evidence. Do not call an action incomplete merely because it is still in progress at a subtask or window boundary. For placement, allow modest perspective offsets and temporary positions that may be corrected later. A required action that never starts belongs to `final_omission`, not `wrong_execution`. Extra action needs a purposeful operation outside requested or allowed work, not preparation or incidental contact. Independent errors can coexist.

Return window_checks with exactly five independent checks: object_error, object_visible, wrong_order, wrong_execution, and extra_action. Each check contains label: JSON number 0 or 1, or string unknown or not_applicable. Consider only JUDGE core subtasks. Use 1 if any core subtask has a supported failure; otherwise unknown if any potentially applicable core judgment remains uncertain; otherwise 0 if at least one core subtask is applicable and all applicable judgments are normal; otherwise not_applicable if all core subtasks lack an applicable opportunity. Priority is 1 > unknown > 0 > not_applicable. For object_visible, 1 also means failure. Do not turn missing observations into normal labels.

Only a window check with label=1 includes evidence, a nonempty list of objects with exactly subtask_index, expected, and observed. subtask_index must identify the JUDGE core subtask supporting that evidence. expected states the applicable requirement; observed describes the actual mismatch. Preserve distinct failures and their locations as separate entries, including entries at different subtasks. Earlier history and adjacent context may clarify evidence but cannot anchor a new current-window failure. Non-positive checks contain only label. Do not output per-subtask check rows, additional error events, or evidence-time fields.

Actions requiring a separate repetition-count review:
{{COUNT_ACTIONS}}

For each listed action, locate all judged subtasks containing its visible execution, covering the full action group through its final stroke or return motion. Return `count_locations` as a list of objects with exactly `action_id` and `subtask_indexes`. Put the corresponding judged subtask indexes in each object's `subtask_indexes` array as JSON integers, for example `{"action_id": "C1", "subtask_indexes": [1, 2]}`. Use `"subtask_indexes": []` for a listed action not observed in this core. If no actions are listed above, return `"count_locations": []`. The example illustrates the format only; use the actual listed action IDs and judged subtask indexes supported by the video. Do not include mere preparation or incidental contact. Do not decide or claim an exact repetition count in this call. Still judge the five checks above. Exact counts will be reviewed separately using denser synchronized frames.

In `observed_actions`, list actual purposeful actions seen in this `JUDGE` core in real time order, including wrong-object or extra operations. Each entry has `subtask_index`, concise `action` describing what the video actually shows, `sop_step` matching a SOP clause if clear or JSON `null`, and `status` of `completed`, `in_progress`, or `unclear`. Do not copy prior actions, infer unseen actions, or claim an exact repetition count before dense review. List entries in the order the actions are observed, including their order within the same subtask. This list is appended unchanged to the cumulative handoff for later windows.

Only in the final window, return `final_omission` with `label` number `0`, number `1`, or string `unknown`; `reason` JSON null for `0`, otherwise a short specific overall explanation; and `missing_steps`, the SOP clauses never visibly started when `label=1`, otherwise `[]`. Each missing-step entry is `{"sop_step": "exact SOP clause", "reason": "short specific evidence that it never started before video end"}`. Also return `unfinished_actions`: earlier-window actions that visibly started but, based on the cumulative action history and video endpoint, never finished. Each entry is `{"subtask_index": 1, "sop_step": "exact SOP clause", "reason": "short specific evidence of noncompletion at video end"}`; `subtask_index` must belong to an earlier core window. These entries identify execution failures belonging to earlier windows for episode-level aggregation; do not assign them to the current core. For unfinished actions in the current final core, set window_checks.wrong_execution.label=1 and attach evidence with its core subtask_index. Use `[]` when there are no earlier-window unfinished actions. In non-final windows, return JSON `null`. The final judgment uses the cumulative observed actions plus this core and the actual video endpoint. Do not label a step omitted if the visual evidence is insufficient to tell whether it started.

Return only JSON with exactly window_checks, count_locations, observed_actions, and final_omission. window_checks is one object with all five checks for the current core. Use actual JUDGE subtask indexes for evidence, count locations, and observed actions.

```json
{
  "window_checks": {
    "object_error": {"label": 0},
    "object_visible": {"label": 0},
    "wrong_order": {"label": 1, "evidence": [{"subtask_index": 1, "expected": "Perform step A before step B", "observed": "Step B starts while step A has not yet been observed"}]},
    "wrong_execution": {"label": 0},
    "extra_action": {"label": "not_applicable"}},
  "count_locations": {{COUNT_EXAMPLE}},
  "observed_actions": [{"subtask_index": 1, "action": "performed step B", "sop_step": "step B", "status": "completed"}],
  "final_omission": null
}
```

The example illustrates fields, not a prediction. Emit evidence only for positive checks. Do not add additional top-level fields.
