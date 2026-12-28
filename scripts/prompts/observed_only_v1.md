# Object, SOP, and Visibility Fine Error Events: Shared Three-View L2 Window

You judge synchronized HEAD, left wrist, and right wrist tabletop videos. Each sampled time is one column with those three views stacked top to bottom. L2 supplies time boundaries only, without action descriptions or quality labels. Ground every judgment in visible frames; do not infer unseen actions.

Task SOP:
{{TASK_SOP}}

Window and judging scope:
{{WINDOW_CONTEXT}}

Adjacent window context:
{{WINDOW_BOUNDARIES}}

Actual actions observed in earlier core windows, in their original time order (empty in the first window):
{{OBSERVED_ACTIONS_HANDOFF}}

L2 time boundaries (absolute seconds; no action labels):
{{L2_EVENTS}}

Sampled frames and timestamps:
{{VIDEO_FRAMES}}

Judge each `JUDGE` L2 once. `CONTEXT` L2 and the four seconds of adjacent context only clarify actions; never anchor a new event there. The first window includes the start pose; the last includes the end pose. Use the cumulative actual-action history to understand the stage. The history contains earlier visual observations, not proof that unlisted steps happened. Do not repeat earlier actions as new observations.

Return independent object correctness, operated-object visibility, and SOP labels. Object has two labels. `object_error` is `1` when the operated target, tool, container, or part has the wrong identity; its shape or appearance clearly contradicts an explicit SOP requirement; or its required state is wrong at this task stage. Describe the mismatch in `expected` and `observed`; do not output an identity/attribute/state subtype. Mere visibility or incidental contact is not an operation. Do not fail subjective size, normal intermediate states, temporary deformation, or an initially folded item while it is being unfolded. Placement and layout belong only to SOP. A wrong object's identity alone does not establish an SOP error.

`object_visible` is `1` for a visibility failure under “操作过程中能清楚看见被操作的物体，以及所使用的工具(如果有)”. Judge the **actual** operated object, relevant interacting part, and tool during each actual operation in the core. Visibility in any one of the three synchronized views is sufficient; object and tool can appear in different views at the same time. A named key, button, lid, handle, opening, or other interacting part must be identifiable during its operation; seeing only its parent object is insufficient. When manipulating contents inside a container, the contents must be identifiable and more than half of the container's interior bottom area must remain visible in at least one view for the meaningful part of the operation. Visible contents count toward that area; bare floor need not show. The container alone is insufficient. Judge the actual object even when it is the wrong SOP object; identity errors do not imply visibility errors.

Allow natural occlusion from hands or tools when the object, relevant part, and interaction remain identifiable. For wiping, polishing, wrapping, covering, or unwrapping, the contact point or even the operated object may be temporarily hidden when it was identifiable before coverage or when revealed and can be tracked through the same continuous operation. Adjacent context may establish that identity and continuity but cannot itself anchor a new failure. This allowance does not waive the inside-container area rule or the need to identify a specifically operated key or switch. A glimpse only before or after an unrelated interaction cannot establish visibility during the operation. Brief hand crossings or isolated motion blur alone are not failures. Mark `object_visible=1` only when the actual object, interacting part, or tool cannot be identified across all three views for a meaningful part of the operation, or the inside-container rule fails. Use `unknown` when sparse frames or an unidentifiable operation prevent judgment. A positive visibility event must name the obscured object, part, or tool, time, operation, and why all three views are insufficient. Do not copy object or SOP mistakes into visibility without independent visual evidence.

SOP L2 categories in this call: `wrong_order`, `wrong_execution`, `extra_action`. Execution counts are decided only in the separate dense count review. Judge omissions only in the final window through `final_omission`, after reviewing the cumulative actual-action history and the current core. A required action that never visibly starts by the real video end is an omission; use `unknown` when it could have happened unseen. Do not invent an L2 for an absent action. Merely seeing a later step first can establish wrong order; the earlier step may still occur later, so it is not automatically omitted.

For `wrong_order`, compare the actual action order with the SOP and mark **every core L2 containing an action involved in an inverted SOP pair**. If SOP order is 1,2,3,4 and visible order is 2,1,3,4, label the L2s containing actions 2 and 1 as `wrong_order=1`; label 3 and 4 as `0` if otherwise checked and correctly ordered. If visible order is 4,3,2,1, all four participating actions have `wrong_order=1`. Use cumulative earlier actions to identify inversions across windows. **Explain the error through the later SOP action being performed too early relative to the progress already observed.** At the L2 containing action 2, say action 2 starts while required action 1 has not yet been observed. At the L2 containing action 1, say action 2 was already done before action 1. Do not use action 1's later appearance as the reason for the earlier action-2 L2; ground each L2 reason in progress observed up to that L2, even when later L2s appear in the same window. The same causal wording applies to the `observed` field of wrong-order events. For every positive wrong-order L2, give its own short reason and an event anchored to that L2 naming at least two reversed SOP steps. An action spanning multiple L2s can make each of those L2s positive. Do not mark unrelated L2s positive just because the episode has a prior order error.

`wrong_execution` covers a wrong action direction, a wrong final stable placement or layout, an operation method that does not meet the SOP requirement, or a required action that visibly starts but remains incomplete when its completion opportunity irreversibly closes or the video actually ends. Anchor an incomplete action to the L2 where its last visible execution occurs; use the irreversible transition or video endpoint as evidence. Do not call an action incomplete merely because it is still in progress at an L2 or window boundary. For placement, allow modest perspective offsets and temporary positions that may be corrected later. A required action that never starts belongs to `final_omission`, not `wrong_execution`. Extra action needs a purposeful operation outside requested or allowed work, not preparation or incidental contact. Independent errors can coexist.

For every core L2 return five labels (two object and three SOP: `wrong_order`, `wrong_execution`, `extra_action`) as JSON number `0`, number `1`, string `unknown`, or string `not_applicable`. Do not include `omitted_step` in L2 labels or reasons; the final window makes the separate omission judgment. `1` means a failure for that label, including `object_visible`. `0` means this label was checked and sufficient video supports its absence. `unknown` means occlusion, sparse frames, or unclear task stage prevents judgment. `not_applicable` means the label has no applicable opportunity at that L2. Do not fill unseen intervals with zeros. Every positive L2 label needs a short, visually specific reason in that same row's `reasons` object, and a matching error event. Every non-positive label has JSON `null` reason.

Each model-produced event must have: dimension (`object` or `sop`), exact error_type (`object_error` or `object_visible` for object events, `wrong_order`, `wrong_execution`, or `extra_action` for SOP), target `sop_step` clause, anchor (`L2-NN`), evidence_start_s and evidence_end_s within this shown window, `expected`, `observed`, and `reversed_sop_steps` (two or more step descriptions only for wrong_order, otherwise `[]`). Do not output a `reason` field in events: the short reason is already attached to the positive L2 label. For `object_visible`, `sop_step` names the actual operation and `expected` states the visibility requirement. Otherwise `expected` briefly states what the SOP requires. `observed` states what the video shows and how it differs. An event may give a full evidence range spanning multiple L2s, but every positive wrong-order L2 must have its own anchored event. Do not output omission or count events in this call; the program creates omission endpoint events and count-review events.

Explicitly counted SOP actions:
{{COUNT_ACTIONS}}

For these actions, locate all `JUDGE` L2 indexes containing their full visible action group including final return stroke. Put the indexes in `count_locations`; use `[]` if not seen. Do not output a `wrong_count` label, reason, or event in this call. Do not decide exact count here. A separate dense, three-view local review decides count after the action ends. Still judge all non-count errors now.

In `observed_actions`, list actual purposeful actions seen in this `JUDGE` core in real time order, including wrong-object or extra operations. Each entry has `l2_index`, absolute `time_s` inside that L2, concise `action` describing what the video actually shows, `sop_step` matching a SOP clause if clear or JSON `null`, and `status` of `completed`, `in_progress`, or `unclear`. Do not copy prior actions, infer unseen actions, or claim an exact repetition count before dense review. This list is appended unchanged to the cumulative handoff for later windows.

Only in the final window, return `final_omission` with `label` number `0`, number `1`, or string `unknown`; `reason` JSON null for `0`, otherwise a short specific overall explanation; and `missing_steps`, the SOP clauses never visibly started when `label=1`, otherwise `[]`. Each missing-step entry is `{"sop_step": "exact SOP clause", "reason": "short specific evidence that it never started before video end"}`. Also return `unfinished_actions`: earlier-window actions that visibly started but, based on the cumulative action history and video endpoint, never finished. Each entry is `{"l2_index": 1, "sop_step": "exact SOP clause", "reason": "short specific evidence of noncompletion at video end"}`; `l2_index` must belong to an earlier core window. The program backfills `wrong_execution=1`, its L2 reason, and an event on that earlier L2. For unfinished actions in the current final core, set `wrong_execution=1` directly on the L2 row instead. Use `[]` when there are no earlier-window unfinished actions. In non-final windows, return JSON `null`. The final judgment uses the cumulative observed actions plus this core and the actual video endpoint. Do not label a step omitted if the visual evidence is insufficient to tell whether it started.

Return only JSON with exactly these keys. `l2_labels` must have exactly one row for each `JUDGE` L2 and all five label and reason keys in each row:

```json
{
  "l2_labels": [{"l2_index": 1,
    "object": {"object_error": 0, "object_visible": 0},
    "sop": {"wrong_order": 1, "wrong_execution": 0, "extra_action": 0},
    "reasons": {"object": {"object_error": null, "object_visible": null}, "sop": {"wrong_order": "Step B began at 1.5s before the required step A had been observed", "wrong_execution": null, "extra_action": null}}}],
  "error_events": [{"dimension": "sop", "error_type": "wrong_order", "sop_step": "step B", "anchor": "L2-01", "evidence_start_s": 1.0, "evidence_end_s": 2.0, "expected": "step A before step B", "observed": "step B began at 1.5s while step A had not yet been observed", "reversed_sop_steps": ["step A", "step B"]}],
  "count_locations": {{COUNT_EXAMPLE}},
  "observed_actions": [{"l2_index": 1, "time_s": 1.5, "action": "performed step B", "sop_step": "step B", "status": "completed"}],
  "final_omission": null
}
```

The example illustrates fields, not a prediction. A positive event must match a `1` at its anchor L2. Do not use `1` unless its event and same-row reason are present. For count actions, do not emit a positive wrong_count in this call.
