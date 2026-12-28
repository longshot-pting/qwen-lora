"""The 60s/core4 experiment; legacy v3 inputs keep their original defaults."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

PROTOCOL = "observed_only_v1"
MAX_CORE_L2 = 4
CAP_SECONDS = 60
IMAGE_MAX_TOKEN_NUM = 512
TEMPLATE = Path(__file__).parent / "prompts" / f"{PROTOCOL}.md"


def bind_observed(prompt, actions):
    prompt = prompt.replace(
        "Previous window's last visible core action: {{PREVIOUS_CORE_ACTION}}. ",
        "Earlier actual actions are recorded in the cumulative history below. ")
    marker = "{{OBSERVED_ACTIONS_HANDOFF}}"
    if prompt.count(marker) != 1:
        raise ValueError("Expected one cumulative observed_actions marker")
    prompt = prompt.replace(marker, json.dumps(actions, ensure_ascii=False))
    if re.search(r"{{[A-Z_]+}}", prompt):
        raise ValueError("Unbound prompt placeholder")
    return prompt


def stage_one_answer(answer):
    value = copy.deepcopy(answer)
    value.pop("last_action", None)
    for row in value["l2_labels"]:
        row["sop"].pop("wrong_count", None)
        row["reasons"]["sop"].pop("wrong_count", None)
    return value


def parse_stage_one(schema, answer, core, start, end, final, count_ids,
                    core_start, core_end, intervals):
    """Validate five-label answers using the existing strict event/action checks.

    Temporary legacy fields exist only inside validation, never in the prompt,
    training target, persisted prediction, or action handoff.
    """
    value = copy.deepcopy(answer)
    if "last_action" in value:
        raise ValueError("This experiment does not output last_action")
    value["last_action"] = None if final else "Internal schema compatibility"
    located = {i for location in value["count_locations"] for i in location["l2_indexes"]}
    for row in value["l2_labels"]:
        if "wrong_count" in row["sop"] or "wrong_count" in row["reasons"]["sop"]:
            raise ValueError("Stage one must omit wrong_count and its reason")
        row["sop"]["wrong_count"] = "unknown" if row["l2_index"] in located else "not_applicable"
        row["reasons"]["sop"]["wrong_count"] = None
    parsed = schema.parse_window(value, core, start, end, final, count_ids,
                                 core_start, core_end, intervals)
    return stage_one_answer(parsed)


def apply_reviewed_counts(schema, labels, errors, requirements, locations, counts, events, reviewed):
    # Only actual, successfully parsed dense reviews can create a count label.
    # Missing localization and skipped oversized requests are not reviews.
    for row in labels:
        row["sop"]["wrong_count"] = "not_applicable"
        row["reasons"]["sop"]["wrong_count"] = None
    selected = [r for r in requirements if r["action_id"] in reviewed]
    if any(not locations[r["action_id"]] for r in selected):
        raise ValueError("A reviewed action must have a video-supported L2 location")
    schema.apply_count_review(labels, errors, selected, locations, counts, events)
