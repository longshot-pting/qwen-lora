"""Shared strict 80s sub-L2 plans for SFT export and model-history inference."""
import copy
from collections import defaultdict

from plan_strict_windows import fragment_l2
from window_inputs import split_window, under_cap

PROTOCOL = "observed_only_v2"
CAP_SECONDS = 80
MAX_CORE_L2 = 4


def effective_timeline(events):
    """Use unique integer input L2 IDs; preserve each original parent and part."""
    units, parents = [], defaultdict(list)
    for event in events:
        parts = fragment_l2(event, events[-1]["end_s"], cap_seconds=CAP_SECONDS)
        for part in parts:
            unit = {"index": len(units) + 1, "start_s": part["core_start_s"],
                    "end_s": part["core_end_s"], "original_l2_index": event["index"],
                    "part_index": part["part_index"], "part_count": len(parts)}
            units.append(unit)
            parents[event["index"]].append(unit)
    return units, dict(parents)


def strict_window_plans(original, events, units, parents):
    for base in split_window(original, events, max_core_l2=MAX_CORE_L2, cap_seconds=CAP_SECONDS):
        indexes = base["core_l2_indexes"]
        if len(indexes) == 1 and len(parents[indexes[0]]) > 1:
            for unit in parents[indexes[0]]:
                start, end = max(0, unit["start_s"] - 4), min(events[-1]["end_s"], unit["end_s"] + 4)
                yield {**base, "start_s": start, "end_s": end,
                       "core_start_s": unit["start_s"], "core_end_s": unit["end_s"],
                       "core_l2_indexes": [unit["index"]],
                       "shown_l2_indexes": [e["index"] for e in units if e["end_s"] > start and e["start_s"] < end]}
        else:
            core = [u["index"] for index in indexes for u in parents[index]]
            if len(core) > MAX_CORE_L2 or not under_cap(base["start_s"], base["end_s"], CAP_SECONDS):
                raise ValueError("Invalid strict main-window plan")
            yield {**base, "core_l2_indexes": core,
                   "shown_l2_indexes": [e["index"] for e in units
                                        if e["end_s"] > base["start_s"] and e["start_s"] < base["end_s"]]}


def merge_parent_labels(labels, units):
    """Return original L2 judgments while retaining individually supervised parts."""
    by_index = {u["index"]: u for u in units}
    grouped = defaultdict(list)
    for row in labels:
        grouped[by_index[row["l2_index"]]["original_l2_index"]].append(row)
    result = []
    for parent, rows in sorted(grouped.items()):
        merged = copy.deepcopy(rows[0])
        merged["l2_index"] = parent
        for dim in ("object", "sop"):
            for kind in merged[dim]:
                values = [r[dim][kind] for r in rows]
                merged[dim][kind] = next(v for v in (1, "unknown", 0, "not_applicable") if v in values)
                reasons = list(dict.fromkeys(r["reasons"][dim][kind] for r in rows if r[dim][kind] == 1))
                merged["reasons"][dim][kind] = "; ".join(reasons) if reasons else None
        result.append(merged)
    return result
