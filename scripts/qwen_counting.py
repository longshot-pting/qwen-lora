"""Qwen's locally versioned SOP quantities and first-pass location policy."""

import math
import re
import unicodedata
from fractions import Fraction


# Match the whole quantity before interpreting it, as in the Astra pipeline.
COUNT_NUMBER = r"(?:\d+(?:[.．]\d+)?|[零〇一二两三四五六七八九十百千万亿点]+)"
COUNT_PATTERN = re.compile(
    rf"(?<![\d零〇一二两三四五六七八九十百千万亿点.．/／分之])"
    rf"(?P<count>(?:{COUNT_NUMBER}\s*又\s*)?"
    rf"(?:{COUNT_NUMBER}\s*分之\s*{COUNT_NUMBER}|{COUNT_NUMBER}\s*[/／]\s*{COUNT_NUMBER})"
    rf"|{COUNT_NUMBER}\s*(?:个\s*)?半|{COUNT_NUMBER}|半)"
    r"\s*(?:个\s*)?(?:完整\s*)?(?P<unit>来回|往返|次|下|圈|遍)(?P<half>半)?"
)
NUMERALS = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
RANGE_START = re.compile(rf"{COUNT_NUMBER}\s*[-–—~～至到]\s*$")


def parse_number(value):
    value = re.sub(r"\s+", "", value).replace("．", ".").replace("／", "/")
    if "又" in value:
        whole, fraction = value.split("又", 1)
        return parse_number(whole) + parse_number(fraction)
    for separator in ("分之", "/"):
        if separator in value:
            first, second = value.split(separator, 1)
            left, right = parse_number(first), parse_number(second)
            return right / left if separator == "分之" else left / right
    if value.endswith("半"):
        whole = value[:-1].removesuffix("个")
        return (parse_number(whole) if whole else Fraction(0)) + Fraction(1, 2)
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return Fraction(value)
    if "点" in value:
        whole, decimals = value.split("点", 1)
        digits = "".join(str(NUMERALS[char]) for char in decimals)
        return parse_number(whole) + Fraction(int(digits), 10 ** len(digits))
    if "十" in value:
        tens, units = value.split("十", 1)
        return Fraction((NUMERALS[tens] if tens else 1) * 10 + (NUMERALS[units] if units else 0))
    return Fraction(NUMERALS[value])


def blind_clause(clause, focus):
    """Hide repetitions and retain the counted action's position and unit."""
    parts = []
    cursor = 0
    for match in COUNT_PATTERN.finditer(clause):
        is_focus = match.start() == focus
        marker = "待计数动作" if is_focus else "其他动作"
        before = clause[cursor:match.start()]
        before = RANGE_START.sub("", before)
        parts.extend((before, f"【{marker}，单位：{match['unit']}】"))
        cursor = match.end()
    return ("".join(parts) + clause[cursor:]).strip()


def count_requirements(sop_text):
    """Use Astra's extraction and action numbering, including fractional turns."""
    result = []
    for match in COUNT_PATTERN.finditer(sop_text):
        try:
            number = parse_number(match["count"])
            if match["half"]:
                number += Fraction(1, 2)
        except (KeyError, ValueError, ZeroDivisionError):
            continue
        if number.denominator != 1 and match["unit"] != "圈":
            continue
        start = max(sop_text.rfind(mark, 0, match.start()) for mark in "。；;\n") + 1
        ends = [sop_text.find(mark, match.end()) for mark in "。；;\n"]
        end = min((position for position in ends if position >= 0), default=len(sop_text))
        clause = sop_text[start:end]
        nested = (match[0] in {"一次", "1次"} and "每遍" in clause
                  and any(r["sop_clause"] == clause.strip() and r["target_phrase"].endswith("遍")
                          for r in result))
        if not nested:
            result.append(dict(action_id=f"C{len(result) + 1}", sop_clause=clause.strip(),
                               target_count=int(number) if number.denominator == 1 else float(number),
                               target_phrase=match[0], blind_clause=blind_clause(clause, match.start() - start)))
    return result


def count_verdict(requirement, observed):
    """Validate the Astra quantity domain and decide compliance outside the model."""
    if observed is None:
        return "uncertain", None
    target = requirement["target_count"]
    turns = requirement.get("target_phrase", "").endswith(("圈", "圈半"))
    fractional = turns and target % 1 != 0
    if turns and not fractional and type(observed) is float and observed.is_integer():
        observed = int(observed)
    valid_types = (int, float) if fractional else (int,)
    if type(observed) not in valid_types or observed < 0 or not math.isfinite(observed):
        raise ValueError("Expected a nonnegative integer count or a number for a fractional-turn action")
    equal = math.isclose(observed, target, rel_tol=0, abs_tol=1e-6) if fractional else observed == target
    return ("pass" if equal else "fail"), observed


def count_location_candidates(requirements, locations, labels, events, final_omission, observed_actions):
    """Apply Astra's first-pass screening to the Qwen core indexes."""
    def step_key(step):
        return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", step or "").casefold())

    omitted = {step_key(item["sop_step"]) for item in final_omission["missing_steps"]}
    wrong_object = {row["l2_index"] for row in labels if row["object"]["object_error"] == 1}
    object_errors_by_step = {}
    for event in events:
        if event["error_type"] == "object_error" and event["anchor"].startswith("L2-"):
            index = int(event["anchor"].removeprefix("L2-"))
            for field in ("sop_step", "expected"):
                object_errors_by_step.setdefault(step_key(event[field]), set()).add(index)
    observed = {}
    for action in observed_actions:
        if action["status"] in {"in_progress", "completed"} and action["l2_index"] not in wrong_object:
            observed.setdefault(step_key(action["sop_step"]), set()).add(action["l2_index"])

    recoverable, blocked = {}, set()
    for item in requirements:
        action_id = item["action_id"]
        step = step_key(item["sop_clause"])
        indexes = locations[action_id]
        supported = observed.get(step, set())
        has_matching_object_error = bool(object_errors_by_step.get(step, set()).intersection(indexes))
        if has_matching_object_error or (step in omitted and not supported.intersection(indexes)):
            locations[action_id] = []
            blocked.add(action_id)
        if not indexes and step not in omitted and supported:
            recoverable[action_id] = supported
    return recoverable, blocked
