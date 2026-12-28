"""Cross-boundary label localization, unique IDs and parent aggregation."""
import copy
import json
import sys
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_dataset import DEFAULT_TEACHER_REPO
from experiment_protocol import parse_stage_one
from prepare_strict_observed_only import DEFAULT_REVIEWS, answer_for_window, load_reviews
from strict_windows import effective_timeline, merge_parent_labels, strict_window_plans
from window_inputs import teacher_modules
import predict_episode as production
from reexport_short_windows import read_rows
from prepare_strict_observed_only import DEFAULT_OUTPUT


class StrictExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reviews = load_reviews(DEFAULT_REVIEWS)
        cls.upstream = teacher_modules(DEFAULT_TEACHER_REPO)

    def case(self, eid, index):
        return json.loads((DEFAULT_REVIEWS / f"{eid}_l2_{index:02d}.source.json").read_text())

    def test_all_47_reviewed_parts_pass_full_label_and_action_schema(self):
        total = 0
        for (eid, parent), (review, _) in self.reviews.items():
            case = self.case(eid, parent)
            units, parents = effective_timeline(case["events"])
            reqs = self.upstream[3].count_requirements(case["sop"])
            for unit in parents[parent]:
                window = {"core_l2_indexes": [unit["index"]], "core_start_s": unit["start_s"],
                          "core_end_s": unit["end_s"], "start_s": max(0, unit["start_s"] - 4),
                          "end_s": min(units[-1]["end_s"], unit["end_s"] + 4)}
                answer, _ = answer_for_window(case["teacher_window_answer"], window, units, parents,
                                             self.reviews, eid, reqs, False)
                parse_stage_one(self.upstream[-1], answer, window["core_l2_indexes"], window["start_s"],
                                window["end_s"], False, {r["action_id"] for r in reqs},
                                unit["start_s"], unit["end_s"], {unit["index"]: (unit["start_s"], unit["end_s"])})
                total += 1
        self.assertEqual(total, 47)

    def test_wrong_container_spans_both_parts_visibility_is_local(self):
        for eid, parent, visibility in [(2356279, 2, [1, 0]), (2356286, 3, [1, 0]), (2356291, 3, [0, 1])]:
            review, _ = self.reviews[eid, parent]
            self.assertEqual([p["label"]["object"]["object_error"] for p in review["parts"]], [1, 1])
            self.assertEqual([p["label"]["object"]["object_visible"] for p in review["parts"]], visibility)

    def test_wrong_order_spans_folding_parts_with_local_evidence(self):
        for key in [(2235762, 5), (2384560, 2)]:
            review, _ = self.reviews[key]
            for part in review["parts"]:
                self.assertEqual(part["label"]["sop"]["wrong_order"], 1)
                evidence = [e for e in part["error_events"] if e["error_type"] == "wrong_order"]
                self.assertTrue(evidence)
                self.assertTrue(all(part["core_start_s"] <= e["evidence_start_s"] < e["evidence_end_s"] <= part["core_end_s"] for e in evidence))

    def test_longest_l2_does_not_report_completion_in_first_two_parts(self):
        review, _ = self.reviews[2235748, 4]
        self.assertEqual([p["observed_actions"][-1]["status"] for p in review["parts"]],
                         ["in_progress", "in_progress", "completed"])

    def test_count_action_locations_span_parts_without_count_targets(self):
        review, _ = self.reviews[2387430, 8]
        self.assertEqual([p["count_action_ids"] for p in review["parts"]], [["C2"], ["C2"]])
        for part in review["parts"]:
            self.assertNotIn("wrong_count", part["label"]["sop"])

    def test_virtual_ids_are_unique_contiguous_and_parent_merge_preserves_failure(self):
        case = self.case(2356279, 2)
        units, parents = effective_timeline(case["events"])
        self.assertEqual([u["index"] for u in units], list(range(1, len(units) + 1)))
        review, _ = self.reviews[2356279, 2]
        labels = []
        for unit, part in zip(parents[2], review["parts"]):
            row = copy.deepcopy(part["label"])
            row["l2_index"] = unit["index"]
            labels.append(row)
        merged = merge_parent_labels(labels, units)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["l2_index"], 2)
        self.assertEqual(merged[0]["object"], {"object_error": 1, "object_visible": 1})

    def test_exported_targets_replay_through_strict_production_pipeline(self):
        if not DEFAULT_OUTPUT.is_dir():
            self.skipTest("Run after preparing the strict80 dataset")
        groups = read_rows(DEFAULT_OUTPUT)
        for eid, parent in [(2235748, 4), (2356279, 2), (2387430, 8)]:
            case = self.case(eid, parent)
            entries = next(rows for (_, episode), rows in groups.items() if episode == eid)
            main = [(m, r) for m, r in entries if m["kind"] == "window"]
            saved_counts = {c["action_id"]: c for m, r in entries if m["kind"] == "count_review"
                            for c in json.loads(r["messages"][-1]["content"])["counts"]}
            inputs = []
            for m, r in main:
                sampling = json.loads((DEFAULT_OUTPUT / "images" / str(eid) / f"{m['window_index']:03d}" / "sampling.json").read_text())
                sampling["index"] = m["window_index"]
                content = re.sub(r"(Actual actions observed in earlier core windows,.*?:\n).*?(\n\nL2 time boundaries)",
                                 r"\1{{OBSERVED_ACTIONS_HANDOFF}}\2", r["messages"][0]["content"], flags=re.S)
                inputs.append((sampling, [{"text": content}], r["images"]))
            position = 0
            def infer(content, images):
                nonlocal position
                reference = main[position][1]
                self.assertEqual(content, reference["messages"][0]["content"])
                self.assertEqual(images, reference["images"])
                position += 1
                return json.loads(reference["messages"][-1]["content"])
            def review_counts(requirements, *args, reviewed, **kwargs):
                reviewed.update(saved_counts)
                return {r["action_id"]: saved_counts.get(r["action_id"], {"action_id": r["action_id"],
                        "verdict": "uncertain", "observed_count": None, "evidence": "No saved review"})
                        for r in requirements}
            with tempfile.TemporaryDirectory() as tmp, \
                    patch.object(production, "prepare_episode_inputs", return_value=iter(inputs)), \
                    patch.object(production, "review_counts", side_effect=review_counts):
                path = Path(tmp) / "result.json"
                production.predict_episode(Path(tmp), {"episode_raw_id": eid, "sop": case["sop"]},
                                           case["events"], {}, "", path, infer, self.upstream,
                                           protocol="observed_only_v2")
                result = json.loads(path.read_text())
            self.assertEqual(position, len(main))
            self.assertEqual(len(result["original_l2_labels"]), len(case["events"]))
            self.assertEqual(result["count_reviewed_action_ids"], sorted(saved_counts))


if __name__ == "__main__":
    unittest.main()
