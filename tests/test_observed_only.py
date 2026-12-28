"""Regression checks for the new training/inference handoff and count semantics."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import experiment_protocol as protocol
import predict_episode as production
from build_dataset import DEFAULT_TEACHER_REPO
from test_episode_evaluation import window_answer
from window_inputs import split_window, teacher_modules


class ObservedOnlyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = teacher_modules(DEFAULT_TEACHER_REPO)
        cls.schema = cls.upstream[-1]

    def test_five_labels_and_strict_action_validation(self):
        original = window_answer(1)
        answer = protocol.stage_one_answer(original)
        parsed = protocol.parse_stage_one(self.schema, answer, [1], 0, 2, False, {"C1"}, 0, 2, {1: (0, 2)})
        self.assertNotIn("last_action", parsed)
        self.assertNotIn("wrong_count", parsed["l2_labels"][0]["sop"])
        self.assertIn("last_action", original)
        invalid = copy.deepcopy(answer)
        invalid["observed_actions"][0]["time_s"] = 10
        with self.assertRaises(ValueError):
            protocol.parse_stage_one(self.schema, invalid, [1], 0, 2, False, {"C1"}, 0, 2, {1: (0, 2)})

    def test_stage_one_rejects_legacy_supervision(self):
        answer = protocol.stage_one_answer(window_answer(1))
        for mutated in (dict(answer, last_action="legacy"), copy.deepcopy(answer)):
            if "last_action" not in mutated:
                mutated["l2_labels"][0]["sop"]["wrong_count"] = "unknown"
            with self.assertRaises(ValueError):
                protocol.parse_stage_one(self.schema, mutated, [1], 0, 2, False, {"C1"}, 0, 2, {1: (0, 2)})

    def test_cap_and_core_count_preserve_long_single_l2(self):
        events = [{"index": i, "start_s": (i - 1) * 10, "end_s": i * 10} for i in range(1, 9)]
        old = {"core_l2_indexes": list(range(1, 9)), "start_s": 0, "end_s": 80,
               "core_start_s": 0, "core_end_s": 80, "shown_l2_indexes": list(range(1, 9))}
        windows = list(split_window(old, events, max_core_l2=4, cap_seconds=60))
        self.assertEqual([w["core_l2_indexes"] for w in windows], [list(range(1, 5)), list(range(5, 9))])
        self.assertEqual(len(list(split_window(old, events))), 1)
        events = [{"index": 1, "start_s": 0, "end_s": 163.4}]
        old.update(core_l2_indexes=[1], end_s=163.4)
        self.assertEqual(list(split_window(old, events, max_core_l2=4, cap_seconds=60)), [old])

    def test_only_actual_dense_review_creates_count_labels(self):
        labels = [window_answer(i)["l2_labels"][0] for i in (1, 2)]
        events = [{"index": i, "start_s": (i - 1) * 2, "end_s": i * 2} for i in (1, 2)]
        req = [{"action_id": "C1", "sop_clause": "擦两次", "target_phrase": "2次"},
               {"action_id": "C2", "sop_clause": "按两次", "target_phrase": "2次"}]
        locations = {"C1": [1], "C2": []}
        counts = {"C1": {"verdict": "pass", "observed_count": 2, "evidence": "two"},
                  "C2": {"verdict": "uncertain", "observed_count": None, "evidence": "unlocated"}}
        errors = []
        protocol.apply_reviewed_counts(self.schema, labels, errors, req, locations, counts, events, {"C1"})
        self.assertEqual([r["sop"]["wrong_count"] for r in labels], [0, "not_applicable"])
        protocol.apply_reviewed_counts(self.schema, labels, [], req, locations, counts, events, set())
        self.assertEqual([r["sop"]["wrong_count"] for r in labels], ["not_applicable"] * 2)
        counts["C1"]["verdict"] = "uncertain"
        counts["C1"]["observed_count"] = None
        protocol.apply_reviewed_counts(self.schema, labels, [], req, locations, counts, events, {"C1"})
        self.assertEqual(labels[0]["sop"]["wrong_count"], "unknown")
        locations["C1"] = [1, 2]
        counts["C1"].update(verdict="fail", observed_count=3)
        errors = []
        protocol.apply_reviewed_counts(self.schema, labels, errors, req, locations, counts, events, {"C1"})
        self.assertEqual([r["sop"]["wrong_count"] for r in labels], ["not_applicable", 1])
        self.assertEqual(errors[0]["anchor"], "L2-02")
        self.assertTrue(labels[1]["reasons"]["sop"]["wrong_count"])

    def test_unreviewed_count_keeps_episode_uncertain_without_label(self):
        events = [{"index": 1, "start_s": 0, "end_s": 2}]
        answer = protocol.stage_one_answer(window_answer(2, own=True))
        answer["l2_labels"][0]["l2_index"] = 1
        answer["observed_actions"][0].update(l2_index=1, time_s=1)
        answer["count_locations"] = [{"action_id": "C1", "l2_indexes": []}]
        window = {"index": 1, "core_l2_indexes": [1], "start_s": 0, "end_s": 2,
                  "core_start_s": 0, "core_end_s": 2}
        inputs = [(window, [{"text": "{{OBSERVED_ACTIONS_HANDOFF}}"}], [])]
        req = [{"action_id": "C1", "sop_clause": "擦两次", "target_phrase": "2次"}]
        counts = {"C1": {"verdict": "uncertain", "observed_count": None, "evidence": "unlocated"}}
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(production, "prepare_episode_inputs", return_value=iter(inputs)), \
                patch.object(production, "review_counts", return_value=counts), \
                patch.object(self.upstream[3], "count_requirements", return_value=req):
            path = Path(temp) / "result.json"
            production.predict_episode(Path(temp), {"episode_raw_id": 1, "sop": "擦碗"}, events, {}, "", path,
                                       lambda *args: answer, self.upstream, protocol=protocol.PROTOCOL)
            result = json.loads(path.read_text())
        self.assertEqual(result["l2_labels"][0]["sop"]["wrong_count"], "not_applicable")
        self.assertEqual(result["prediction"]["sop_execution_correctness"]["overall"], "uncertain")

    def test_closed_loop_uses_only_model_observations(self):
        events = [{"index": i, "start_s": (i - 1) * 2, "end_s": i * 2} for i in (1, 2)]
        prompts = []
        def prepared(*args, **kwargs):
            self.assertEqual(kwargs["protocol"], protocol.PROTOCOL)
            for i in (1, 2):
                start, end = (i - 1) * 2, i * 2
                yield ({"index": i, "core_l2_indexes": [i], "start_s": start, "end_s": end,
                        "core_start_s": start, "core_end_s": end},
                       [{"text": f"Call {i}; Previous window's last visible core action: "
                                  "{{PREVIOUS_CORE_ACTION}}. {{OBSERVED_ACTIONS_HANDOFF}}"}], [])
        def infer(content, images):
            prompts.append(content)
            answer = protocol.stage_one_answer(window_answer(len(prompts), own=True))
            answer["count_locations"] = []
            return answer
        with tempfile.TemporaryDirectory() as temp, patch.object(production, "prepare_episode_inputs", prepared), \
                patch.object(self.upstream[3], "count_requirements", return_value=[]):
            path = Path(temp) / "result.json"
            production.predict_episode(Path(temp), {"episode_raw_id": 1, "sop": "擦碗"}, events, {}, "", path,
                                       infer, self.upstream, protocol=protocol.PROTOCOL)
            result = json.loads(path.read_text())
        self.assertNotIn("MODEL_ACTION_1", prompts[0])
        self.assertIn("MODEL_ACTION_1", prompts[1])
        self.assertNotIn("MODEL_LAST", prompts[1])
        self.assertNotIn("{{", prompts[1])
        self.assertEqual([r["sop"]["wrong_count"] for r in result["l2_labels"]], ["not_applicable"] * 2)
        self.assertNotIn("wrong_count", result["windows"][0]["prediction"]["l2_labels"][0]["sop"])


if __name__ == "__main__":
    unittest.main()
