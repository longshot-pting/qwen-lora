"""CPU checks for model-history feedback, episode isolation and count routing."""
import copy
import hashlib
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_episode_comparison as evaluation
import predict_episode as production
from compare_quality import load_predictions
from window_inputs import teacher_modules
from build_dataset import DEFAULT_TEACHER_REPO


def window_answer(index, own=False):
    final = index == 2
    located = index == (2 if own else 1)
    return {
        "l2_labels": [{"l2_index": index,
                       "object": {"object_error": 0, "object_visible": 0},
                       "sop": {"wrong_order": 0, "wrong_execution": 0,
                               "wrong_count": "unknown" if located else "not_applicable", "extra_action": 0},
                       "reasons": {"object": {"object_error": None, "object_visible": None},
                                   "sop": {"wrong_order": None, "wrong_execution": None,
                                           "wrong_count": None, "extra_action": None}}}],
        "error_events": [], "count_locations": [{"action_id": "C1", "l2_indexes": [index] if located else []}],
        "last_action": None if final else ("MODEL_LAST" if own else "TEACHER_LAST"),
        "observed_actions": [{"l2_index": index, "time_s": index * 2 - 1,
                              "action": f"MODEL_ACTION_{index}" if own else "TEACHER_ONLY",
                              "sop_step": "擦碗", "status": "completed"}],
        "final_omission": {"label": 0, "reason": None, "missing_steps": [], "unfinished_actions": []} if final else None,
    }


class FakeEngine:
    def __init__(self, fail_episode=None, need_recovery=False):
        self.requests = []
        self.fail_episode = fail_episode
        self.need_recovery = need_recovery

    def infer(self, requests, request_config):
        request = requests[0]
        self.requests.append(request)
        content = request.messages[0]["content"]
        eid = int(re.search(r"/episodes/(\d+)/", request.images[0]).group(1))
        kind, identity = evaluation.request_kind(content)
        if eid == self.fail_episode and kind == "window" and identity == 1:
            raw = "not JSON"
        elif kind == "window":
            answer = window_answer(identity, own=True)
            if self.need_recovery:
                answer["count_locations"][0]["l2_indexes"] = []
                answer["l2_labels"][0]["sop"]["wrong_count"] = "not_applicable"
            raw = json.dumps(answer)
        elif kind == "recovery":
            raw = json.dumps({"count_locations": [{"action_id": "C1", "l2_indexes": [2] if "JUDGE L2-02" in content else []}]})
        else:
            raw = json.dumps({"counts": [{"action_id": "C1", "verdict": "pass", "observed_count": 2,
                                          "evidence": "Two complete cycles."}]})
        return [types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=raw), finish_reason="stop")])]


class EpisodeEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = teacher_modules(DEFAULT_TEACHER_REPO)

    def run_worker(self, folder, fail_episode=None, need_recovery=False):
        groups, catalog = {}, {}
        for eid in (111, 222):
            records = []
            for index in (1, 2, 3):
                number = len(groups) * 3 + index
                is_window = index < 3
                answer = window_answer(index) if is_window else {"counts": [{
                    "action_id": "C1", "verdict": "pass", "observed_count": 2, "evidence": "Teacher reference."}]}
                sample = {"messages": [{"role": "user", "content": "TEACHER_ONLY"},
                                        {"role": "assistant", "content": json.dumps(answer)}], "images": []}
                records.append({"row": number, "manifest": {"kind": "window" if is_window else "count_review",
                                "window_index": index, "action_id": "C1"}, "sample": sample,
                                "sample_sha256": hashlib.sha256(str(number).encode()).hexdigest()})
            groups[eid] = records
            catalog[eid] = {"episode_dir": folder, "episode": {"episode_raw_id": eid, "sop": "擦碗"},
                            "events": [{"index": i, "start_s": (i - 1) * 2, "end_s": i * 2} for i in (1, 2)],
                            "videos": {k: folder / f"{k}.mp4" for k in ("scene", "left", "right")}}
        ids_file = folder / "ids.json"
        ids_file.write_text("[111,222]")
        args = types.SimpleNamespace(model="fake", adapter=folder / "adapter", output_dir=folder,
                                     worker_name="baseline", worker_number=0, episode_ids_file=ids_file,
                                     max_new_tokens=8192, image_max_token_num=256, teacher_repo=DEFAULT_TEACHER_REPO)
        engine, routed = FakeEngine(fail_episode, need_recovery), []

        def prepared(episode_dir, episode, events, videos, template, work, upstream):
            image = folder / "episodes" / str(episode["episode_raw_id"]) / "frame.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(b"fixture")
            for index in (1, 2):
                window = {"index": index, "core_l2_indexes": [index], "start_s": (index - 1) * 2,
                          "end_s": index * 2, "core_start_s": (index - 1) * 2, "core_end_s": index * 2}
                prompt = f"Call {index}; history: {{{{OBSERVED_ACTIONS_HANDOFF}}}}"
                if index == 2:
                    prompt += " previous: {{PREVIOUS_CORE_ACTION}}"
                yield window, [{"text": prompt}, {"inlineData": None}], [str(image)]

        def prepare_count(videos, requirements, windows, output, **kwargs):
            routed.append(copy.deepcopy(windows))
            output.mkdir(parents=True, exist_ok=True)
            (output / "sheet_C1_001.jpg").write_bytes(b"count fixture")
            return ({"contents": [{"parts": [{"text": "Review only the execution counts\n- C1: 擦碗"},
                                               {"inlineData": None}]}]}, {"windows": [{"sheet_count": 1}]})

        fake_swift = types.SimpleNamespace(
            InferRequest=lambda **kw: types.SimpleNamespace(**kw),
            RequestConfig=lambda **kw: types.SimpleNamespace(**kw))
        requirement = {"action_id": "C1", "target_count": 2, "sop_clause": "擦碗", "target_phrase": "2个来回"}
        sop, pipeline = self.upstream[2:4]
        with patch.dict(sys.modules, {"swift.infer_engine": fake_swift}), \
                patch.object(evaluation, "load_engine", return_value=engine), \
                patch.object(production, "prepare_episode_inputs", side_effect=prepared), \
                patch.object(pipeline, "count_requirements", return_value=[requirement]), \
                patch.object(sop, "prepare_count_review", side_effect=prepare_count), \
                patch.object(sop, "duration", return_value=20):
            evaluation.evaluate_worker(args, groups, catalog, self.upstream)
        rows = [json.loads(l) for l in (folder / "baseline.worker0.jsonl").read_text().splitlines()]
        return engine, routed, rows, groups

    def test_own_history_reset_and_own_count_locations(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, routed, rows, _ = self.run_worker(Path(tmp))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row["valid"] for row in rows))
            self.assertEqual([w[0]["l2_indexes"] for w in routed], [[2], [2]])
            first = [r.messages[0]["content"] for r in engine.requests if "Call 1;" in r.messages[0]["content"]]
            second = [r.messages[0]["content"] for r in engine.requests if "Call 2;" in r.messages[0]["content"]]
            self.assertEqual(len(first), 2)
            self.assertTrue(all("history: []" in text and "MODEL_ACTION" not in text for text in first))
            self.assertTrue(all("MODEL_ACTION_1" in text and "MODEL_LAST" in text for text in second))
            self.assertTrue(all("TEACHER_ONLY" not in r.messages[0]["content"] for r in engine.requests))
            for row in rows:
                self.assertEqual(row["protocol"], evaluation.PROTOCOL)
                self.assertTrue(all(Path(path).is_file() for path in row["input_images"]))

    def test_invalid_episode_blocks_dependents_but_next_episode_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, routed, rows, groups = self.run_worker(Path(tmp), fail_episode=111)
            self.assertEqual([r["valid"] for r in rows], [False, False, False, True, True, True])
            self.assertEqual(rows[0]["raw"], "not JSON")
            self.assertEqual(rows[1]["finish_reason"], "not_run_dependency_failure")
            self.assertEqual(len(engine.requests), 4)
            self.assertEqual(len(routed), 1)
            refs = [json.loads(r["sample"]["messages"][-1]["content"]) for records in groups.values() for r in records]
            hashes = [r["sample_sha256"] for records in groups.values() for r in records]
            predictions = load_predictions(Path(tmp) / "baseline.worker0.jsonl", refs, hashes)
            self.assertTrue(all("error" in predictions[i] for i in (1, 2, 3)))
            self.assertTrue(all("answer" in predictions[i] for i in (4, 5, 6)))

    def test_episode_partition_never_splits_or_duplicates(self):
        groups = {i: [{"sample": {"images": ["x"] * i, "messages": [{"content": "target"}]}}]
                  for i in range(1, 12)}
        shards = evaluation.partition(groups)
        self.assertFalse(set(shards[0]) & set(shards[1]))
        self.assertEqual(set(shards[0]) | set(shards[1]), set(groups))

    def test_missing_count_locations_use_model_visual_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine, routed, rows, _ = self.run_worker(Path(tmp), need_recovery=True)
            self.assertTrue(all(row["valid"] for row in rows))
            self.assertEqual([w[0]["l2_indexes"] for w in routed], [[2], [2]])
            recovery = [r for r in engine.requests if r.messages[0]["content"].startswith("Locate the listed")]
            self.assertEqual(len(recovery), 4)
            self.assertTrue(all("TEACHER_ONLY" not in r.messages[0]["content"] for r in engine.requests))

    def test_pipeline_schema_failure_cannot_be_rescored_as_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            answer = window_answer(1)
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps({"row": 1, "sample_sha256": "fingerprint", "raw": json.dumps(answer),
                                        "pipeline_error": "Observed action time outside its L2"}) + "\n")
            predictions = load_predictions(path, [answer], ["fingerprint"])
            self.assertEqual(predictions[1]["decisions"], {})
            self.assertIn("outside its L2", predictions[1]["error"])

    def test_request_routing_distinguishes_recovery_and_count(self):
        self.assertEqual(evaluation.request_kind("Call 3; window"), ("window", 3))
        self.assertEqual(evaluation.request_kind("Locate the listed SOP actions\n- C2: action"), ("recovery", ["C2"]))
        self.assertEqual(evaluation.request_kind("Review only the execution counts\n- C1: action"), ("count", ["C1"]))


if __name__ == "__main__":
    unittest.main()
