"""Cross-repository contract and end-to-end tests for the shared wire protocol."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import hashlib
import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_dataset import DEFAULT_TEACHER_REPO
from window_inputs import teacher_modules, window_parts, request_content, bind_handoff
import predict_episode as production

UPSTREAM = teacher_modules(DEFAULT_TEACHER_REPO)
import qwen_protocol as shared
import qwen_prompt_builders as qwen_prompts


def answer(index=1, final=False):
    return {"subtask_checks": [{"subtask_index": index,
            **{k: {"label": 0} for k in shared.CHECKS}}],
            "count_locations": [],
            "observed_actions": [{"subtask_index": index,
                "action": "Moved the bowl", "sop_step": None, "status": "completed"}],
            "final_omission": {"label": 0, "reason": None, "missing_steps": [],
                               "unfinished_actions": []} if final else None}


class SharedProtocolTests(unittest.TestCase):
    def test_training_contract_is_local_and_checkpoint_sources_are_saved(self):
        from subtask_dataset import check, pin_training, DEFAULT_OUTPUT
        if not DEFAULT_OUTPUT.is_dir():
            self.skipTest('Qwen dataset is not present')
        from bench import subtask_protocol as astra
        with patch.object(astra, 'contract', side_effect=AssertionError('Read Astra while checking training')):
            self.assertEqual(check(DEFAULT_OUTPUT, Path('/missing/astra'))['prompt_owner'], 'qwen')
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                pin_training(DEFAULT_OUTPUT, Path('/missing/astra'), out)
                self.assertEqual(json.loads((out/'prompt_contract.json').read_text()), shared.contract())
                self.assertEqual((out/'qwen_prompt_sources/prompts/qwen_subtask_checks_v2.md').read_bytes(),
                                 shared.TEMPLATE.read_bytes())
                (out/'prompt_contract.json').write_text('{"owner":"other"}')
                with self.assertRaisesRegex(ValueError, 'different prompt contract'):
                    pin_training(DEFAULT_OUTPUT, Path('/missing/astra'), out)

    def test_astra_changes_do_not_affect_qwen_prompt_or_contract(self):
        from bench import subtask_protocol as astra
        before = shared.contract()
        with patch.object(astra, 'TEMPLATE', Path('/unavailable/astra_prompt.md')), \
             patch.object(astra, 'contract', side_effect=AssertionError('Qwen read Astra contract')), \
             patch.object(UPSTREAM[2], 'count_review_prompt', side_effect=AssertionError('Qwen read Astra count prompt')):
            self.assertEqual(shared.contract(), before)
            value = answer()
            parsed = shared.parse_window(value, [1], 0, 1, False, set(), 0, 1, {1: (0, 1)})
            self.assertEqual(shared.to_wire(parsed), value)
            requirements = qwen_prompts.count_requirements('擦拭两次')
            windows = [{'action_id': 'C1', 'start_s': 0, 'end_s': 2}]
            backend = types.SimpleNamespace(
                extract_window_samples=lambda path, times, folder: [Path('frame.jpg')] * len(times),
                contact_sheet=lambda points, stamps, width: b'fixture-sheet')
            with tempfile.TemporaryDirectory() as tmp:
                request, sampling = qwen_prompts.prepare_count_review({k: Path(k + '.mp4') for k in qwen_prompts.CAMERAS}, requirements, windows, Path(tmp),
                    fps=4, max_request_bytes=1000000, cycle_units=True, motion_proxy_inference=True,
                    protocol=shared.PROTOCOL, video_backend=backend)
            self.assertIn('“下/次” means individual repetitions', request['contents'][0]['parts'][0]['text'])
            self.assertEqual(sampling['windows'][0]['action_id'], 'C1')

    def test_full_multimodal_prompt_and_handoff_match(self):
        l2, _, sop, pipeline, _ = UPSTREAM
        events = [{"index": i, "start_s": i - 1, "end_s": i} for i in (1, 2)]
        window = shared.plan_windows(events)[0]
        template = qwen_prompts.template_for(shared.TEMPLATE.read_text(), [])
        prompt = qwen_prompts.window_prompt(template, "Move the bowl.", events, window, [0, .5, 1, 1.5],
                                  include_descriptions=False, three_views=True)
        self.assertNotIn("L2", prompt)
        self.assertNotIn("Sampling timestamps", prompt)
        self.assertNotIn("wrong_count", prompt)
        self.assertIn("0.500 seconds apart", prompt)
        self.assertIn("Allow natural occlusion", prompt)
        self.assertNotIn("last_action", prompt)
        self.assertNotIn("time_s", prompt)
        teacher, _ = pipeline.inference_request({"contents": [{"parts": [{"text": prompt}]}]},
                                                None, [], 1000000)
        qwen_prompt = bind_handoff(prompt, None, [])
        self.assertEqual(teacher["contents"][0]["parts"][0]["text"], qwen_prompt)
        teacher_parts = sop.make_request(qwen_prompt, b"first", [b"sheet"], b"last", [0, .5, 1, 1.5])["contents"][0]["parts"]
        qwen_parts = window_parts(qwen_prompt, [(None, [0, .5, 1, 1.5], None, None)])
        self.assertEqual(request_content(teacher_parts), request_content(qwen_parts))
        self.assertEqual(len([p for p in teacher_parts if "inlineData" in p]), 3)
        second = shared.plan_windows(events, max_core=1)[1]
        prompt = qwen_prompts.window_prompt(template, "Move the bowl.", events, second, [0, .5, 1, 1.5],
                                  include_descriptions=False, three_views=True)
        history = [{'window_index': 1, 'l2_index': 1, 'time_s': .5, 'action': 'Moved the bowl',
                    'sop_step': None, 'status': 'completed'}]
        teacher, _ = pipeline.inference_request({'contents': [{'parts': [{'text': prompt}]}]},
                                                None, history, 1000000)
        qwen_prompt = bind_handoff(prompt, None, history)
        self.assertEqual(teacher['contents'][0]['parts'][0]['text'], qwen_prompt)
        self.assertNotIn('time_s', qwen_prompt)
        self.assertNotIn('last_action', qwen_prompt)
        self.assertNotIn('{{PREVIOUS_CORE_ACTION}}', qwen_prompt)

    def test_evidence_roundtrip_and_failure_summary(self):
        value = answer()
        for kind in shared.CHECKS:
            value["subtask_checks"][0][kind] = {"label": 1, "evidence": [
                {"expected": "A before B", "observed": "B began before A was observed"}]}
        parsed = shared.parse_window(value, [1], 0, 1, False, set(), 0, 1, {1: (0, 1)})
        self.assertEqual(shared.to_wire(parsed), value)
        self.assertNotIn("last_action", parsed)
        self.assertNotIn("time_s", parsed["observed_actions"][0])
        self.assertTrue(all(e["evidence_scope"] == "subtask_boundary" for e in parsed["error_events"]))
        self.assertEqual(UPSTREAM[-1].summarize(parsed["l2_labels"], parsed["error_events"])
                         ["target_visible"]["overall"], "fail")

    def test_rejects_removed_fields_missing_evidence_and_invalid_action(self):
        cases = []
        v = answer(); v["error_events"] = []; cases.append(v)
        v = answer(); v["subtask_checks"][0]["wrong_count"] = {"label": "unknown"}; cases.append(v)
        v = answer(); v["subtask_checks"][0]["wrong_order"] = {"label": 1}; cases.append(v)
        v = answer(); v["subtask_checks"][0]["wrong_order"] = {"label": 0, "evidence": []}; cases.append(v)
        v = answer(); v["subtask_checks"][0]["wrong_order"] = {"label": True}; cases.append(v)
        v = answer(); v["last_action"] = "Moved the bowl"; cases.append(v)
        v = answer(); v["observed_actions"][0]["time_s"] = .5; cases.append(v)
        v = answer(); v["observed_actions"][0]["subtask_index"] = 2; cases.append(v)
        v = answer(); v["observed_actions"][0]["status"] = "invented"; cases.append(v)
        v = answer(); v["subtask_checks"][0]["object_visible"] = {"label": 1, "evidence": [
            {"expected": "Visible", "observed": "Hidden", "start_s": 0}]}; cases.append(v)
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                shared.parse_window(value, [1], 0, 2, False, set(), 0, 1, {1: (0, 1)})

    def test_counts_and_recovery_use_subtask_names(self):
        sop = pipeline = qwen_prompts
        req = [{"action_id": "C1", "sop_clause": "Wipe twice", "target_phrase": "2 times", "target_count": 2}]
        windows = [{"action_id": "C1", "start_s": 0, "end_s": 2, "sample_times_s": [0, .5, 1, 1.5]}]
        prompt = sop.count_review_prompt(req, windows, cycle_units=True, motion_proxy_inference=True,
                                         protocol=shared.PROTOCOL)
        self.assertTrue(prompt.startswith(shared.MARKER))
        self.assertIn("infer counts from continuous hand, wrist, tool, or cloth motion", prompt)
        events = [{"index": 1, "start_s": 0, "end_s": 2}]
        request = pipeline.recovery_request("Wipe twice", req, events, {"core_l2_indexes": [1]},
                    {"contents": [{"parts": [{"text": "original"}]}], "generationConfig": {}},
                    protocol=shared.PROTOCOL)
        self.assertNotIn("L2", request["contents"][0]["parts"][0]["text"])
        found = pipeline.parse_recovery_response(production.response_envelope({"count_locations": [
            {"action_id": "C1", "subtask_indexes": [1]}]}), req, [1], protocol=shared.PROTOCOL)
        self.assertEqual(found, {"C1": [1]})

    def test_new_protocol_replays_two_windows_with_own_history(self):
        events = [{"index": i, "start_s": i - 1, "end_s": i} for i in (1, 2)]
        def prepared(*args, **kwargs):
            for i in (1, 2):
                prompt = shared.MARKER + "\n{{OBSERVED_ACTIONS_HANDOFF}}"
                yield {"index": i, "core_l2_indexes": [i], "start_s": i - 1, "end_s": i,
                       "core_start_s": i - 1, "core_end_s": i}, [{"text": prompt}], []
        seen = []
        def infer(prompt, images):
            seen.append(prompt)
            return answer(len(seen), len(seen) == 2)
        with tempfile.TemporaryDirectory() as tmp, patch.object(production, "prepare_episode_inputs", prepared):
            out = Path(tmp) / "out.json"
            production.predict_episode(Path(tmp), {"episode_raw_id": 1, "sop": "Move the bowl"},
                events, {}, "", out, infer, UPSTREAM, protocol=shared.PROTOCOL)
            result = json.loads(out.read_text())
        self.assertIn('"subtask_index": 1', seen[1])
        self.assertNotIn('"l2_index"', seen[1])
        self.assertNotIn('"time_s"', seen[1])
        self.assertNotIn('last_action', seen[1])
        self.assertEqual(result["protocol"], shared.PROTOCOL)
        self.assertEqual(result["prompt_contract"], shared.contract())

    def test_actions_preserve_within_subtask_order_and_reject_backwards_subtasks(self):
        value = answer()
        first = value['observed_actions'][0]
        value['observed_actions'].append({**first, 'action': 'Released the bowl'})
        parsed = shared.parse_window(value, [1], 0, 1, False, set(), 0, 1, {1: (0, 1)})
        self.assertEqual([a['action'] for a in parsed['observed_actions']], ['Moved the bowl', 'Released the bowl'])
        value['subtask_checks'].append({**copy.deepcopy(value['subtask_checks'][0]), 'subtask_index': 2})
        value['observed_actions'][0]['subtask_index'] = 2
        with self.assertRaisesRegex(ValueError, 'subtask order'):
            shared.parse_window(value, [1, 2], 0, 2, False, set(), 0, 2, {1: (0, 1), 2: (1, 2)})

    def test_legacy_export_drops_point_times_without_mutating_source(self):
        source = {'window_index': 1, 'l2_index': 1, 'time_s': .5,
                  'action': 'Moved the bowl', 'sop_step': None, 'status': 'completed'}
        original = copy.deepcopy(source)
        prompt = shared.bind_handoff(shared.MARKER + '\n{{OBSERVED_ACTIONS_HANDOFF}}', [source])
        self.assertNotIn('time_s', prompt)
        self.assertIn('"subtask_index": 1', prompt)
        self.assertEqual(source, original)

    def test_astra_run_saves_per_action_requests_and_native_sft_copies_them(self):
        """Exercise the real teacher orchestration/export with a fake transport."""
        from subtask_dataset import native_records
        l2, _, sop, pipeline, _ = UPSTREAM
        episode = {"episode_raw_id": 111, "annotation_collect_id": "fixture",
                   "sop": "擦杯子2次。刷盒子3次。", "target_object_label": "pass",
                   "visibility_label": "pass", "sop_label": "pass"}
        events = [{"index": 1, "start_s": 0, "end_s": 2}]
        calls = []
        from bench import subtask_protocol as astra_protocol
        saved_contract = astra_protocol.contract()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp); out = root / 'run'; bench = root / 'bench.json'
            bench.write_text(json.dumps([episode]))
            videos = {k: root / (k + '.mp4') for k in sop.CAMERAS}
            for path in videos.values():
                path.write_bytes(b'fixture-video')

            def prepare(ep, video, template, ev, folder, fp, **kw):
                window = kw['windows'][0]
                prompt = l2.window_prompt(template, ep['sop'], ev, window, [0, .5, 1, 1.5],
                                          include_descriptions=False, three_views=True)
                request = sop.make_request(prompt, b'first', [b'sheet'], b'last', [0, .5, 1, 1.5])
                directory = folder / 'windows/001'; directory.mkdir(parents=True)
                for name, data in [('first_views.jpg', b'first'), ('sheet_001.jpg', b'sheet'), ('last_views.jpg', b'last')]:
                    (directory / name).write_bytes(data)
                sampling = {**window, 'window_index': 1, 'sheet_count': 1, 'sample_times_s': [0, .5, 1, 1.5],
                            'sample_fps': 2, 'camera': list(sop.CAMERAS), 'request_bytes': len(sop.request_bytes(request))}
                sop.write_json(directory / 'sampling.json', sampling)
                return [(request, sampling)]

            def count_prepare(videos, requirements, windows, directory, **kw):
                self.assertEqual(len(requirements), 1)
                self.assertEqual(kw['protocol'], shared.PROTOCOL)
                directory.mkdir(parents=True)
                action = requirements[0]['action_id']
                (directory / f'sheet_{action}_001.jpg').write_bytes(b'count')
                sampled = [{**windows[0], 'fps': 2, 'sample_times_s': [0, .5, 1, 1.5], 'sheet_count': 1}]
                prompt = sop.count_review_prompt(requirements, sampled, cycle_units=True,
                                                 motion_proxy_inference=True, protocol=shared.PROTOCOL)
                request = {'contents': [{'role': 'user', 'parts': [{'text': prompt}, sop.image_part(b'count')]}]}
                sampling = {'windows': sampled, 'request_sha256': hashlib.sha256(sop.request_bytes(request)).hexdigest()}
                sop.write_json(directory / 'sampling.json', sampling)
                sop.write_json(directory / 'request.json', request)
                return request, sampling

            def transport(request, response_path, request_hash, model, endpoint, api_key, raw_paths, parse, **kw):
                calls.append(request)
                if 'Review only the execution counts' in request['contents'][0]['parts'][0]['text']:
                    action = response_path.parent.name
                    value = {'counts': [{'action_id': action, 'verdict': 'pass',
                             'observed_count': 2 if action == 'C1' else 3, 'evidence': 'Complete cycles observed.'}]}
                else:
                    value = answer(final=True)
                    value['count_locations'] = [{'action_id': c, 'subtask_indexes': [1]} for c in ('C1', 'C2')]
                raw = production.response_envelope(value)
                sop.write_json(response_path, raw)
                return parse(raw)

            stack.enter_context(patch.object(astra_protocol, 'contract', return_value=saved_contract))
            stack.enter_context(patch.object(l2, 'load_boundaries', return_value={'fixture': events}))
            stack.enter_context(patch.object(l2, 'prepare_windows', side_effect=prepare))
            stack.enter_context(patch.object(sop, 'load_manifest', return_value={111: videos}))
            stack.enter_context(patch.object(sop, 'duration', return_value=2))
            stack.enter_context(patch.object(sop, 'load_quickrouter_key', return_value='fixture-key'))
            stack.enter_context(patch.object(sop, 'prepare_count_review', side_effect=count_prepare))
            stack.enter_context(patch.object(pipeline, 'cached_or_request', side_effect=transport))
            stack.enter_context(patch.object(pipeline, 'fingerprint', return_value='fixture'))
            stack.enter_context(patch.object(sys, 'argv', ['benchmark', 'run', '--protocol', shared.PROTOCOL,
                                                          '--bench', str(bench), '--out', str(out), '--workers', '1']))
            self.assertEqual(pipeline.main(), 0)
            exported = list(native_records(out, bench, UPSTREAM))
            self.assertEqual(len(exported), 3)
            self.assertEqual(len(calls), 3)
            self.assertEqual(exported[0][1]['messages'][0]['content'], request_content(calls[0]['contents'][0]['parts']))
            self.assertEqual({m['kind'] for m, _ in exported}, {'window', 'count_review'})


if __name__ == "__main__":
    unittest.main()
