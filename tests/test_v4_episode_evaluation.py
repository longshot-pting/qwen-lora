"""Closed-loop history, frozen data, episode transactions and report regressions."""
import copy
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_v4_episodes as evaluation
import qwen_protocol as qwen
import qwen_prompt_builders as prompts
from build_dataset import DEFAULT_TEACHER_REPO
from window_inputs import teacher_modules


def answer(index):
    return dict(subtask_checks=[dict(subtask_index=index, **{k: {'label': 0} for k in qwen.CHECKS})],
                observed_actions=[dict(subtask_index=index, action=f'MODEL_ACTION_{index}', sop_step=None, status='completed')],
                count_locations=[dict(action_id='C1', subtask_indexes=[2] if index == 2 else [])],
                final_omission=dict(label=0, reason=None, missing_steps=[], unfinished_actions=[]) if index == 2 else None)


class V4EvaluationTests(unittest.TestCase):
    def test_scoring_uses_program_verdict_and_accepts_fractional_observation(self):
        from compare_quality import load_predictions
        observation = {'counts': [{'action_id': 'C1', 'observed_count': .25, 'evidence': 'Wrist rotation.'}]}
        reference = evaluation.count_reference(observation, {'required_count': .25, 'action_id': 'C1'})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'predictions.jsonl'
            path.write_text(json.dumps({'row': 1, 'raw': json.dumps(observation), 'prediction': reference}) + '\n')
            scored = load_predictions(path, [reference])[1]
        self.assertEqual(scored['decisions']['count.verdict', 'C1'], 'pass')
        self.assertEqual(scored['decisions']['count.observed_count', 'C1'], .25)

    def test_restores_training_hash_instead_of_edited_active_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'dataset'
            backup = source / 'manual_review_backups/time/dataset'
            backup.mkdir(parents=True)
            expected = {}
            for name in evaluation.SNAPSHOT_FILES:
                (source / name).write_text('EDITED', encoding='utf-8')
                (backup / name).write_text(name, encoding='utf-8')
                expected[name] = hashlib.sha256(name.encode()).hexdigest()
            result = evaluation.restore_inputs(source, {'dataset_sha256': expected}, root / 'frozen')
            for name in expected:
                self.assertEqual((root / 'frozen' / name).read_text(), name)
                self.assertEqual((source / name).read_text(), 'EDITED')
                self.assertEqual(result[name]['sha256'], expected[name])
            (root / 'frozen/val.jsonl').write_text('TAMPERED')
            with self.assertRaisesRegex(ValueError, 'Frozen input changed'):
                evaluation.restore_inputs(source, {'dataset_sha256': expected}, root / 'frozen')

    def test_history_replacement_is_bounded_and_fails_closed(self):
        content = ('SOP_UNCHANGED\n' + evaluation.HISTORY_START + '[{"action":"TEACHER_SECRET"}]'
                   + evaluation.HISTORY_END + '\nJUDGE Subtask-01')
        unbound = evaluation.unbind_teacher_history(content)
        bound = qwen.bind_handoff(unbound, [{'subtask_index': 1, 'action': 'MODEL'}])
        self.assertNotIn('TEACHER_SECRET', bound)
        self.assertIn('SOP_UNCHANGED', bound)
        self.assertIn('MODEL', bound)
        with self.assertRaises(ValueError):
            evaluation.unbind_teacher_history(content.replace(evaluation.HISTORY_END, ''))

    def test_four_shards_keep_episodes_whole_and_cover_once(self):
        groups = {i: [{'sample': {'images': ['image'] * (i % 5 + 1)}}] * (i % 3 + 1) for i in range(219)}
        shards = evaluation.partition(groups)
        self.assertEqual(len(shards), 4)
        flat = [eid for shard in shards for eid in shard]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), set(groups))
        self.assertTrue(all(shards))

    def run_episode(self, root, invalid=False, engine_error=False, recovery=False):
        upstream = teacher_modules(DEFAULT_TEACHER_REPO)
        records = []
        for i in (1, 2, 3):
            reference = answer(i) if i < 3 else {'counts': [{'action_id': 'C1', 'observed_count': 2, 'evidence': 'TEACHER_COUNT'}]}
            content = (f'{qwen.MARKER}\nCall {i};\n' + evaluation.HISTORY_START
                       + ('[]' if i == 1 else '[{"action":"TEACHER_ACTION"}]') + evaluation.HISTORY_END)
            meta = dict(episode_raw_id=111, kind='window' if i < 3 else 'count_review', window_index=i,
                        core_l2_indexes=[i], action_id='C1', start_s=(i-1)*2, end_s=i*2,
                        core_start_s=(i-1)*2, core_end_s=i*2, required_count=2)
            sample = dict(messages=[dict(role='user', content=content), dict(role='assistant', content=json.dumps(reference))], images=[])
            records.append(dict(row=i, manifest=meta, sample=sample, sample_sha256=str(i)))
        events = [dict(index=i, start_s=(i-1)*2, end_s=i*2) for i in (1, 2)]
        info = dict(episode=dict(episode_raw_id=111, sop='擦碗2次。'), events=events,
                    videos={k: root / (k+'.mp4') for k in ('scene', 'left', 'right')})
        args = types.SimpleNamespace(output_dir=root, max_new_tokens=8192)
        requests = []
        class Engine:
            def infer(self, batch, request_config):
                req = batch[0]
                requests.append(copy.deepcopy(req))
                content = req.messages[0]['content']
                kind, identity = evaluation.request_kind(content)
                if engine_error:
                    raise RuntimeError('GPU_FAILURE')
                if kind == 'window':
                    value = answer(identity)
                    if recovery:
                        value['count_locations'][0]['subtask_indexes'] = []
                        if identity == 2:
                            value['observed_actions'][0]['sop_step'] = '擦碗2次'
                    raw = 'not JSON' if invalid and identity == 1 else json.dumps(value)
                elif kind == 'recovery':
                    raw = json.dumps({'count_locations': [{'action_id': 'C1', 'subtask_indexes': [2] if 'Subtask-02' in content else []}]})
                else:
                    raw = json.dumps({'counts': [{'action_id': 'C1', 'observed_count': 2, 'evidence': 'MODEL_COUNT'}]})
                return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=raw), finish_reason='stop')])]
        def count_request(videos, requirements, windows, output, **kwargs):
            output.mkdir(parents=True, exist_ok=True)
            (output / 'sheet_C1_001.jpg').write_bytes(b'image')
            window = {**windows[0], 'sample_times_s': [0., .25, .5, .75]}
            prompt = prompts.count_review_prompt(requirements, [window], protocol=qwen.PROTOCOL, blind=True)
            return {'contents': [{'parts': [{'text': prompt}, {'inlineData': None}]}]}, {'windows': [{'sheet_count': 1}]}
        swift = types.SimpleNamespace(InferRequest=lambda **kw: types.SimpleNamespace(**kw), RequestConfig=lambda **kw: types.SimpleNamespace(**kw))
        with patch.dict(sys.modules, {'swift.infer_engine': swift}), \
                patch.object(prompts, 'prepare_count_review', side_effect=count_request), \
                patch.object(upstream[2], 'duration', return_value=4):
            evaluation.evaluate_episode(args, 111, records, info, Engine(), upstream)
        return records, requests

    def test_model_history_and_count_locations_drive_the_production_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, requests = self.run_episode(root)
            self.assertEqual(len(requests), 3)
            second = requests[1].messages[0]['content']
            self.assertIn('MODEL_ACTION_1', second)
            self.assertNotIn('TEACHER_ACTION', second)
            self.assertNotIn('TEACHER_COUNT', str(requests))
            self.assertNotIn('2次', requests[2].messages[0]['content'])
            self.assertTrue(all(len(r.messages) == 1 for r in requests))
            commit = evaluation.committed_episode(root / 'episodes/111', 111, records)
            self.assertEqual(commit['status'], 'completed')
            self.assertEqual(len(commit['predictions']), 3)
            self.assertEqual(commit['predictions'][-1]['prediction']['counts'][0]['observed_count'], 2)
            result = evaluation.read(root / 'episodes/111/result.json')
            self.assertEqual(result['count_locations']['C1'], [2])
            self.assertFalse(result['teacher_history_used'])
            # A completed episode may be reused only while its committed files match.
            (root / 'episodes/111/result.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Invalid committed episode'):
                evaluation.committed_episode(root / 'episodes/111', 111, records)

    def test_missing_model_locations_use_visual_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, requests = self.run_episode(root, recovery=True)
            self.assertEqual(len(requests), 4)
            calls = evaluation.rows(root / 'episodes/111/calls.jsonl')
            self.assertEqual([c['kind'] for c in calls], ['window', 'window', 'recovery', 'count'])
            self.assertIn('candidates: Subtask-02', calls[2]['input_messages'][0]['content'])
            result = evaluation.read(root / 'episodes/111/result.json')
            self.assertEqual(result['count_locations']['C1'], [2])

    def test_resume_skips_committed_episodes_before_loading_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, _ = self.run_episode(root)
            args = types.SimpleNamespace(output_dir=root, worker_index=0)
            with patch('evaluate.load_engine') as loader:
                evaluation.worker(args, {111: records}, {}, {'workers': [{'episode_ids': [111]}]})
            loader.assert_not_called()

    def test_invalid_generation_keeps_all_reference_rows_in_denominator(self):
        from compare_quality import load_predictions, summarize
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, requests = self.run_episode(root, invalid=True)
            commit = evaluation.committed_episode(root / 'episodes/111', 111, records)
            self.assertEqual(len(requests), 1)
            self.assertEqual(commit['status'], 'invalid_model_output')
            self.assertEqual([r['finish_reason'] for r in commit['predictions']],
                             ['stop', 'not_run_dependency_failure', 'not_run_dependency_failure'])
            path = root / 'predictions.jsonl'
            path.write_text(''.join(json.dumps(r)+'\n' for r in commit['predictions']))
            refs = [json.loads(r['sample']['messages'][-1]['content']) for r in records]
            report = summarize(refs, load_predictions(path, refs))
            self.assertEqual(report['expected_requests'], 3)
            self.assertEqual(report['valid_requests'], 0)
            self.assertEqual(report['metrics']['object.object_error']['total'], 2)
            self.assertEqual(report['metrics']['object.object_error']['invalid_or_missing'], 2)

    def test_infrastructure_error_does_not_commit_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, 'GPU_FAILURE'):
                self.run_episode(root, engine_error=True)
            self.assertFalse((root / 'episodes/111/evaluation.json').exists())
            calls = evaluation.rows(root / 'episodes/111/calls.jsonl')
            self.assertEqual(calls[0]['finish_reason'], 'engine_error')

    def test_full_checkpoint_review_records_model_and_uses_direct_media_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, _ = self.run_episode(root)
            args = types.SimpleNamespace(output_dir=root, adapter=None, model='/archive/checkpoint-1407')
            evaluation.merge(args, {111: records}, {})
            report = evaluation.read(root / 'metrics.json')
            self.assertEqual(report['checkpoint'], args.model)
            self.assertEqual(report['checkpoint_type'], 'full')
            self.assertFalse((root / 'review_assets').exists())
            self.assertNotIn('review_assets/', (root / 'semantic_review.html').read_text())

    def test_merge_writes_review_with_actual_model_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records, requests = self.run_episode(root)
            args = types.SimpleNamespace(output_dir=root, adapter=Path('checkpoint-591'))
            evaluation.merge(args, {111: records}, {})
            report = evaluation.read(root / 'metrics.json')
            self.assertEqual(report['generated_quality']['valid_requests'], 3)
            review = evaluation.rows(root / 'semantic_review.jsonl')
            self.assertIn('MODEL_ACTION_1', str(review[1]['input_messages']))
            self.assertNotIn('TEACHER_ACTION', str(review[1]['input_messages']))
            self.assertTrue((root / 'semantic_review.html').is_file())
            (root / 'episodes/111/evaluation.json').unlink()
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                evaluation.merge(args, {111: records}, {})


if __name__ == '__main__':
    unittest.main()
