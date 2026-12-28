"""Teacher history, fixed count inputs, independent failures, and report provenance."""
import copy
import json
from pathlib import Path
import sys
import os
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_v5_teacher as teacher
import evaluate_v4_episodes as shared
import qwen_protocol as qwen


def records():
    window = dict(subtask_checks=[dict(subtask_index=2, **{k: {'label': 0} for k in qwen.CHECKS})],
        count_locations=[dict(action_id='C1', subtask_indexes=[2])], final_omission=None,
        observed_actions=[dict(subtask_index=2, action='CURRENT_TEACHER_ANSWER', sop_step=None, status='completed')])
    count = {'counts': [{'action_id': 'C1', 'observed_count': 2, 'evidence': 'CURRENT_TEACHER_COUNT_ANSWER'}]}
    result = []
    for number, answer in enumerate([window, count], 1):
        content = (qwen.MARKER + '\n' + shared.HISTORY_START + '[{"action":"PRIOR_ASTRA_HISTORY"}]'
                   + shared.HISTORY_END) if number == 1 else 'ARCHIVED_COUNT_OBSERVATION_PROMPT'
        result.append(dict(row=number, sample_sha256=str(number),
            manifest=dict(episode_raw_id=111, kind='window' if number == 1 else 'count_review',
                          window_index=1, action_id='C1', required_count=2, core_l2_indexes=[2]),
            sample=dict(messages=[dict(role='user', content=content),
                                  dict(role='assistant', content=json.dumps(answer))], images=[])))
    return result


def swift_stub():
    return types.SimpleNamespace(InferRequest=lambda **kw: types.SimpleNamespace(**kw),
                                 RequestConfig=lambda **kw: types.SimpleNamespace(**kw))


class Engine:
    def __init__(self, invalid_first=False):
        self.requests = []
        self.invalid_first = invalid_first

    def infer(self, batch, request_config):
        self.requests.extend(copy.deepcopy(batch))
        source = records()[len(self.requests)-1]
        raw = 'invalid' if self.invalid_first and len(self.requests) == 1 else source['sample']['messages'][-1]['content']
        return [types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=raw), finish_reason='stop')])]


class TeacherEvaluationTests(unittest.TestCase):
    def test_cloud_preview_pins_four_gpus_and_teacher_entrypoint(self):
        repo = Path(__file__).resolve().parents[1]
        if not (repo/'data/fine_label_v5_eval_20261203/bundle.json').exists():
            self.skipTest('v5 bundle not mounted')
        env = {k: v for k, v in os.environ.items() if not k.startswith('BAIGE_')}
        env['DRY_RUN'] = '1'
        plan = json.loads(subprocess.check_output(['bash', 'scripts/submit_baige_train.sh',
            'eval-v5-rank16-teacher'], cwd=repo, env=env, text=True))
        self.assertFalse(plan['submitted'])
        self.assertEqual(plan['gpus'], 4)
        self.assertEqual(plan['evaluation']['protocol'], teacher.PROTOCOL)
        self.assertTrue(plan['evaluation']['teacher_history_used'])
        self.assertTrue(plan['evaluation']['checkpoint'].endswith('checkpoint-1407'))
        self.assertIn('exec bash scripts/run_v5_teacher_evaluation.sh', plan['command'])

    def test_request_retains_teacher_history_and_excludes_current_answer(self):
        row = records()[0]
        inputs = teacher.request_inputs(row)
        self.assertEqual(inputs['messages'], row['sample']['messages'][:-1])
        self.assertIn('PRIOR_ASTRA_HISTORY', str(inputs))
        self.assertNotIn('CURRENT_TEACHER_ANSWER', str(inputs))
        inputs['messages'][0]['content'] = 'changed'
        self.assertNotEqual(inputs['messages'], row['sample']['messages'][:-1])

    def test_count_uses_archived_prompt_and_images_and_derives_verdict(self):
        row = records()[1]
        row['sample']['images'] = ['ARCHIVED_COUNT_SHEET.jpg']
        engine = Engine()
        # This engine must return the count answer on its first call.
        engine.infer = lambda batch, request_config: [types.SimpleNamespace(choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content=row['sample']['messages'][-1]['content']), finish_reason='stop')])]
        with patch.dict(sys.modules, {'swift.infer_engine': swift_stub()}):
            result = teacher.run_record(row, engine, 8192)
        self.assertTrue(result['valid'])
        self.assertEqual(result['input_messages'], row['sample']['messages'][:-1])
        self.assertEqual(result['input_images'], ['ARCHIVED_COUNT_SHEET.jpg'])
        self.assertEqual(result['prediction']['counts'][0]['verdict'], 'pass')
        self.assertTrue(result['teacher_history_used'])

    def test_invalid_window_does_not_skip_count_and_report_is_teacher_conditioned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = types.SimpleNamespace(output_dir=root, worker_index=0, model='model',
                                         adapter=root/'checkpoint', max_new_tokens=8192)
            group = {111: records()}
            plan = dict(workers=[dict(episode_ids=[111])], cohorts={'cross_version': [111]},
                        input_policy='Exact SFT validation inputs')
            engine = Engine(invalid_first=True)
            with patch.dict(sys.modules, {'swift.infer_engine': swift_stub()}), patch('evaluate.load_engine', return_value=engine):
                teacher.worker(args, group, plan)
            self.assertEqual(len(engine.requests), 2)
            self.assertTrue(all(len(r.messages) == 1 for r in engine.requests))
            saved = teacher.committed(root, 111, group[111])
            self.assertFalse(saved['predictions'][0]['valid'])
            self.assertTrue(saved['predictions'][1]['valid'])
            with patch('evaluate.load_engine') as loader:
                teacher.worker(args, group, plan)
                loader.assert_not_called()
            teacher.merge(args, group, plan)
            metrics = shared.read(root / 'metrics.json')
            self.assertEqual(metrics['generated_quality']['expected_requests'], 2)
            self.assertEqual(metrics['generated_quality']['valid_requests'], 1)
            self.assertTrue(metrics['teacher_history_used'])
            self.assertEqual(metrics['generated_quality']['metrics']['object.object_error']['invalid_or_missing'], 1)
            html = (root / 'semantic_review.html').read_text()
            self.assertIn('Astra 教师历史', html)
            self.assertNotIn('跨窗口只传递模型生成的 observed_actions', html)
            self.assertTrue(all(x['teacher_history_used'] for x in shared.rows(root/'semantic_review.jsonl')))
            (root / 'episodes/111/calls.jsonl').write_text('tampered')
            with self.assertRaisesRegex(ValueError, 'Invalid teacher-history episode commit'):
                teacher.committed(root, 111, group[111])

    def test_four_shards_cover_all_episodes_once(self):
        groups = {i: records() * (i % 3 + 1) for i in range(25)}
        shards = shared.partition(groups)
        ids = [eid for shard in shards for eid in shard]
        self.assertEqual(len(shards), 4)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), set(groups))

    def test_infrastructure_error_propagates_without_committing_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = types.SimpleNamespace(output_dir=root, worker_index=0, model='model',
                                         adapter=root/'checkpoint', max_new_tokens=8192)
            engine = types.SimpleNamespace(infer=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('GPU_FAILURE')))
            with patch.dict(sys.modules, {'swift.infer_engine': swift_stub()}), patch('evaluate.load_engine', return_value=engine):
                with self.assertRaisesRegex(RuntimeError, 'GPU_FAILURE'):
                    teacher.worker(args, {111: records()}, {'workers': [{'episode_ids': [111]}]})
            self.assertIsNone(teacher.committed(root, 111, records()))


if __name__ == '__main__':
    unittest.main()
