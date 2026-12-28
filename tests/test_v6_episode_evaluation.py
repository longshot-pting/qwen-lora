"""Window scoring, core evidence, closed-loop history and count recovery regressions."""
import copy
import functools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import qwen_window_protocol as window
import v6_episode_evaluation as v6
import evaluate_v4_episodes as shared
from aggregate_window_labels import aggregate_answer
from compare_quality import summarize
import test_v4_episode_evaluation as fixture


class V6EvaluationTests(unittest.TestCase):
    def parse(self, value):
        return window.parse_window(value,[1,2],0,4,True,{'C1'},0,4,{1:(0,2),2:(2,4)})

    def answer(self):
        old=fixture.answer(2)
        old['subtask_checks'].insert(0,fixture.answer(1)['subtask_checks'][0])
        return aggregate_answer(old)

    def test_no_broadcast_and_distinct_evidence_locations(self):
        value=self.answer()
        evidence=dict(expected='Use bowl',observed='Uses plate')
        value['window_checks']['object_error']=dict(label=1,evidence=[dict(subtask_index=2,**evidence)])
        self.assertEqual(self.parse(value),value)
        internal=window.count_context(value,[1,2],0,4,True,{'C1'},0,4,{1:(0,2),2:(2,4)})
        self.assertEqual([r['object']['object_error'] for r in internal['l2_labels']],['unknown',1])
        self.assertNotIn('l2_labels',self.parse(value))
        value['window_checks']['object_error']['evidence'].append(dict(subtask_index=1,**evidence))
        self.parse(value)  # Same wording at different L2s is not a duplicate.
        value['window_checks']['object_error']['evidence'].append(dict(subtask_index=1,**evidence))
        with self.assertRaises(ValueError): self.parse(value)

    def test_invalid_schema_and_outside_core_are_rejected(self):
        source=self.answer()
        for label in [True,2,None,'pass']:
            value=copy.deepcopy(source);value['window_checks']['object_error']['label']=label
            with self.assertRaises(ValueError): self.parse(value)
        value=copy.deepcopy(source)
        value['window_checks']['wrong_order']=dict(label=1,evidence=[dict(subtask_index=3,expected='A then B',observed='B first')])
        with self.assertRaises(ValueError): self.parse(value)
        value=copy.deepcopy(source);value['observed_actions'][0]['subtask_index']=3
        with self.assertRaises(ValueError): self.parse(value)
        value=copy.deepcopy(source);value['count_locations'][0]['subtask_indexes']=[3]
        with self.assertRaises(ValueError): self.parse(value)

    def run_episode(self,root,**options):
        original_answer=fixture.answer
        evaluate=functools.partial(shared.evaluate_episode,prediction_runner=window.predict_episode,wire_protocol=window)
        with patch.object(fixture,'answer',side_effect=lambda i:aggregate_answer(original_answer(i))), \
                patch.object(shared,'evaluate_episode',side_effect=evaluate),patch.object(shared,'PROTOCOL',v6.PROTOCOL):
            records,requests=fixture.V4EvaluationTests().run_episode(root,**options)
            commit=shared.committed_episode(root/'episodes/111',111,records)
        return records,requests,commit

    def test_closedloop_history_count_localization_and_recovery(self):
        for recovery in [False,True]:
            with self.subTest(recovery=recovery),tempfile.TemporaryDirectory() as tmp:
                records,requests,commit=self.run_episode(Path(tmp),recovery=recovery)
                self.assertEqual(commit['status'],'completed')
                self.assertEqual(len(requests),4 if recovery else 3)
                content=requests[1].messages[0]['content']
                self.assertIn('MODEL_ACTION_1',content)
                self.assertNotIn('TEACHER_ACTION',str(requests))
                self.assertEqual(commit['predictions'][-1]['prediction']['counts'][0]['verdict'],'pass')
                result=shared.read(Path(tmp)/'episodes/111/result.json')
                self.assertNotIn('l2_labels',result)
                self.assertEqual(result['windows'][0]['prediction']['window_checks']['object_error']['label'],0)
                args=type('Args',(),{'output_dir':Path(tmp)})()
                with patch.object(shared,'PROTOCOL',v6.PROTOCOL):
                    v6.merge(args,{111:records},{'cohorts':{'cross_version':[111]}})
                metrics=shared.read(Path(tmp)/'metrics.json')['generated_quality']['metrics']
                self.assertEqual(metrics['window.object_error']['total'],2)
                self.assertEqual(metrics['count.verdict']['accuracy'],1)

    def test_invalid_generation_keeps_missing_windows_in_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            records,requests,commit=self.run_episode(Path(tmp),invalid=True)
            self.assertEqual(commit['status'],'invalid_model_output')
            self.assertEqual(len(requests),1)
            refs=[json.loads(r['sample']['messages'][-1]['content']) for r in records[:2]]
            report=summarize(refs,{},decision_fn=v6.decisions)
            self.assertEqual(report['metrics']['window.object_error']['invalid_or_missing'],2)
            self.assertEqual(len(commit['predictions']),3)

    def test_engine_failure_does_not_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'GPU_FAILURE'):
                self.run_episode(Path(tmp),engine_error=True)
            self.assertFalse((Path(tmp)/'episodes/111/evaluation.json').exists())

    def test_window_positive_f1_and_recall(self):
        refs=[self.answer() for _ in range(3)]
        for value in refs[:2]: value['window_checks']['object_error']={'label':1}
        actual=copy.deepcopy(refs)
        actual[1]['window_checks']['object_error']={'label':0}
        loaded={i:dict(answer=v,decisions=v6.decisions(v)) for i,v in enumerate(actual,1)}
        report=summarize(refs,loaded,decision_fn=v6.decisions)
        positive=report['metrics']['window.object_error']['error_positive']
        self.assertEqual(positive['recall'],.5)
        self.assertAlmostEqual(positive['f1'],2/3)


if __name__=='__main__':unittest.main()
