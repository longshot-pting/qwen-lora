"""Isolate Swift's globally patched model classes from historical v7 tests."""
from pathlib import Path
import subprocess
import sys
import unittest


class V8EvaluationTests(unittest.TestCase):
    def test_reviewed_and_historical_truth_do_not_enter_model_input(self):
        root=Path(__file__).resolve().parents[1]
        sys.path.insert(0,str(root/'scripts'))
        import v8_episode_evaluation as v8
        import fullvideo_binary_dataset as data
        original={r['episode_raw_id']:r for r in v8.shared.rows(root/'data/fine_label_v7_eval_20261210/episodes.jsonl')}
        records={r['episode_raw_id']:r for r in v8.shared.rows(v8.BUNDLE/'episodes.jsonl')}
        self.assertEqual(set(records),set(original))
        for eid,r in records.items():
            self.assertEqual(r['historical_labels'],original[eid]['labels'])
            self.assertEqual(r['count_references'],original[eid]['count_references'])
            self.assertTrue(all(type(x) is int and x in (0,1) for x in r['labels'].values()))
            self.assertNotIn('classification_labels',r['input'])
            self.assertEqual([m['role'] for m in r['input']['messages']],['user'])
        for sample in v8.shared.rows(data.DATASET/'episode_val.jsonl'):
            prompt=sample['messages'][0]['content']
            self.assertEqual(v8.binary_prompt(next(r['input']['messages'][0]['content'] for r in original.values()
                if r['input']['images']==sample['images'])),prompt)

    def test_cpu_evaluation_integration(self):
        root=Path(__file__).resolve().parents[1]
        result=subprocess.run([sys.executable,str(root/'tests/v8_evaluation_checks.py'),'-v'],
                              cwd=root,capture_output=True,text=True,timeout=600)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()
