import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v8_benchmark40 as bench


class V8BenchmarkTest(unittest.TestCase):
    def result(self, **changes):
        labels={k:dict(label=0) for k in bench.v8.NAMES}
        labels.update({k:dict(label=v) for k,v in changes.items()})
        return dict(episode_raw_id=1,classifications=labels,count_review={},status='completed')

    def test_dense_count_is_separate_from_main_sop(self):
        episode=dict(episode_raw_id=1,count_requirements=[dict(action_id='C1')])
        result=self.result();result['count_review']['C1']=dict(action_id='C1',observed_count=1,verdict='fail')
        answer=bench.aggregate(result,episode)
        self.assertEqual(answer['main_prediction']['sop_label'],'pass')
        self.assertEqual(answer['prediction']['sop_label'],'fail')
        self.assertEqual(answer['prediction']['end_to_end_label'],'fail')

    def test_count_failure_keeps_classification_and_avoids_false_pass(self):
        episode=dict(episode_raw_id=1,count_requirements=[dict(action_id='C1')])
        result=self.result(object_visible=1);result['status']='invalid_model_output'
        answer=bench.aggregate(result,episode)
        self.assertEqual(answer['prediction']['target_object_label'],'pass')
        self.assertEqual(answer['prediction']['visibility_label'],'fail')
        self.assertEqual(answer['prediction']['sop_label'],'uncertain')
        self.assertEqual(answer['prediction']['end_to_end_label'],'fail')

    def test_unknown_and_omission_and_missing_head(self):
        episode=dict(episode_raw_id=1,count_requirements=[])
        self.assertEqual(bench.aggregate(self.result(wrong_order='unknown'),episode)['prediction']['sop_label'],'uncertain')
        self.assertEqual(bench.aggregate(self.result(final_omission=1),episode)['prediction']['sop_label'],'fail')
        result=self.result();result['classifications']={}
        self.assertEqual(set(bench.aggregate(result,episode)['prediction'].values()),{'uncertain'})

    def test_real_frozen_inputs_have_only_neutral_full_video_prompt(self):
        episodes=bench.data.rows(bench.BUNDLE/'episodes.jsonl')
        records=bench.data.rows(bench.BUNDLE/'inputs.jsonl')
        self.assertEqual(len(records),40)
        self.assertEqual(sum(len(e['count_requirements']) for e in episodes),40)
        for r in records:
            self.assertEqual(set(r),{'episode_raw_id','input'})
            inp=r['input'];text=inp['messages'][0]['content']
            self.assertEqual([m['role'] for m in inp['messages']],['user'])
            self.assertIn('complete episode',text)
            self.assertNotIn('observed_actions',text)
            self.assertNotIn('{{OBSERVED_ACTIONS_HANDOFF}}',text)
            self.assertNotIn('Judge only core interval',text)
            self.assertEqual(text.count('<image>'),len(inp['images']))
            self.assertEqual(Path(inp['images'][0]).name,'first_views.jpg')
            self.assertEqual(Path(inp['images'][-1]).name,'last_views.jpg')

    def test_real_v8_inference_runner_receives_one_complete_video(self):
        # Exercise the unchanged v8 classifier hook and language parser. No GPU,
        # fake frames, teacher answers, or sliding main windows are introduced.
        import torch
        from fullvideo_binary_model import decode_classification
        from window_inputs import teacher_modules
        calls=[];decoded=decode_classification(torch.zeros(1,12))[0]
        class Engine:
            model=object()
            def _infer(self,requests,config,**kwargs):
                calls.extend(requests)
                kwargs['pre_infer_hook']({})
                return [SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content='{"error_evidence":{},"count_locations":[]}'),finish_reason='stop')])]
        records=bench.data.rows(bench.BUNDLE/'inputs.jsonl')
        episodes=bench.data.rows(bench.BUNDLE/'episodes.jsonl')
        episode=next(e for e in episodes if not e['count_requirements'])
        eid=episode['episode_raw_id'];record=next(r for r in records if r['episode_raw_id']==eid)
        neutral=bench.data.rows(bench.BUNDLE/'count_inputs.jsonl')
        with tempfile.TemporaryDirectory() as temp,patch.object(bench.v8,'classify_hook',lambda model,dst:lambda kwargs:dst.update(decoded)):
            result=bench.v8.evaluate_one(SimpleNamespace(output_dir=Path(temp),max_new_tokens=8192),record,
                dict(episode=episode,events=episode['events'],videos=episode['videos']),
                list(bench.benchmark.prepared([r for r in neutral if r['episode_raw_id']==eid])),
                Engine(),teacher_modules(bench.ROOT.parent/'glove_sop_nonsense_quality_check'))
            self.assertEqual(result['status'],'completed')
            self.assertEqual(len(calls),1)
            self.assertEqual(calls[0].images,record['input']['images'])
            self.assertEqual(calls[0].messages,record['input']['messages'])
            self.assertEqual(len(result['classifications']),6)

    def test_commit_keeps_attempt_provenance_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);attempt=folder/'attempt-0001';attempt.mkdir()
            p=attempt/'episode_prediction.json';bench.data.write(p,dict(episode_raw_id=1))
            bench.data.write(folder/'evaluation.json',dict(attempt=attempt.name,files={p.name:bench.data.sha(p)}))
            self.assertEqual(bench.benchmark.commit_read(folder)['episode_raw_id'],1)
            p.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Committed episode changed'):
                bench.benchmark.commit_read(folder)


if __name__=='__main__':unittest.main()
