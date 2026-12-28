"""Human episode detection, real closed-loop pipelines, and native transport."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import benchmark40_evaluation as evaluation
import benchmark40_metrics as metrics
import prepare_benchmark40 as data
import qwen_protocol as qwen
import qwen_prompt_builders as prompts
from aggregate_window_labels import aggregate_answer, migrate_prompt, prompt_replacements
from prepare_v5_native_video import convert_sample, json_line
from window_inputs import teacher_modules, request_content


def answer(index):
    return dict(subtask_checks=[dict(subtask_index=index, **{k:dict(label=0) for k in qwen.CHECKS})],
        count_locations=[dict(action_id='C1',subtask_indexes=[2] if index==2 else [])],
        observed_actions=[dict(subtask_index=index,action=f'MODEL_{index}',sop_step='擦碗2次' if index==2 else None,status='completed')],
        final_omission=dict(label=0,reason=None,missing_steps=[],unfinished_actions=[]) if index==2 else None)


class BenchmarkTests(unittest.TestCase):
    def run_pipeline(self, root, variant='v5-rank16', recovery=False, invalid=False, engine_error=False):
        episode=dict(episode_raw_id=111,sop='擦碗2次。',
            events=[dict(index=1,start_s=0.,end_s=2.),dict(index=2,start_s=2.,end_s=4.)],
            videos={k:str(root/f'{k}.mp4') for k in ('scene','left','right')},
            count_requirements=prompts.count_requirements('擦碗2次。'))
        template=qwen.TEMPLATE.read_text()
        records=[]; videos=[]
        for i in (1,2):
            w=dict(index=i,start_s=0.,end_s=4.,core_start_s=(i-1)*2.,core_end_s=i*2.,
                   core_l2_indexes=[i],shown_l2_indexes=[1,2])
            times=[0.,.5,1.,1.5,2.,2.5,3.,3.5]
            prompt=prompts.window_prompt(prompts.template_for(template,episode['count_requirements']),episode['sop'],episode['events'],w,times)
            content=request_content(qwen.window_parts(prompt,[times[:4],times[4:]]))
            row=dict(episode_raw_id=111,window=w,sample_times_s=times,
                messages=[dict(role='user',content=content)],images=[str(root/f'{i}-{j}.jpg') for j in range(4)])
            if variant=='v5-video':
                clip,messages=convert_sample(dict(kind='window',episode_raw_id=111,endpoint_sample_times_s=[0.,3.96]),
                    dict(messages=[*row['messages'],dict(role='assistant',content='')],images=row['images']),episode['videos'],times)
                raw=json_line(clip).encode(); name=__import__('hashlib').sha256(raw).hexdigest()+'.clip.json'
                (root/name).write_bytes(raw)
                videos.append(dict(window=w,messages=messages[:1],videos=[str(root/name)]))
            if variant=='v6':
                row['messages'][0]['content']=migrate_prompt(content,prompt_replacements(template))
            records.append(row)
        calls=[]
        class Engine:
            def infer(self, requests, request_config):
                req=requests[0]; calls.append(req)
                text=req.messages[0]['content']
                kind,identity=__import__('evaluate_v4_episodes').request_kind(text)
                if engine_error and len(calls)==2: raise RuntimeError('GPU_FAILURE')
                if kind=='window':
                    value=answer(identity)
                    if recovery: value['count_locations'][0]['subtask_indexes']=[]
                    if variant=='v6': value=aggregate_answer(value)
                    raw='not JSON' if invalid else json.dumps(value)
                elif kind=='recovery':
                    raw=json.dumps(dict(count_locations=[dict(action_id='C1',subtask_indexes=[2])]))
                else:
                    raw=json.dumps(dict(counts=[dict(action_id='C1',observed_count=1,evidence='One visible repetition.')]))
                return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=raw),finish_reason='stop')])]
        def count_request(videos, requirements, windows, output, **options):
            output.mkdir(parents=True,exist_ok=True)
            w=dict(windows[0],sample_times_s=[0.,1.,2.,3.])
            prompt=prompts.count_review_prompt(requirements,[w],protocol=qwen.PROTOCOL,blind=True)
            return dict(contents=[dict(parts=[dict(text=prompt),dict(inlineData=None)])]),dict(windows=[dict(sheet_count=1)])
        swift=types.SimpleNamespace(InferRequest=lambda **kw:types.SimpleNamespace(**kw),RequestConfig=lambda **kw:types.SimpleNamespace(**kw))
        upstream=teacher_modules(data.SOURCE.parent)
        with patch.dict(sys.modules,{'swift.infer_engine':swift}),patch.object(prompts,'prepare_count_review',side_effect=count_request),patch.object(upstream[2],'duration',return_value=4.):
            result=evaluation.evaluate_episode(types.SimpleNamespace(max_new_tokens=8192),dict(variant=variant,
                protocol='window_checks_v1' if variant=='v6' else qwen.PROTOCOL),episode,records,Engine(),upstream,
                root/'attempt-0001',videos if variant=='v5-video' else None)
        return result,calls

    def test_all_four_pipelines_model_history_and_wrong_count(self):
        for variant in data.MODELS:
            with self.subTest(variant=variant),tempfile.TemporaryDirectory() as temp:
                result,calls=self.run_pipeline(Path(temp),variant)
                self.assertEqual(result['status'],'completed')
                self.assertEqual(result['prediction'],dict(target_object_label='pass',visibility_label='pass',sop_label='fail',end_to_end_label='fail'))
                self.assertIn('MODEL_1',calls[1].messages[0]['content'])
                self.assertNotIn('2次',calls[-1].messages[0]['content'])
                self.assertTrue(all(len(c.messages)==1 for c in calls))
                if variant=='v5-video':
                    self.assertTrue(all(len(c.videos)==1 for c in calls))
                    self.assertTrue(all('<image>' not in c.messages[0]['content'] for c in calls))

    def test_native_and_v6_recovery_use_model_locations(self):
        for variant in ('v5-video','v6'):
            with self.subTest(variant=variant),tempfile.TemporaryDirectory() as temp:
                result,calls=self.run_pipeline(Path(temp),variant,recovery=True)
                kinds=[__import__('evaluate_v4_episodes').request_kind(r.messages[0]['content'])[0] for r in calls]
                self.assertEqual(kinds,['window','window','recovery','count'])
                self.assertIn('candidates: Subtask-02',calls[2].messages[0]['content'])
                self.assertEqual(result['prediction']['sop_label'],'fail')

    def test_invalid_output_remains_unresolved(self):
        with tempfile.TemporaryDirectory() as temp:
            result,calls=self.run_pipeline(Path(temp),invalid=True)
            self.assertEqual(len(calls),1)
            self.assertEqual(result['status'],'invalid_model_output')
            self.assertEqual(set(result['prediction'].values()),{'uncertain'})

    def test_infrastructure_failure_keeps_attempt_without_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaisesRegex(RuntimeError,'GPU_FAILURE'):
                self.run_pipeline(root,engine_error=True)
            self.assertIsNone(evaluation.commit_read(root))
            saved=data.read(root/'attempt-0001/result.json')
            self.assertEqual(saved['status'],'infrastructure_error')
            self.assertEqual(len(saved['windows']),1)

    def test_commit_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); self.run_pipeline(root)
            attempt=root/'attempt-0001'
            data.write(root/'evaluation.json',dict(attempt=attempt.name,files={n:data.sha(attempt/n) for n in ('result.json','calls.jsonl','episode_prediction.json')}))
            self.assertEqual(evaluation.commit_read(root)['episode_raw_id'],111)
            (attempt/'result.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Committed episode changed'):
                evaluation.commit_read(root)

    def test_four_workers_are_isolated_and_failure_still_merges(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            args=types.SimpleNamespace(devices='4,5,6,7',output=root,bundle=data.OUTPUT,max_new_tokens=8192)
            specs=[dict(variant=v,gpu=i) for i,v in enumerate(data.MODELS)]
            children=[types.SimpleNamespace(returncode=c,poll=lambda c=c:c,wait=lambda timeout=None,c=c:c) for c in (0,1,0,0)]
            torch=types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda:4))
            with patch.dict(sys.modules,{'torch':torch}),patch.object(evaluation.subprocess,'Popen',side_effect=children) as spawn,patch.object(evaluation,'merge',return_value={v:dict(complete=False) for v in data.MODELS}) as merge:
                with self.assertRaisesRegex(RuntimeError,'Incomplete benchmark'):
                    evaluation.orchestrate(args,dict(models=specs))
                self.assertEqual(spawn.call_count,4)
                self.assertEqual([c.kwargs['env']['CUDA_VISIBLE_DEVICES'] for c in spawn.call_args_list],['4','5','6','7'])
                self.assertTrue(all('RANK' not in c.kwargs['env'] for c in spawn.call_args_list))
                merge.assert_called_once()

    def test_resume_skips_completed_model_before_loading_gpu(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            args=types.SimpleNamespace(output=root,bundle=root,variant='v5-rank16')
            spec=dict(variant=args.variant,weight_files={},checkpoint=str(root))
            data.write(root/'plan.json',dict(fingerprint={'test':1},models=[spec]))
            fake_rows=[dict(episode_raw_id=111)]
            with patch.object(evaluation,'fingerprint',return_value={'test':1}),patch.object(data,'rows',return_value=fake_rows),patch.object(evaluation,'commit_read',return_value={'status':'completed'}),patch('evaluate.load_engine') as load:
                evaluation.worker(args)
                load.assert_not_called()

    def test_baige_launcher_log_is_allowed_but_existing_plan_requires_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/'eval.log').write_text('launcher log\n')
            description=dict(models=[],episode_count=40,windows=95)
            command=['bench','run','--output',str(root)]
            with patch.object(sys,'argv',command),patch.object(evaluation,'describe',return_value=description),patch.object(evaluation,'fingerprint',return_value={'sources':{}}),patch.object(evaluation,'orchestrate') as run:
                evaluation.main()
                run.assert_called_once()
            self.assertTrue((root/'plan.json').is_file())
            with patch.object(sys,'argv',command),patch.object(evaluation,'describe',return_value=description),patch.object(evaluation,'fingerprint',return_value={'sources':{}}):
                with self.assertRaisesRegex(FileExistsError,'use resume'):
                    evaluation.main()

    def test_merge_retains_missing_models_in_denominator(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); bundle=root/'bundle'; bundle.mkdir()
            truth=[dict(episode_raw_id=1,**{k:'fail' for k in metrics.CRITERIA})]
            data.lines(bundle/'ground_truth.jsonl',truth)
            plan=dict(models=[dict(variant=v,checkpoint='/pinned/checkpoint-1',step=1) for v in data.MODELS])
            reports=evaluation.merge(types.SimpleNamespace(bundle=bundle,output=root),plan)
            self.assertEqual(len(reports),4)
            for report in reports.values():
                self.assertFalse(report['complete'])
                self.assertEqual(report['metrics']['sop_label']['fn'],1)
            self.assertTrue((root/'comparison.csv').exists())
            self.assertTrue((root/'review.html').exists())

    def test_matching_is_per_category_and_unknown_is_not_dropped(self):
        truth=[dict(episode_raw_id=1,target_object_label='fail',sop_label='fail',visibility_label='pass',end_to_end_label='fail'),
               dict(episode_raw_id=2,**{k:'pass' for k in metrics.CRITERIA})]
        predictions={1:dict(status='completed',prediction=dict(target_object_label='pass',sop_label='uncertain',visibility_label='fail',end_to_end_label='fail'))}
        report=metrics.score(truth,predictions)
        self.assertEqual(report['metrics']['visibility_label']['fp'],1)
        self.assertEqual(report['metrics']['target_object_label']['fn'],1)
        self.assertEqual(report['metrics']['sop_label']['fn'],1)
        self.assertEqual(report['metrics']['end_to_end_label']['tp'],1)
        self.assertEqual(report['metrics']['sop_label']['total'],2)
        self.assertEqual(report['metrics']['sop_label']['accuracy'],0.)
        self.assertEqual(report['all_three_correct'],0)

    def test_positive_prefix_wins_unknown_and_final_unfinished_is_sop_error(self):
        checks={k:dict(label='unknown') for k in metrics.CHECKS}
        checks['object_error']=dict(label=1,evidence=[dict(subtask_index=1,expected='Bowl',observed='Plate')])
        result=dict(status='invalid_model_output',windows=[dict(window_index=1,prediction=dict(window_checks=checks,final_omission=None))])
        episode=dict(episode_raw_id=1,count_requirements=[])
        p=metrics.aggregate(result,episode,2)['prediction']
        self.assertEqual(p['target_object_label'],'fail'); self.assertEqual(p['end_to_end_label'],'fail')
        self.assertEqual(p['sop_label'],'uncertain')
        for k in checks: checks[k]=dict(label=0)
        result['status']='completed'
        result['windows'][0]['prediction']['final_omission']=dict(label=0,unfinished_actions=[dict(subtask_index=1)])
        self.assertEqual(metrics.aggregate(result,episode,1)['prediction']['sop_label'],'fail')


if __name__=='__main__': unittest.main()
