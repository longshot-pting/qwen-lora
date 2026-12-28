"""Closed-loop history, episode partitioning and historical scoring regressions."""
import copy
import hashlib
import json
import locale
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_v3_episodes as evaluation
import evaluate as engine_loader
import predict_episode as production
import qwen_protocol as qwen
import qwen_prompt_builders as prompts
import qwen_recovery
from build_dataset import DEFAULT_TEACHER_REPO
from window_inputs import teacher_modules


def window_answer(index,need_recovery=False):
    return {'subtask_checks':[{'subtask_index':index,**{k:{'label':0} for k in qwen.CHECKS}}],
        'count_locations':[{'action_id':'C1','subtask_indexes':[2] if index==2 and not need_recovery else []}],
        'observed_actions':[{'subtask_index':index,'action':f'MODEL_ACTION_{index}','sop_step':None,'status':'completed'}],
        'final_omission':{'label':0,'reason':None,'missing_steps':[],'unfinished_actions':[]} if index==2 else None}


class FakeEngine:
    def __init__(self,fail_episode=None,recovery=False,engine_error=False,change_locale=False):
        self.requests=[];self.fail_episode=fail_episode;self.recovery=recovery;self.engine_error=engine_error
        self.change_locale=change_locale
    def infer(self,requests,request_config):
        request=requests[0];self.requests.append(request)
        content=request.messages[0]['content'];kind,identity=evaluation.request_kind(content)
        eid=int(Path(request.images[0]).parent.name)
        if self.engine_error and eid==111 and kind=='window':raise RuntimeError('fake engine failure')
        if self.fail_episode==eid and kind=='window' and identity==1:raw='not JSON'
        elif kind=='window':
            answer=window_answer(identity,self.recovery)
            if self.change_locale:
                answer['observed_actions'][0]['action']+=' 中文动作'
                # Reproduce the native inference library changing the locale
                # before the next episode reads its prompt template.
                locale.setlocale(locale.LC_CTYPE,'C')
            raw=json.dumps(answer,ensure_ascii=False)
        elif kind=='recovery':raw=json.dumps({'count_locations':[{'action_id':'C1','subtask_indexes':[2] if 'Subtask-02' in content else []}]})
        else:raw=json.dumps({'counts':[{'action_id':'C1','verdict':'pass','observed_count':2,'evidence':'Two complete cycles.'}]})
        return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=raw),finish_reason='stop')])]


class V3EpisodeEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.upstream=teacher_modules(DEFAULT_TEACHER_REPO)

    def run_worker(self,root,fail_episode=None,recovery=False,engine_error=False,baseline=False,change_locale=False):
        groups={};catalog={}
        for eid in (111,222):
            records=[]
            for index in (1,2,3):
                answer=window_answer(index) if index<3 else {'counts':[{'action_id':'C1','verdict':'pass','observed_count':2,'evidence':'Teacher count.'}]}
                # Deliberately different teacher action and input; neither may enter inference.
                if index<3:answer['observed_actions'][0]['action']='TEACHER_ACTION'
                sample={'messages':[{'role':'user','content':'TEACHER_ONLY'},
                                    {'role':'assistant','content':json.dumps(answer)}],'images':[]}
                line=json.dumps(sample)+'\n';row=(len(groups)*3)+index
                records.append({'row':row,'manifest':{'kind':'window' if index<3 else 'count_review',
                    'window_index':index,'action_id':'C1','core_l2_indexes':[index]},'sample':sample,
                    'sample_sha256':hashlib.sha256(line.encode()).hexdigest()})
                records[-1]['manifest']['episode_raw_id']=eid
            groups[eid]=records
            events=[{'index':i,'start_s':(i-1)*2,'end_s':i*2} for i in (1,2)]
            catalog[eid]={'episode_dir':root,'episode':{'episode_raw_id':eid,'sop':'擦碗2次。'},'events':events,
                'units':[{**e,'original_l2_index':e['index'],'part_index':1,'part_count':1} for e in events],
                'videos':{k:root/(k+'.mp4') for k in ('scene','left','right')}}
        args=types.SimpleNamespace(model='fake',adapter=None if baseline else root/'checkpoint-351',
                                   baseline=baseline,output_dir=root,worker_index=0,
                                   max_new_tokens=8192,previous_plan=root/'old_plan.json')
        engine=FakeEngine(fail_episode,recovery,engine_error,change_locale);routed=[]
        def prepared(episode_dir,episode,events,videos,template,work,upstream,**kwargs):
            self.assertEqual(kwargs['protocol'],qwen.PROTOCOL)
            self.assertEqual(kwargs['window_protocol'],'strict80')
            image=root/str(episode['episode_raw_id'])/'frame.jpg';image.parent.mkdir();image.write_bytes(b'fixture')
            for i in (1,2):
                window={'index':i,'start_s':(i-1)*2,'end_s':i*2,'core_start_s':(i-1)*2,'core_end_s':i*2,'core_l2_indexes':[i]}
                yield window,[{'text':qwen.MARKER+f'\nCall {i}; history: {{{{OBSERVED_ACTIONS_HANDOFF}}}}'}],[str(image)]
        def prepare_count(videos,requirements,windows,output,**kwargs):
            routed.append(copy.deepcopy(windows));self.assertEqual(len(requirements),1)
            # Count request paths encode the current episode for the fake engine.
            eid=int(output.parents[2].name)
            image=root/str(eid)/'count.jpg';image.write_bytes(b'count')
            output.mkdir(parents=True,exist_ok=True)
            (output/'sheet_C1_001.jpg').write_bytes(b'count')
            # Production derives the filename under count_dir; retain episode identity there.
            return {'contents':[{'parts':[{'text':qwen.MARKER+'\nReview only the execution counts\n- C1: 擦碗2次'},
                                                     {'inlineData':None}]}]}, {'windows':[{'sheet_count':1}]}
        def prepare_recovery(sop_text,requirements,events,window,images,videos,output,video_backend):
            self.assertEqual(output.parent.name,'recovery')
            self.assertIs(video_backend,self.upstream[2])
            prompt=qwen_recovery.recovery_prompt(sop_text,requirements,events,window)
            return {'contents':[{'parts':[{'text':prompt}]}]},images
        original_infer=engine.infer
        def inference(requests,request_config):
            request=requests[0]
            if evaluation.request_kind(request.messages[0]['content'])[0]=='count':
                eid=int(Path(request.images[0]).parents[3].name)
                request.images=[str(root/str(eid)/'count.jpg')]
            return original_infer(requests,request_config)
        engine.infer=inference
        swift=types.SimpleNamespace(InferRequest=lambda **kw:types.SimpleNamespace(**kw),
                                    RequestConfig=lambda **kw:types.SimpleNamespace(**kw))
        with patch.dict(sys.modules,{'swift.infer_engine':swift}), \
             patch.object(evaluation,'load_engine',return_value=engine) as loader, \
             patch.object(production,'prepare_episode_inputs',side_effect=prepared), \
             patch.object(qwen_recovery,'prepare_request',side_effect=prepare_recovery), \
             patch.object(prompts,'prepare_count_review',side_effect=prepare_count), \
             patch.object(self.upstream[2],'duration',return_value=20):
            evaluation.evaluate_worker(args,groups,catalog,self.upstream,ids=[111,222])
            loader.assert_called_once_with('fake',args.adapter,**evaluation.ENGINE_SETTINGS)
        rows=[json.loads(line) for line in (root/f'{evaluation.model_role(args)}.worker0.jsonl').read_text(encoding='utf-8').splitlines()]
        return args,groups,catalog,engine,routed,rows

    def test_baseline_has_no_adapter_and_uses_own_closed_loop_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            args,_,_,engine,routed,rows=self.run_worker(Path(tmp),baseline=True)
            self.assertIsNone(args.adapter)
            self.assertTrue(all(r['valid'] for r in rows))
            contents=[r.messages[0]['content'] for r in engine.requests]
            self.assertEqual(sum('Call 1; history: []' in c for c in contents),2)
            self.assertTrue(all('MODEL_ACTION_1' in c for c in contents if 'Call 2;' in c))
            self.assertTrue(all('TEACHER_ACTION' not in c and 'TEACHER_ONLY' not in c for c in contents))
            self.assertEqual([w[0]['l2_indexes'] for w in routed],[[2],[2]])
            summary=json.loads((Path(tmp)/'baseline.worker0.summary.json').read_text())
            self.assertIsNone(summary['adapter']);self.assertEqual(summary['model_role'],'baseline')

    def test_baseline_configuration_rejects_adapter_and_has_separate_output(self):
        args=types.SimpleNamespace(baseline=True,adapter=Path('accidental-adapter'),output_dir=None)
        with self.assertRaisesRegex(ValueError,'cannot be combined'):
            evaluation.configure_model(args)
        args.adapter=None
        with patch.object(evaluation,'validate_adapter') as validate:
            evaluation.configure_model(args)
            validate.assert_not_called()
        self.assertIsNone(args.adapter)
        self.assertEqual(args.output_dir,evaluation.DEFAULT_BASELINE_OUTPUT)
        self.assertNotEqual(args.output_dir,evaluation.DEFAULT_OUTPUT)

    def test_four_shards_are_disjoint_complete_and_episode_only(self):
        groups={eid:[{'sample':{'images':['frame']*eid,'messages':[{'content':'target'}]}}] for eid in range(1,109)}
        shards=evaluation.partition(groups)
        self.assertEqual(len(shards),4)
        all_ids=[eid for shard in shards for eid in shard]
        self.assertEqual(len(all_ids),len(set(all_ids)));self.assertEqual(set(all_ids),set(groups))

    def test_worker_environment_has_one_gpu_and_no_ddp_rank(self):
        with patch.dict(os.environ,{'RANK':'3','LOCAL_RANK':'3','WORLD_SIZE':'4','NPROC_PER_NODE':'4',
                                   'PYTHONUTF8':'0','PYTHONIOENCODING':'ascii'}):
            env=evaluation.worker_environment('GPU-fixture')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-fixture')
        self.assertEqual(env['IMAGE_MAX_TOKEN_NUM'],'512')
        self.assertEqual(env['PYTHONUTF8'],'1')
        self.assertEqual(env['PYTHONIOENCODING'],'utf-8')
        self.assertTrue(all(k not in env for k in ('RANK','LOCAL_RANK','WORLD_SIZE','NPROC_PER_NODE')))

    def test_inference_locale_change_does_not_break_next_episode_or_chinese_output(self):
        previous=locale.setlocale(locale.LC_CTYPE)
        try:
            for baseline in (False,True):
                with self.subTest(baseline=baseline),tempfile.TemporaryDirectory() as tmp:
                    locale.setlocale(locale.LC_CTYPE,previous)
                    root=Path(tmp)
                    _,_,_,engine,_,rows=self.run_worker(root,baseline=baseline,change_locale=True)
                    self.assertEqual(locale.setlocale(locale.LC_CTYPE),'C')
                    self.assertTrue(all(row['valid'] for row in rows))
                    self.assertEqual(len(rows),6)
                    self.assertIn('中文动作',rows[0]['prediction']['observed_actions'][0]['action'])
                    self.assertEqual(json.loads((root/'episodes/222/result.json').read_text(encoding='utf-8'))['status'],'completed')
                    second=next(r for r in engine.requests if 'Call 2;' in r.messages[0]['content'])
                    self.assertIn('中文动作',second.messages[0]['content'])
        finally:
            locale.setlocale(locale.LC_CTYPE,previous)

    def test_worker_utf8_startup_covers_default_io_after_locale_change(self):
        # Prompt builders and video dependencies also use default-encoding I/O.
        # Exercise a real child interpreter: setting PYTHONUTF8 in a running
        # process would not enable sys.flags.utf8_mode.
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'sampling.json'
            code='''import locale, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import qwen_prompt_builders as prompts
assert sys.flags.utf8_mode == 1
locale.setlocale(locale.LC_CTYPE, 'C')
prompts.write_json(Path(sys.argv[2]), {'evidence': '\\u4e2d\\u6587'})
print('\\u4e2d\\u6587')
'''
            result=subprocess.run([sys.executable,'-c',code,str(Path(evaluation.__file__).parent),str(output)],
                env=evaluation.worker_environment('0'),capture_output=True,check=True)
            self.assertEqual(result.stdout.decode('utf-8').strip(),'中文')
            self.assertEqual(json.loads(output.read_text(encoding='utf-8')),{'evidence':'中文'})

    def test_own_history_is_used_and_reset_for_every_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,_,engine,routed,rows=self.run_worker(Path(tmp))
            self.assertTrue(all(r['valid'] for r in rows));self.assertEqual(len(rows),6)
            self.assertEqual([w[0]['l2_indexes'] for w in routed],[[2],[2]])
            contents=[r.messages[0]['content'] for r in engine.requests]
            self.assertTrue(all('TEACHER_ONLY' not in c and 'TEACHER_ACTION' not in c for c in contents))
            self.assertEqual(sum('Call 1; history: []' in c for c in contents),2)
            self.assertTrue(all('MODEL_ACTION_1' in c and 'time_s' not in c and 'last_action' not in c
                                for c in contents if 'Call 2;' in c))

    def test_invalid_episode_keeps_denominator_and_next_episode_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,_,_,engine,routed,rows=self.run_worker(Path(tmp),fail_episode=111)
            self.assertEqual([r['valid'] for r in rows],[False,False,False,True,True,True])
            self.assertEqual(rows[1]['finish_reason'],'not_run_dependency_failure')
            self.assertEqual(len(engine.requests),4);self.assertEqual(len(routed),1)

    def test_recovery_and_count_calls_use_model_locations(self):
        for baseline in (False,True):
            with self.subTest(baseline=baseline),tempfile.TemporaryDirectory() as tmp:
                _,_,_,engine,routed,rows=self.run_worker(Path(tmp),recovery=True,baseline=baseline)
                self.assertTrue(all(r['valid'] for r in rows))
                kinds=[evaluation.request_kind(r.messages[0]['content'])[0] for r in engine.requests]
                self.assertEqual(kinds.count('recovery'),4);self.assertEqual(kinds.count('count'),2)
                self.assertEqual([w[0]['l2_indexes'] for w in routed],[[2],[2]])
                for request in engine.requests:
                    content=request.messages[0]['content']
                    if evaluation.request_kind(content)[0]=='recovery':
                        self.assertIn('1 FPS',content)
                        self.assertIn('array of JSON integers',content)
                        self.assertIn('Core Subtask intervals',content)

    def test_incomplete_split_l2_is_not_scored_as_complete(self):
        value=qwen.parse_window(window_answer(1),[1],0,2,False,{'C1'},0,2,{1:(0,2)})
        result={'windows':[{'prediction':value}]}
        units=[{'index':1,'original_l2_index':1},{'index':2,'original_l2_index':1}]
        self.assertEqual(evaluation.aligned_episode_decisions(result,[],units),{})

    def test_count_request_routing_accepts_protocol_header(self):
        self.assertEqual(evaluation.request_kind(qwen.MARKER+'\nReview only the execution counts\n- C2: action'),('count',['C2']))

    def test_alignment_rejects_changed_episode_population(self):
        with self.assertRaisesRegex(ValueError,'same 108'):
            evaluation.validate_alignment({1:[]},{1:[]},{},{'source_episodes':{'1':{}}})

    def test_engine_failure_preserves_failed_input_and_stops_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'fake engine failure'):
                self.run_worker(root,engine_error=True)
            calls=[json.loads(s) for s in (root/'v3.worker0.calls.jsonl').read_text().splitlines()]
            self.assertEqual(calls[0]['finish_reason'],'engine_error')
            self.assertIn('Call 1;',calls[0]['input_messages'][0]['content'])
            result=json.loads((root/'episodes/111/result.json').read_text())
            self.assertEqual(result['status'],'pipeline_error')
            self.assertFalse((root/'episodes/222').exists())

    def test_pinned_plan_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'v3';reference=root/'old';checkpoint=root/'checkpoint';previous=root/'previous'
            for p in (data,reference,checkpoint,previous):p.mkdir()
            for p in (data/'val.jsonl',data/'manifest.jsonl',reference/'val.jsonl',reference/'manifest.jsonl',
                      checkpoint/'adapter_model.safetensors',previous/'episode_plan.json',previous/'episode_metrics.json'):
                p.write_text('fixture')
            args=types.SimpleNamespace(dataset=data/'val.jsonl',reference_dataset=reference/'val.jsonl',
                adapter=checkpoint,previous_plan=previous/'episode_plan.json',max_new_tokens=8192,model='fake')
            plan={'dataset_sha256':evaluation.sha(args.dataset),'manifest_sha256':evaluation.sha(data/'manifest.jsonl'),
                'historical_reference_sha256':evaluation.sha(args.reference_dataset),
                'historical_reference_manifest_sha256':evaluation.sha(reference/'manifest.jsonl'),
                'previous_plan_sha256':evaluation.sha(args.previous_plan),
                'previous_episode_metrics_sha256':evaluation.sha(previous/'episode_metrics.json'),
                'model_role':'v3','adapter_sha256':evaluation.sha(checkpoint/'adapter_model.safetensors'),
                'runner_sha256':evaluation.sha(Path(evaluation.__file__)),'prompt_contract':qwen.contract(),
                'inference_loader_sha256':evaluation.sha(Path(engine_loader.__file__)),
                'engine_settings':evaluation.ENGINE_SETTINGS,
                'recovery_contract':qwen_recovery.contract(),
                'max_new_tokens':8192,'model':'fake'}
            evaluation.validate_pinned_plan(args,plan)
            args.baseline=True;args.adapter=None
            with self.assertRaisesRegex(ValueError,'model_role.*adapter_sha256'):
                evaluation.validate_pinned_plan(args,plan)
            plan.update(model_role='baseline',adapter_sha256=None)
            evaluation.validate_pinned_plan(args,plan)
            plan['recovery_contract']={**qwen_recovery.contract(),'sample_fps':2}
            with self.assertRaisesRegex(ValueError,'recovery_contract'):
                evaluation.validate_pinned_plan(args,plan)
            plan['recovery_contract']=qwen_recovery.contract()
            (reference/'val.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError,'historical_reference_sha256'):
                evaluation.validate_pinned_plan(args,plan)

    def test_merge_scores_original_l2s_and_keeps_failed_episode_in_denominator(self):
        for fail,baseline in ((None,False),(111,False),(None,True),(111,True)):
            with self.subTest(fail_episode=fail,baseline=baseline),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                args,groups,catalog,_,_,_=self.run_worker(root,fail_episode=fail,baseline=baseline)
                old_groups=copy.deepcopy(groups)
                for records in old_groups.values():
                    for record in records:
                        if record['manifest']['kind']=='window':
                            value=json.loads(record['sample']['messages'][-1]['content'])
                            index=record['manifest']['window_index']
                            parsed=qwen.parse_window(value,[index],(index-1)*2,index*2,index==2,{'C1'},
                                                     (index-1)*2,index*2,{index:((index-1)*2,index*2)})
                            record['sample']['messages'][-1]['content']=json.dumps(parsed)
                role=evaluation.model_role(args)
                for worker in (1,2,3):(root/f'{role}.worker{worker}.jsonl').write_text('')
                teacher={k:'pass' for k in ('target_object_correctness','target_visible','sop_execution_correctness','end_to_end')}
                (root/'episode_metrics.json').write_text(json.dumps({'cases':[
                    {'episode_raw_id':eid,'teacher':teacher} for eid in groups]}))
                report=evaluation.merge_results(args,groups,old_groups,catalog)
                self.assertEqual(report['model_role'],role)
                self.assertIn(role,report['episode_reference']['cases'][0])
                metrics=report['historical_aligned_reference']['metrics']
                self.assertEqual(metrics['object.object_error']['total'],4)
                self.assertEqual(metrics['final_omission']['total'],2)
                self.assertEqual(metrics['count.verdict']['total'],2)
                self.assertNotIn('sop.wrong_count',metrics)
                self.assertEqual(metrics['object.object_error']['invalid_or_missing'],2 if fail else 0)
                self.assertEqual(report['v3_reference_requests']['valid_requests'],3 if fail else 6)
                self.assertEqual(report['episode_reference']['metrics']['end_to_end']['invalid'],1 if fail else 0)

    def test_alignment_rejects_changed_count_reference(self):
        groups={eid:[] for eid in range(108)}
        groups[0]=[{'manifest':{'kind':'count_review'},'sample':{'messages':[{'content':json.dumps({
            'counts':[{'action_id':'C1','verdict':'pass','observed_count':2,'evidence':'ref'}]})}]}}]
        old=copy.deepcopy(groups);old[0][0]['sample']['messages'][0]['content']=json.dumps({
            'counts':[{'action_id':'C1','verdict':'fail','observed_count':1,'evidence':'ref'}]})
        previous={'source_episodes':{str(eid):{'episode_dir':'/fixture/episode'} for eid in groups}}
        with patch.object(evaluation,'source_paths',return_value=(Path('/fixture/episode'),Path('/fixture'))):
            with self.assertRaisesRegex(ValueError,'Count reference answers changed'):
                evaluation.validate_alignment(groups,old,{0:{'episode_dir':Path('/fixture/episode')}},previous)

    def test_v3_engine_uses_training_dtype_template_and_total_length_limit(self):
        dtype=object();model=object();processor=object();template=object()
        from unittest.mock import Mock
        get_model=Mock(return_value=(model,processor));get_template=Mock(return_value=template)
        swift=types.SimpleNamespace(get_model_processor=get_model,get_template=get_template)
        fake_engine=types.SimpleNamespace(TransformersEngine=lambda *args,**kw:types.SimpleNamespace(max_model_len=262144))
        with patch.dict(sys.modules,{'swift':swift,'swift.infer_engine':fake_engine,'torch':types.SimpleNamespace(bfloat16=dtype)}):
            engine=engine_loader.load_engine('base',None,**evaluation.ENGINE_SETTINGS)
        get_model.assert_called_once_with('base',torch_dtype=dtype)
        get_template.assert_called_once_with(processor,enable_thinking=False,add_non_thinking_prefix=True,
                                            max_length=65536,truncation_strategy='raise',template_type='qwen3_5')
        self.assertEqual(engine.max_model_len,65536)


if __name__=='__main__':unittest.main()
