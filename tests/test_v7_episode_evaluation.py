import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import v7_episode_evaluation as v7


class V7EvaluationTest(unittest.TestCase):
    def test_no_teacher_answer_or_classification_target_enters_input(self):
        sample=dict(messages=[dict(role='user',content='Video <image>'),dict(role='assistant',content='SECRET')],images=['x'],classification_labels=[1]*6)
        self.assertEqual(v7.prompt_only(sample),dict(messages=[dict(role='user',content='Video <image>')],images=['x']))

    def test_all_frozen_language_targets_and_count_references(self):
        records=v7.shared.rows(v7.BUNDLE/'episodes.jsonl')
        self.assertEqual(len(records),256)
        self.assertEqual(sum(len(r['count_references']) for r in records),224)
        for r in records:
            ids=[e['index'] for e in r['metadata']['core_l2_mapping']]
            action_ids={e['action_id'] for e in r['text_reference']['count_locations']}
            v7.parse_language(r['text_reference'],ids,action_ids)
            self.assertNotIn('assistant',[m['role'] for m in r['input']['messages']])

    def test_language_rejects_invalid_indexes_and_missing_action(self):
        value=dict(error_evidence={'wrong_order':[dict(subtask_index=2,expected='A first',observed='B first')]},count_locations=[])
        with self.assertRaises(ValueError):v7.parse_language(value,[1],set())
        with self.assertRaises(ValueError):v7.parse_language(dict(error_evidence={},count_locations=[]),[1],{'C1'})
        omission=dict(error_evidence={'final_omission':[dict(subtask_index=None,expected='A',observed='absent')]},count_locations=[])
        v7.parse_language(omission,[1],set())

    def test_v6_aggregation_accounts_for_unfinished_actions(self):
        checks={k:{'label':0} for k in v7.NAMES[:-1]}
        result=dict(status='completed',windows=[{'prediction':{'window_checks':checks}}],final_omission={'label':0,'unfinished_actions':[{'subtask_index':1}]})
        self.assertEqual(v7.aggregate_v6(result)['wrong_execution'],1)
        self.assertEqual(v7.aggregate_v6(result)['final_omission'],0)

    def test_count_bridge_does_not_broadcast_or_invent_actions(self):
        labels={k:0 for k in v7.NAMES};labels['object_error']=1
        language=dict(error_evidence={'object_error':[dict(subtask_index=2,expected='correct object',observed='wrong object')]},count_locations=[])
        objects,events,omission,actions=v7.count_first_pass(labels,language,[1,2,3])
        self.assertEqual([r['object']['object_error'] for r in objects],['unknown',1,'unknown'])
        self.assertEqual(actions,[])
        from qwen_counting import count_location_candidates
        locations={'C1':[]}
        recoverable,blocked=count_location_candidates([dict(action_id='C1',sop_clause='count')],locations,objects,events,omission,actions)
        self.assertEqual(recoverable,{})
        self.assertEqual(blocked,set())

    def test_missing_prediction_stays_in_metric_denominator(self):
        records={1:dict(labels={k:1 for k in v7.NAMES}),2:dict(labels={k:0 for k in v7.NAMES})}
        result=v7.metric_report(records,{1:{},2:{k:0 for k in v7.NAMES}},[1,2])
        for metric in result['metrics'].values():
            self.assertEqual(metric['total'],2)
            self.assertEqual(metric['invalid_or_missing'],1)
            self.assertEqual(metric['error_positive']['recall'],0)

    def test_classifier_survives_language_parse_failure_and_fatal_is_not_committed(self):
        from types import SimpleNamespace
        import torch
        from fullvideo_joint_model import decode_classification
        decoded=decode_classification(torch.zeros(1,23))[0]
        class Engine:
            model=object()
            def _infer(self, requests, request_config, **kwargs):
                kwargs['pre_infer_hook']({})
                return [SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='invalid json'),finish_reason='stop')])]
        def hook(model,destination):
            return lambda kwargs:destination.update(decoded)
        record=dict(episode_raw_id=1,input=dict(messages=[dict(role='user',content='video')],images=[]))
        info=dict(episode={'sop':'no repetitions'},events=[],videos={})
        with tempfile.TemporaryDirectory() as folder,patch.object(v7,'classify_hook',hook),patch('strict_windows.effective_timeline',return_value=([{'index':1}],None)):
            args=SimpleNamespace(output_dir=Path(folder),max_new_tokens=8)
            result=v7.evaluate_one(args,record,info,[],Engine(),None)
            self.assertEqual(result['status'],'invalid_model_output')
            self.assertEqual(len(result['classifications']),6)
            self.assertIsNotNone(v7.committed(Path(folder)/'episodes/1'))
        class FatalEngine:
            model=object()
            def _infer(self,*args,**kwargs):raise RuntimeError('synthetic infrastructure failure')
        with tempfile.TemporaryDirectory() as folder,patch.object(v7,'classify_hook',hook),patch('strict_windows.effective_timeline',return_value=([{'index':1}],None)):
            args=SimpleNamespace(output_dir=Path(folder),max_new_tokens=8)
            with self.assertRaisesRegex(RuntimeError,'synthetic'):
                v7.evaluate_one(args,record,info,[],FatalEngine(),None)
            self.assertIsNone(v7.committed(Path(folder)/'episodes/1'))

    def test_real_swift_generation_hook_with_tiny_saved_head(self):
        # Actual Swift encode -> pre_forward -> classification hook -> generation.
        # Small random CPU Qwen; production tokenizer, no production model weights.
        import torch
        import fullvideo_joint_plugin
        from test_fullvideo_joint_model import tiny_model
        from peft import LoraConfig,get_peft_model,PeftModel
        from swift.model import get_processor
        from swift.template import get_template
        from swift.infer_engine import TransformersEngine,InferRequest,RequestConfig
        torch.set_num_threads(2)
        processor=get_processor(v7.shared.MODEL,download_model=False)
        def make_base():
            base=tiny_model()
            base.resize_token_embeddings(len(processor.tokenizer),mean_resizing=False)
            for field,token in [('image_token_id','<|image_pad|>'),('video_token_id','<|video_pad|>'),
                                ('vision_start_token_id','<|vision_start|>'),('vision_end_token_id','<|vision_end|>')]:
                setattr(base.config,field,processor.tokenizer.convert_tokens_to_ids(token))
            base.model_info,base.model_meta=processor.model_info,processor.model_meta
            object.__setattr__(base,'visual',base.model.visual)
            return base
        base=make_base()
        model=get_peft_model(base,LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],modules_to_save=['quality_head'],task_type='CAUSAL_LM')).eval()
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            restored=make_base()
            model=PeftModel.from_pretrained(restored,folder).eval()
            template=get_template(processor,template_type='qwen3_5',enable_thinking=False,add_non_thinking_prefix=True,max_length=128)
            engine=TransformersEngine(model,template=template)
            destination={}
            from PIL import Image
            image=Path(folder)/'frame.png';Image.new('RGB',(64,64)).save(image)
            responses=engine._infer([InferRequest(messages=[dict(role='user',content='Check <image>.')],images=[str(image)])],RequestConfig(max_tokens=2,temperature=0),pre_infer_hook=v7.classify_hook(model,destination))
            self.assertEqual(len(responses),1)
            self.assertEqual(set(destination),set(v7.NAMES))
            for value in destination.values():self.assertAlmostEqual(sum(value['probabilities']),1,places=6)

if __name__=='__main__':unittest.main()
