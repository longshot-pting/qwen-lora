import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fullvideo_joint_dataset import schema,write,write_rows,rows,sha
from revise_fullvideo_video_reviews import validate_review,revised_target,revise


def decision(name,label):
    return dict(check=name,label=label,reason='Visible source-video basis',confidence='high',
                evidence=([dict(subtask_index=None if name=='final_omission' else 1,
                    expected='Remove the cap.',observed='No cap separation occurs before the endpoint.',start_s=0,end_s=10)]
                    if label==1 else []))


class VideoReviewTest(unittest.TestCase):
    def test_positive_needs_visual_proof_and_valid_omission_anchor(self):
        with TemporaryDirectory() as tmp:
            frame=Path(tmp)/'frame.jpg';frame.write_bytes(b'frame fixture')
            meta=dict(episode_raw_id=1,duration_s=10,core_l2_mapping=[{'index':1}])
            review=dict(video_reviewed=True,viewed_images=[str(frame)],
                        reviewed_ranges=[dict(start_s=0,end_s=10,cameras=['scene','left','right'])],
                        decisions=[decision('final_omission',1)])
            validate_review(review,meta,{'final_omission'})
            broken=copy.deepcopy(review);broken['decisions'][0]['evidence']=[]
            with self.assertRaises(ValueError):validate_review(broken,meta,{'final_omission'})
            broken=copy.deepcopy(review);broken['decisions'][0]['evidence'][0]['subtask_index']=1
            with self.assertRaises(ValueError):validate_review(broken,meta,{'final_omission'})
            broken=copy.deepcopy(review);broken['video_reviewed']=False
            with self.assertRaises(ValueError):validate_review(broken,meta,{'final_omission'})

    def test_labels_and_text_evidence_are_revised_together(self):
        groups=schema()['groups']
        labels=dict(object_error=1,object_visible=0,wrong_order=0,wrong_execution='unknown',extra_action=0,final_omission='unknown')
        meta=dict(episode_labels=labels)
        text=dict(error_evidence={},count_locations=[dict(action_id='C1',subtask_indexes=[1])])
        original=copy.deepcopy(text)
        target=revised_target(meta,text,[decision('object_error',0),decision('wrong_execution',0),decision('final_omission',1)],groups)
        self.assertEqual(target['classification_labels'],[0,0,0,0,0,1])
        self.assertEqual(set(target['text_target']['error_evidence']),{'final_omission'})
        self.assertEqual(target['text_target']['count_locations'],text['count_locations'])
        self.assertEqual(text,original)
        self.assertEqual(set(target['text_target']['error_evidence']['final_omission'][0]),{'subtask_index','expected','observed'})

    def test_exports_and_changed_answer_token_budget(self):
        with TemporaryDirectory() as tmp:
            parent,dataset=Path(tmp)/'parent',Path(tmp)/'revised'
            parent.mkdir();(parent/'episodes').mkdir()
            frame=Path(tmp)/'inspected.jpg';frame.write_bytes(b'frame fixture')
            groups=schema()['groups']
            codes1,codes2=[1,0,0,2,0,2],[0]*6
            metas=[dict(episode_raw_id=i,split=s,kind='full_episode',duration_s=10,
                        core_l2_mapping=[{'index':1}],classification_labels=c,
                        episode_labels={g['name']:g['states'][v] for g,v in zip(groups,c)})
                   for i,s,c in [(1,'train',codes1),(2,'val',codes2)]]
            target=dict(error_evidence={},count_locations=[])
            full=[dict(messages=[dict(role='user',content='Frozen video prompt'),
                                 dict(role='assistant',content=json.dumps(target))],
                       images=[f'/frozen/episodes/{i}/images/first.jpg'],classification_labels=c)
                  for i,c in [(1,codes1),(2,codes2)]]
            count=dict(messages=[dict(role='user',content='Count prompt'),dict(role='assistant',content='Count target')],
                       images=[],classification_labels=[-100]*6)
            count_metas=[dict(episode_raw_id=i,split=s,kind='count_review',classification_labels=[-100]*6)
                         for i,s in [(1,'train'),(2,'val')]]
            training=[metas[0],count_metas[0],metas[1],count_metas[1]]
            files={'manifest.jsonl':metas,'training_manifest.jsonl':training,
                   'target_provenance.jsonl':[dict(m,text_target=target) for m in metas],
                   'episode_train.jsonl':[full[0]],'episode_val.jsonl':[full[1]],
                   'train.jsonl':[full[0],count],'val.jsonl':[full[1],count],
                   'train_4gpu.jsonl':[full[0],count,full[0],count],
                   'memory_probe_4gpu.jsonl':[full[0]]*8,
                   'count_train.jsonl':[count],'count_val.jsonl':[count]}
            for name,values in files.items():write_rows(parent/name,values)
            budgets=[dict(episode_raw_id=m['episode_raw_id'],split=m['split'],kind=m['kind'],sequence_tokens=n)
                     for m,n in zip(training,[10,7,9,7])]
            write_rows(parent/'sequence_budgets.jsonl',budgets)
            report=dict(status='ready',max_length=100,max_sequence_tokens=10,
                        positive_labels_without_language_evidence=[dict(episode_raw_id=1,check='object_error')])
            write(parent/'validation_report.json',report)
            write(parent/'summary.json',dict(classification_schema=schema(),
                  plan_sha256={name:sha(parent/name) for name in files}))
            review=[dict(episode_raw_id=1,video_reviewed=True,viewed_images=[str(frame)],
                reviewed_ranges=[dict(start_s=0,end_s=10,cameras=['scene','left','right'])],
                decisions=[decision('object_error',0),decision('wrong_execution',0),decision('final_omission',1)])]
            source=Path(tmp)/'review.json';write(source,review)
            before={p.name:sha(p) for p in parent.iterdir() if p.is_file()}
            with patch('revise_fullvideo_video_reviews.check',return_value=report), \
                 patch('fullvideo_joint_dataset.count_sample_tokens',return_value=24) as encoder:
                result=revise(parent,dataset,[source])
            self.assertEqual(encoder.call_count,1)
            self.assertEqual(result['targets_reviewed'],3)
            self.assertTrue(result['evidence_supervision_complete'])
            actual=rows(dataset/'train.jsonl')[0]
            self.assertEqual(actual['classification_labels'],[0,0,0,0,0,1])
            self.assertEqual(actual['messages'][0],full[0]['messages'][0])
            self.assertIn('final_omission',json.loads(actual['messages'][-1]['content'])['error_evidence'])
            self.assertEqual(rows(dataset/'sequence_budgets.jsonl')[0]['sequence_tokens'],24)
            self.assertEqual(rows(dataset/'sequence_budgets.jsonl')[1:],budgets[1:])
            self.assertEqual((dataset/'count_train.jsonl').read_bytes(),(parent/'count_train.jsonl').read_bytes())
            self.assertEqual(before,{p.name:sha(p) for p in parent.iterdir() if p.is_file()})


if __name__=='__main__':unittest.main()
