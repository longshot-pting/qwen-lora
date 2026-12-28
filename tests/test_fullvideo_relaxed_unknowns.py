import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fullvideo_joint_dataset import schema,write,write_rows,rows,sha
from revise_fullvideo_relaxed_unknowns import apply_decisions,revise


class RelaxedUnknownTest(unittest.TestCase):
    def test_visibility_rule_is_limited_to_original_unknown(self):
        labels = dict(object_error=1,object_visible=1,wrong_execution='unknown')
        decisions = [dict(check='wrong_execution',decision='pass',category='button_travel',basis='Only travel unverified')]
        revised,changes = apply_decisions(labels,dict(labels,object_error='unknown'),decisions)
        self.assertEqual(revised,dict(object_error=0,object_visible=1,wrong_execution=0))
        self.assertEqual(len(changes),2)
        known,_ = apply_decisions(labels,dict(labels),decisions)
        self.assertEqual(known['object_error'],1)
        self.assertEqual(labels['wrong_execution'],'unknown')

    def test_stage_unknown_stays_and_known_target_cannot_be_relaxed(self):
        labels = dict(object_error=0,object_visible=0,wrong_execution='unknown')
        kept,changes = apply_decisions(labels,dict(labels),[
            dict(check='wrong_execution',decision='keep_unknown',category='stage',basis='Opening and closing not separable')])
        self.assertEqual(kept,labels)
        self.assertEqual(changes,[])
        with self.assertRaises(ValueError):
            apply_decisions(dict(labels,wrong_execution=1),labels,[
                dict(check='wrong_execution',decision='pass',category='detail',basis='x')])

    def test_full_revision_preserves_answers_counts_and_evidenced_positive(self):
        with TemporaryDirectory() as tmp:
            parent,baseline,dataset = (Path(tmp)/name for name in ('parent','baseline','revised'))
            parent.mkdir(); baseline.mkdir(); (parent/'episodes').mkdir()
            groups = schema()['groups']
            codes = [1,1,0,2,0,0]
            named = {g['name']:g['states'][v] for g,v in zip(groups,codes)}
            metas = [dict(episode_raw_id=eid,split=split,kind='full_episode',
                          episode_labels=copy.deepcopy(named),classification_labels=list(codes))
                     for eid,split in ((1,'train'),(2,'val'))]
            originals = copy.deepcopy(metas)
            originals[0]['episode_labels']['object_error']='unknown'
            originals[0]['classification_labels'][0]=2
            write_rows(baseline/'manifest.jsonl',originals)
            targets = [dict(error_evidence={'object_visible':[{'expected':'visible','observed':'occluded'}]},count_locations=[]),
                       dict(error_evidence={'object_visible':[{'expected':'visible','observed':'occluded'}],
                                            'object_error':[{'expected':'wood','observed':'silicone'}]},count_locations=[])]
            full = [dict(messages=[dict(role='user',content='Frozen prompt'),
                                   dict(role='assistant',content=json.dumps(target))],
                         images=[f'/frozen/episodes/{eid}/images/first_views.jpg'],classification_labels=list(codes))
                    for eid,target in zip((1,2),targets)]
            count = dict(messages=[{'role':'user','content':'count'},{'role':'assistant','content':'count target'}],
                         images=[],classification_labels=[-100]*6)
            files = {'manifest.jsonl':metas,
                     'training_manifest.jsonl':[metas[0],dict(classification_labels=[-100]*6),metas[1],dict(classification_labels=[-100]*6)],
                     'target_provenance.jsonl':[dict(m,text_target=t) for m,t in zip(metas,targets)],
                     'episode_train.jsonl':[full[0]],'episode_val.jsonl':[full[1]],
                     'train.jsonl':[full[0],count],'val.jsonl':[full[1],count],
                     'train_4gpu.jsonl':[full[0],count,full[0],count],
                     'memory_probe_4gpu.jsonl':[full[0]]*8,
                     'count_train.jsonl':[count],'count_val.jsonl':[count]}
            for name,values in files.items():write_rows(parent/name,values)
            report = dict(status='ready',max_sequence_tokens=20)
            write(parent/'validation_report.json',report)
            write_rows(parent/'sequence_budgets.jsonl',[{'sequence_tokens':20}])
            write(parent/'summary.json',dict(classification_schema=schema(),
                  plan_sha256={name:sha(parent/name) for name in files}))
            decisions = [dict(episode_raw_id=1,check='wrong_execution',decision='pass',category='detail',basis='Button travel'),
                         dict(episode_raw_id=2,check='wrong_execution',decision='keep_unknown',category='stage',basis='Unknown phase')]
            decision_path,context = Path(tmp)/'decisions.jsonl',Path(tmp)/'context.jsonl'
            write_rows(decision_path,decisions)
            write_rows(context,[dict(episode_raw_id=r['episode_raw_id'],check=r['check']) for r in decisions])
            before = {p.name:sha(p) for p in parent.iterdir() if p.is_file()}
            with patch('revise_fullvideo_relaxed_unknowns.check',return_value=report):
                revision=revise(parent,baseline,dataset,[decision_path],context)
            self.assertEqual(revision['overrides'],2)
            self.assertEqual(revision['remaining_unknown'],1)
            self.assertEqual(rows(dataset/'episode_train.jsonl')[0]['classification_labels'],[0,1,0,0,0,0])
            self.assertEqual(rows(dataset/'episode_val.jsonl')[0]['classification_labels'],codes)
            self.assertEqual(rows(dataset/'episode_train.jsonl')[0]['messages'],full[0]['messages'])
            for name in ('count_train.jsonl','count_val.jsonl','sequence_budgets.jsonl'):
                self.assertEqual((dataset/name).read_bytes(),(parent/name).read_bytes())
            self.assertEqual(before,{p.name:sha(p) for p in parent.iterdir() if p.is_file()})


if __name__=='__main__':unittest.main()
