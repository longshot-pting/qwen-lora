"""Regressions for v4's reviewed L2 split and strict-data launch guard."""
import copy,hashlib,json,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_v4_strict_windows import remap_omission,review_row,merged_value
from check_v4_training import check


class V4StrictWindowsTests(unittest.TestCase):
    def test_an_extra_action_after_the_cut_does_not_label_the_first_fragment(self):
        base={'label':{'object':{'object_error':0,'object_visible':0},
                       'sop':{'wrong_order':0,'wrong_execution':0,'extra_action':0}},
              'error_events':[]}
        last=copy.deepcopy(base)
        last['label']['sop']['extra_action']=1
        last['error_events']=[{'dimension':'sop','error_type':'extra_action',
                              'expected':'Operate the zipper','observed':'Folded both sleeves afterwards'}]
        first=review_row(base,1);second=review_row(last,2)
        self.assertEqual(first['extra_action'],{'label':0})
        self.assertEqual(second['extra_action']['evidence'][0]['observed'],'Folded both sleeves afterwards')
        self.assertEqual(merged_value([first['extra_action']['label'],second['extra_action']['label']]),1)

    def test_earlier_unfinished_action_backfill_targets_the_last_fragment(self):
        source={'label':0,'reason':None,'missing_steps':[],
                'unfinished_actions':[{'subtask_index':2,'sop_step':'Finish folding','reason':'Never completed'}]}
        before=copy.deepcopy(source)
        mapped=remap_omission(source,{2:[{'index':2},{'index':3}]})
        self.assertEqual(mapped['unfinished_actions'][0]['subtask_index'],3)
        self.assertEqual(source,before)

    def test_launch_guard_rejects_old_whole_l2_data_even_with_a_passed_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);report=root/'validation_report.json'
            report.write_text('{"status":"passed"}')
            (root/'summary.json').write_text(json.dumps({'strict_windows':False,
                'dataset_sha256':{'validation_report.json':hashlib.sha256(report.read_bytes()).hexdigest()}}))
            with self.assertRaisesRegex(ValueError,'strict80/core4'):
                check(root,512,65536)


if __name__=='__main__':unittest.main()
