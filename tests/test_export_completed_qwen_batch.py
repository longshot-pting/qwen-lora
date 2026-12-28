"""The export must retain canonical judgments, whole subtasks and valid images."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_completed_qwen_batch as export
from bench import sop_correctness_benchmark as video

import qwen_protocol as qwen
from window_inputs import split_window


class ExportCompletedQwenBatchTests(unittest.TestCase):
    def test_fractional_mismatch_is_excluded_without_dropping_other_counts(self):
        qwen_req = [{'action_id':'C1','target_count':1}, {'action_id':'C2','target_count':3}]
        teacher_req = [{'action_id':'C1','target_count':.25}, {'action_id':'C2','target_count':3}]
        self.assertEqual(export.compatible_requirements(qwen_req,teacher_req),[qwen_req[1]])

    def test_canonical_manual_label_and_endpoint_backfill_survive_new_windows(self):
        events = [{'index':i,'start_s':(i-1)*10.,'end_s':i*10.} for i in (1,2)]
        labels = [{'l2_index':i,'object':{'object_error':0,'object_visible':0},
                   'sop':{'wrong_order':0,'wrong_execution':int(i==1),'extra_action':0,'wrong_count':'not_applicable'},
                   'reasons':{'object':{'object_error':None,'object_visible':None},
                              'sop':{'wrong_order':None,'wrong_execution':'unfinished' if i==1 else None,
                                     'extra_action':None,'wrong_count':None}}} for i in (1,2)]
        result = {'l2_labels':labels,'error_events':[{'dimension':'sop','error_type':'wrong_execution',
                  'anchor':'L2-01','expected':'Finish A','observed':'A stays unfinished',
                  'evidence_start_s':0.,'evidence_end_s':10.}],
                  'count_locations':{},'observed_actions':[{'window_index':1,'l2_index':1,'time_s':1.,
                    'action':'started A','sop_step':'A','status':'in_progress'}],
                  'final_omission':{'label':0,'reason':None,'missing_steps':[],
                    'unfinished_actions':[{'l2_index':1,'sop_step':'A','reason':'unfinished'}]}}
        before = copy.deepcopy(result)
        window = {'core_l2_indexes':[1],'start_s':0.,'end_s':14.,'core_start_s':0.,'core_end_s':10.}
        first = export.wire_for_window(result,window,events,[],False,qwen)
        self.assertEqual(first['subtask_checks'][0]['wrong_execution']['label'],1)
        self.assertEqual(first['subtask_checks'][0]['object_visible']['label'],0)
        self.assertIsNone(first['final_omission'])
        self.assertNotIn('time_s',first['observed_actions'][0])
        final = export.wire_for_window(result,{**window,'core_l2_indexes':[2],'start_s':6.,'end_s':20.,
                  'core_start_s':10.,'core_end_s':20.},events,[],True,qwen)
        self.assertEqual(final['final_omission'],{'label':0,'reason':None,'missing_steps':[],
            'unfinished_actions':[{'subtask_index':1,'sop_step':'A','reason':'unfinished'}]})
        self.assertEqual(result,before)

    def test_long_subtask_is_not_replicated_into_unreviewed_fragments(self):
        events = [{'index':1,'start_s':0.,'end_s':170.}, {'index':2,'start_s':170.,'end_s':180.}]
        original = {'core_l2_indexes':[1,2],'start_s':0.,'end_s':180.}
        plans = list(split_window(original,events,max_core_l2=4,cap_seconds=80))
        self.assertEqual([p['core_l2_indexes'] for p in plans],[[1],[2]])
        self.assertEqual(plans[0]['core_end_s'],170.)

    def test_cropped_images_and_endpoints_use_only_included_teacher_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source=root/'teacher'; source.mkdir()
            Image.new('RGB',(40,30),'red').save(source/'sheet_001.jpg')
            Image.new('RGB',(10,30),'red').save(source/'first_views.jpg')
            Image.new('RGB',(10,30),'red').save(source/'last_views.jpg')
            stage=root/'stage'; output=root/'final'; stage.mkdir()
            assets=export.Assets(stage,output)
            sampling={'sample_times_s':[0.,.5,1.,1.5],'tile_width_px':10,'sheet_count':1,'start_s':0.,'end_s':2.}
            images,groups,endpoints=export.window_images(source,sampling,{'start_s':.4,'end_s':1.4},assets,
                                                        Path('rendered/1/001'),video.jpeg_bytes)
            self.assertEqual(groups,[[.5,1.]])
            self.assertEqual(endpoints,[.5,1.])
            self.assertEqual(len(images),3)
            for path in images:
                with Image.open(stage/Path(path).relative_to(output)) as im:
                    im.verify()
            with Image.open(stage/Path(images[1]).relative_to(output)) as im:
                self.assertEqual(im.width,20)


if __name__ == '__main__':
    unittest.main()
