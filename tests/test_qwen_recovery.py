"""Recovery frame timestamps, request alignment, and integer-index validation."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import qwen_recovery as recovery
import qwen_prompt_builders as prompts
import qwen_protocol as qwen
from predict_episode import response_envelope
from window_inputs import request_content


class RecoveryTests(unittest.TestCase):
    def test_one_fps_sampling_rebuilds_all_views_and_aligns_images_with_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def extract(video,times,folder):
                return [f'{video.name}@{t}' for t in times]
            backend=types.SimpleNamespace(extract_window_samples=Mock(side_effect=extract),
                                           contact_sheet=Mock(return_value=b'jpeg'))
            videos={c:Path(c+'.mp4') for c in recovery.CAMERAS}
            req=[{'action_id':'C1','sop_clause':'擦拭2次'}]
            events=[{'start_s':0,'end_s':1} for _ in range(6)]
            events[3]={'start_s':2.25,'end_s':4.25}
            window={'index':3,'start_s':2.25,'end_s':6.8,'core_l2_indexes':[4]}
            original=['original_start.jpg','old_2fps_sheet.jpg','original_end.jpg']
            request,images=recovery.prepare_request('擦拭2次',req,events,window,original,videos,root,backend)
            times=[2.25,3.25,4.25,5.25,6.25]
            self.assertEqual(backend.extract_window_samples.call_count,3)
            for call in backend.extract_window_samples.call_args_list:
                self.assertEqual(call.args[1],times)
            self.assertEqual([c.args[1] for c in backend.contact_sheet.call_args_list],
                             [times[:4],times[4:]])
            self.assertEqual(backend.contact_sheet.call_args_list[0].args[0][1],
                             {c:f'{c}.mp4@3.25' for c in recovery.CAMERAS})
            self.assertEqual(len(images),4)
            self.assertEqual(images[0],original[0]);self.assertEqual(images[-1],original[-1])
            self.assertNotIn(original[1],images)
            for image in images[1:-1]:self.assertEqual(Path(image).read_bytes(),b'jpeg')
            content=request_content(request['contents'][0]['parts'])
            self.assertEqual(content.count('<image>'),len(images))
            self.assertIn('2.25s, 3.25s, 4.25s, 5.25s',content)
            self.assertIn('Sample sheet 2: columns left to right are 6.25s',content)
            self.assertIn('subtask_indexes must be an array of JSON integers',content)
            self.assertIn('Subtask-04 means the integer 4, not its start/end timestamps',content)
            self.assertEqual((root/'prompt.txt').read_text(encoding='utf-8'),content)
            metadata=json.loads((root/'sampling.json').read_text(encoding='utf-8'))
            self.assertEqual(metadata['sample_fps'],1)
            self.assertEqual(metadata['sample_times_s'],times)
            self.assertEqual(metadata['core_subtask_indexes'],[4])
            self.assertEqual(metadata['images'],images)
            self.assertEqual(metadata['contract'],recovery.contract())

    def test_short_window_has_one_sample_and_does_not_sample_beyond_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            backend=types.SimpleNamespace(extract_window_samples=Mock(return_value=['frame']),
                                           contact_sheet=Mock(return_value=b'jpeg'))
            recovery.prepare_request('SOP',[{'action_id':'C1','sop_clause':'press twice'}],
                [{'start_s':10.5,'end_s':10.8}],{'start_s':10.5,'end_s':10.8,'core_l2_indexes':[1]},
                ['start','end'],{c:Path(c) for c in recovery.CAMERAS},Path(tmp),backend)
            self.assertEqual(backend.extract_window_samples.call_args.args[1],[10.5])

    def test_integer_index_is_accepted_but_timestamps_and_invalid_indexes_are_rejected(self):
        requirements=[{'action_id':'C2'}]
        def parse(indexes):
            return prompts.parse_recovery_response(response_envelope({'count_locations':[
                {'action_id':'C2','subtask_indexes':indexes}]}),requirements,[4],protocol=qwen.PROTOCOL)
        self.assertEqual(parse([4]),{'C2':[4]})
        self.assertEqual(parse([]),{'C2':[]})
        for invalid in ([24.67,34.67],[4,4],[5],[True],[4.0]):
            with self.subTest(indexes=invalid),self.assertRaises(ValueError):parse(invalid)


if __name__=='__main__':unittest.main()
