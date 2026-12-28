"""Count observations, SOP quantities, and recovery candidates."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import qwen_prompt_builders as current
from predict_episode import review_counts


class CountObservationTests(unittest.TestCase):
    def test_count_fps_follows_each_actions_duration(self):
        requirements = current.count_requirements('擦碗两次。刷盒子三次。按压四次。拧开两次。')
        durations = [60, 60.25, 120, 120.25]
        # review_windows adds four seconds of context on either side.
        events = [{'start_s': 10, 'end_s': duration + 2} for duration in durations]
        locations = {item['action_id']: [index] for index, item in enumerate(requirements, 1)}
        samples = []

        def extract(path, times, folder):
            if path.name == 'scene':
                samples.append(len(times))
            return [Path('frame.jpg')] * len(times)

        backend = SimpleNamespace(CAMERAS=current.CAMERAS, duration=lambda _: 140, extract_window_samples=extract,
                                  contact_sheet=lambda *args: b'fixture-sheet')
        videos = {camera: Path(camera) for camera in current.CAMERAS}
        answers = iter(requirements)

        def infer(prompt, images):
            item = next(answers)
            self.assertTrue(all(Path(path).is_file() for path in images))
            self.assertEqual(prompt.count('<image>'), len(images))
            return {'counts': [dict(action_id=item['action_id'], observed_count=item['target_count'],
                                    evidence='Visible motion.')]}

        with tempfile.TemporaryDirectory() as temporary:
            results = review_counts(requirements, locations, events, [], '', videos, Path(temporary), infer,
                                    (None, None, backend, current, None), protocol='subtask_checks_v2',
                                    first_pass=([], [], {'missing_steps': []}, []))
        self.assertEqual(samples, [241, 122, 241, 122])
        self.assertTrue(all(result['verdict'] == 'pass' for result in results.values()))

    def test_target_blind_prompt_keeps_action_positions_and_non_repetition_numbers(self):
        requirements = current.count_requirements('用2厘米宽刷子向右擦三下，向左擦四下；转动旋钮0.25圈')
        self.assertEqual([r['target_count'] for r in requirements], [3, 4, .25])
        for item in requirements:
            aid = item['action_id']
            window = dict(action_id=aid, start_s=1., end_s=2., sample_times_s=[1., 1.5])
            content = current.count_observation_content([item], [window])
            self.assertNotRegex(content, r'三下|四下|0\.25圈|"verdict"|\(required ')
            self.assertEqual(content.count('【待计数动作'), 1)
        self.assertIn('用2厘米宽刷子向右擦【其他动作', requirements[1]['blind_clause'])
        self.assertIn('向左擦【待计数动作', requirements[1]['blind_clause'])

    def test_fractional_observations_are_compared_outside_the_model(self):
        requirements = current.count_requirements('转动旋钮四分之一圈。按压三次。')
        self.assertEqual(requirements[0]['target_phrase'], '四分之一圈')
        def observation(aid, value):
            return dict(action_id=aid, observed_count=value, evidence='Motion at 1.5s.')
        for value, verdict in ((.25, 'pass'), (.5, 'fail'), (None, 'uncertain')):
            parsed = current.parse_count_review({'counts': [observation('C1', value)]},
                                                requirements[:1], observations=True)
            self.assertEqual(parsed['C1']['verdict'], verdict)
        for value in (True, -1, 2.5, float('nan')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                current.parse_count_review({'counts': [observation('C2', value)]},
                                           requirements[1:], observations=True)

    def test_count_recovery_only_accepts_action_candidates(self):
        requirements = current.count_requirements('擦碗2次。刷盒子3次。')
        locations = {'C1': [], 'C2': [2]}
        labels = [{'l2_index': 1, 'object': {'object_error': 0}},
                  {'l2_index': 2, 'object': {'object_error': 1}}]
        events = [{'error_type': 'object_error', 'anchor': 'L2-02',
                   'sop_step': '刷盒子3次', 'expected': '刷盒子3次'}]
        actions = [{'l2_index': 1, 'status': 'completed', 'sop_step': '擦碗2次'}]
        candidates, blocked = current.count_location_candidates(
            requirements, locations, labels, events, {'missing_steps': []}, actions)
        self.assertEqual((candidates, blocked), ({'C1': {1}}, {'C2'}))
        self.assertEqual(locations, {'C1': [], 'C2': []})
        for indexes in ([2], ['Subtask-01']):
            with self.assertRaises(ValueError):
                current.parse_recovery_response(
                    {'count_locations': [{'action_id': 'C1', 'subtask_indexes': indexes}]},
                    requirements[:1], [1, 2], protocol='subtask_checks_v2', candidate_indexes=candidates)


if __name__=='__main__':unittest.main()
