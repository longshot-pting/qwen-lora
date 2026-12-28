"""Native transport must preserve the existing closed-loop decisions and timeline."""
import copy
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_v4_episodes as shared
import v5_native_video_evaluation as native
import qwen_prompt_builders as prompts
from count_sampling import count_fps_limit
import prepare_v5_native_video as conversion
from prepare_v5_native_video import LAYOUT, OLD_COUNT
import test_v4_episode_evaluation as baseline_tests


class NativeEvaluationTests(unittest.TestCase):
    def conversion_fixture(self, kind):
        times = [0.123456789, 0.623456789]
        manifest = dict(kind=kind, episode_raw_id=111, source_sampling='deleted/sampling.json')
        if kind == 'window':
            manifest['endpoint_sample_times_s'] = [0., 1.]
            content = (conversion.OLD_WINDOW + '\nFrame layout and sampling interval:\nold layout\n'
                       'First video frames (start pose):\n<image>\n'
                       'Sample sheet 1: columns left to right are 0.12s, 0.62s; three views\n<image>\n'
                       'Last video frames:\n<image>')
            images = ['first.jpg', 'sheet.jpg', 'last.jpg']
        else:
            manifest['source_action_id'] = 'C1'
            content = OLD_COUNT + '\nC1, sheet 1: 0.12s, 0.62s\n<image>'
            images = ['sheet.jpg']
        row = dict(messages=[dict(role='user', content=content),
                             dict(role='assistant', content='{"frozen_reference":true}')], images=images)
        videos = dict.fromkeys(('scene', 'left', 'right'), '/source.mp4')
        return manifest, row, videos, times

    def test_archived_conversion_matches_original_after_sampling_directory_is_deleted(self):
        for kind in ('window', 'count_review'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                manifest, row, videos, times = self.conversion_fixture(kind)
                path = Path(tmp) / manifest['source_sampling']
                path.parent.mkdir()
                sampling = (dict(sample_times_s=times) if kind == 'window' else
                            dict(windows=[dict(action_id='C1', sample_times_s=times)]))
                shared.write(path, sampling)
                original = conversion.convert((manifest, row, videos, Path(tmp)))
                path.unlink()
                with patch.object(conversion, 'read', side_effect=AssertionError('Read deleted teacher files')):
                    restored = conversion.convert_sample(manifest, row, videos, original[0]['times_s'])
                self.assertEqual(restored, original)
                self.assertTrue(set(times) <= set(restored[0]['times_s']))

    def test_initialize_validates_archived_descriptors_without_teacher_sampling_files(self):
        for kind in ('window', 'count_review'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                manifest, row, videos, times = self.conversion_fixture(kind)
                clip, messages = conversion.convert_sample(manifest, row, videos, times)
                descriptor = native.write_descriptor(root/'clips', videos, clip['times_s'], kind, 111)
                sample = dict(messages=messages, videos=[descriptor])
                val = root/'val.jsonl'
                val.write_text(json.dumps(sample) + '\n')
                shared.write(root/'native_video.json', dict(source='/deleted/teacher',
                    files={'val.jsonl': shared.sha(val)}))
                record = dict(row=1, manifest=manifest, sample=row)
                args = SimpleNamespace(adapter=root/'adapter', native_video_dataset=root, input_bundle=root,
                    model='base-model', vision_chunk_patches=native.v5.VISION_CHUNK_PATCHES)
                baseline = dict(checkpoint=str(root/'reference'), dataset_dir=str(root/'dataset'), model='base-model')
                with patch.object(native, 'checkpoint', return_value=(dict(episode_count=1, reference_rows=1), baseline)), \
                     patch.object(shared, 'initialize_runtime', return_value='qwen-runtime'), \
                     patch.object(shared, 'read_groups', return_value={111:[record]}), \
                     patch.object(shared, 'rows', side_effect=lambda p: [sample] if p==val else
                                  [dict(episode_raw_id=111, **videos)]), \
                     patch.object(conversion, 'read', side_effect=AssertionError('Read deleted teacher files')):
                    self.assertEqual(native.initialize(args), 'qwen-runtime')
                    self.assertEqual(args.native_video_rows, {1:sample})
                    # A changed descriptor must fail even when no teacher sampling file exists.
                    with Path(descriptor).open('a') as file:
                        file.write(' ')
                    with self.assertRaisesRegex(ValueError, 'descriptor changed'):
                        native.initialize(args)

    def test_archived_conversion_rejects_invalid_or_unmatched_sampling(self):
        for kind in ('window', 'count_review'):
            manifest, row, videos, times = self.conversion_fixture(kind)
            for invalid in ([], list(reversed(times)), [float('nan')], [-1], [True], times[:1]):
                with self.subTest(kind=kind, times=invalid), self.assertRaises((ValueError, KeyError)):
                    conversion.convert_sample(manifest, row, videos, invalid)
            if kind == 'count_review':
                with self.assertRaisesRegex(ValueError, 'Count sampling differs'):
                    conversion.convert_sample(manifest, row, videos, times+[0.9])

    def launcher_environment(self, root):
        runtime = root / 'bin'
        runtime.mkdir()
        for tool in ('ffmpeg', 'ffprobe'):
            binary = runtime / tool
            binary.write_text('#!/bin/bash\nprintf "%s version test\\n" "${0##*/}"\n')
            binary.chmod(0o755)
        probe = root / 'python-probe'
        probe.write_text('#!/bin/bash\nexec ' + shlex.quote(sys.executable) + " -c " + shlex.quote(
            "import json, shutil, sys; print(json.dumps(dict(arguments=sys.argv[1:], "
            "ffmpeg=shutil.which('ffmpeg'), ffprobe=shutil.which('ffprobe'))))") + ' "$@"\n')
        probe.chmod(0o755)
        return dict(os.environ, PATH='/usr/bin:/bin', FFMPEG_BIN_DIR=str(runtime),
                    PYTHON_BIN=str(probe), DRY_RUN='0')

    def test_launcher_activates_runtime_for_run_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self.launcher_environment(root)
            for action in ('run', 'resume'):
                with self.subTest(action=action):
                    result = subprocess.run(['bash', 'scripts/run_v5_native_video_evaluation.sh', action],
                        cwd=shared.REPO, env=env, text=True, capture_output=True, check=True)
                    probe = json.loads(result.stdout.splitlines()[-1])
                    self.assertEqual(probe['arguments'][2], action)
                    for tool in ('ffmpeg', 'ffprobe'):
                        self.assertEqual(probe[tool], str(root / 'bin' / tool))
                        self.assertIn(f'{tool} version test', result.stdout)

    def test_launcher_rejects_missing_ffprobe_before_python_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self.launcher_environment(root)
            (root / 'bin' / 'ffprobe').unlink()
            result = subprocess.run(['bash', 'scripts/run_v5_native_video_evaluation.sh', 'run'],
                cwd=shared.REPO, env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Missing executable: ' + str(root / 'bin' / 'ffprobe'), result.stderr)
            self.assertEqual(result.stdout, '')

    def test_launcher_preflight_and_merge_do_not_need_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = self.launcher_environment(root)
            env['FFMPEG_BIN_DIR'] = str(root / 'missing')
            for action, dry_run, expected in (('preflight', '0', 'preflight'),
                                               ('run', '1', 'preflight'), ('merge', '0', 'merge')):
                with self.subTest(action=action, dry_run=dry_run):
                    result = subprocess.run(['bash', 'scripts/run_v5_native_video_evaluation.sh', action],
                        cwd=shared.REPO, env=dict(env, DRY_RUN=dry_run), text=True,
                        capture_output=True, check=True)
                    self.assertEqual(json.loads(result.stdout)['arguments'][2], expected)

    def test_cloud_preview_pins_final_video_adapter_and_four_gpus(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith('BAIGE_')}
        env['DRY_RUN'] = '1'
        result = json.loads(subprocess.check_output(['bash', 'scripts/submit_baige_train.sh',
            'eval-v5-video-rank16'], cwd=shared.REPO, env=env, text=True))
        self.assertFalse(result['submitted'])
        self.assertEqual(result['gpus'], 4)
        self.assertEqual(result['evaluation']['protocol'], native.PROTOCOL)
        self.assertFalse(result['evaluation']['teacher_history_used'])
        self.assertEqual(result['evaluation']['reference_rows'], 888)
        self.assertEqual(result['evaluation']['checkpoint'], str(native.DEFAULT_ADAPTER))
        self.assertEqual(result['job_name'], native.DEFAULT_OUTPUT.name)
        self.assertEqual(result['environment']['EVAL_ACTION'], 'run')
        self.assertEqual(result['environment']['EVAL_BUNDLE_DIR'], str(native.v5.DEFAULT_BUNDLE))
        self.assertEqual(result['environment']['EVAL_VIDEO_DATASET'], str(native.DATASET))
        self.assertEqual(result['evaluation']['video_dataset'], str(native.DATASET))
        self.assertIn('EVAL_OUTPUT="${EVAL_OUTPUT:-$PWD/output/$AIHC_JOB_NAME}"', result['command'])
        self.assertIn('run_v5_native_video_evaluation.sh', result['command'])

    def test_count_times_and_prompt_match_v5_without_jpeg_generation(self):
        backend = SimpleNamespace(extract_window_samples=lambda video, times, output: list(times),
                                  contact_sheet=lambda points, stamps, width: b'fake-jpeg')
        requirements = [dict(action_id='C1', sop_clause='擦碗2次', blind_clause='擦碗', target_count=2, target_phrase='2次')]
        videos = dict.fromkeys(('scene', 'left', 'right'), Path('/source.mp4'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media = native.EpisodeMedia(None, 111, [], {}, root)
            for duration in (59.5, 60.1, 120.1):
                rate = count_fps_limit(duration)
                window = dict(action_id='C1', start_s=10.3, end_s=10.3+duration,
                              sample_fps=rate, l2_indexes=[2])
                options = dict(fps=rate, protocol='subtask_checks_v2', cycle_units=True,
                               motion_proxy_inference=True, max_request_bytes=18*1024*1024)
                old_request, old = prompts.prepare_count_review(videos, requirements, [window],
                    root/f'old-{rate}', video_backend=backend, **options)
                request, new = media.prepare_count(videos, requirements, [window], root/f'new-{rate}', **options)
                self.assertEqual(old['windows'], new['windows'])
                expected = old_request['contents'][0]['parts'][0]['text'].replace(OLD_COUNT, LAYOUT).rstrip()+'\n<video>'
                self.assertEqual(request['contents'][0]['parts'][0]['text'], expected)
                descriptor = Path(new['video_descriptors'][0])
                self.assertEqual(shared.sha(descriptor)+'.clip.json', descriptor.name)
                self.assertEqual(shared.read(descriptor)['times_s'], old['windows'][0]['sample_times_s'])
                self.assertFalse(list(descriptor.parent.glob('*.jpg')))

    def test_model_history_recovery_and_count_use_videos_and_keep_v5_scoring(self):
        evaluate_episode = shared.evaluate_episode
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def with_native(args, eid, records, info, engine, upstream):
                args.native_video_dataset = root/'native'
                args.native_video_rows = {}
                for record in records:
                    if record['manifest']['kind'] != 'window':
                        continue
                    number = record['manifest']['window_index']
                    record['sample']['images'] = [f'{number}.jpg']
                    record['sample']['messages'][0]['content'] += '\n<image>'
                    sample = copy.deepcopy(record['sample'])
                    sample.pop('images')
                    sample['messages'][0]['content'] = sample['messages'][0]['content'].replace('<image>', '<video>')
                    sample['videos'] = [native.write_descriptor(root/'clips', info['videos'],
                        [2.*(number-1), 2.*number-.1], 'window', eid)]
                    args.native_video_rows[record['row']] = sample
                return evaluate_episode(args, eid, records, info, engine, upstream)
            with patch.object(shared, 'evaluate_episode', side_effect=with_native), patch.object(shared, 'PROTOCOL', native.PROTOCOL):
                records, requests = baseline_tests.V4EvaluationTests().run_episode(root, recovery=True)
                self.assertTrue(requests)
                self.assertTrue(all(getattr(r, 'videos', None) and not getattr(r, 'images', []) for r in requests))
                self.assertTrue(all(r.messages[0]['content'].count('<video>') == 1 for r in requests))
                self.assertTrue(all('TEACHER_ACTION' not in r.messages[0]['content'] for r in requests))
                second = [r for r in requests if 'Call 2;' in r.messages[0]['content']][0]
                self.assertIn('MODEL_ACTION_1', second.messages[0]['content'])
                recovery = [r for r in requests if r.messages[0]['content'].startswith('Locate the listed SOP actions')]
                self.assertTrue(recovery)
                self.assertTrue(all(LAYOUT in r.messages[0]['content'] for r in recovery))
                result = shared.committed_episode(root/'episodes/111', 111, records)
                self.assertEqual(result['status'], 'completed')
                self.assertEqual(result['predictions'][-1]['prediction']['counts'][0]['verdict'], 'pass')
                self.assertTrue(result['predictions'][-1]['input_videos'])
                args = SimpleNamespace(output_dir=root, adapter=native.DEFAULT_ADAPTER,
                    native_video_dataset=root/'native', vision_chunk_patches=16384)
                shared.merge(args, {111: records}, dict(input_policy='native video', cohorts={}))
                metrics = shared.read(root/'metrics.json')
                self.assertTrue(metrics['native_video'])
                self.assertFalse(metrics['teacher_history_used'])
                self.assertEqual(metrics['generated_quality']['valid_requests'], 3)
                html = (root/'semantic_review.html').read_text()
                self.assertIn('input_video_metadata', html)
                self.assertIn('原生三视角视频', html)


if __name__ == '__main__':
    unittest.main()
