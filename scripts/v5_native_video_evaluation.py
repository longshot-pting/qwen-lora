"""Native-video transport for the existing v5 episode closed-loop evaluator."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import evaluate_v4_episodes as shared
import v5_episode_evaluation as v5

PROTOCOL = 'qwen_v5_native_video_episode_closed_loop_v1'
DATASET = shared.REPO / 'data/v5_native_video_rank16'
DEFAULT_ADAPTER = shared.CHECKPOINT_ROOT / ('ei-songlinze-qwen35-sft-20261205-v5-video-rank16-retry2/'
                                 'v0-20261205-142100/checkpoint-1407')
DEFAULT_OUTPUT = shared.REPO / 'output/ei-songlinze-qwen35-test-20261207-v5-video-rank16-closedloop-retry1'


def checkpoint(adapter, dataset, bundle, *, full_merger=False):
    manifest, baseline = v5.load_bundle(bundle, 'rank16')
    training = v5.checkpoint_metadata(adapter, 16, 64, baseline['final_step'], baseline['final_step'])
    expected = dict(model=baseline['model'], tuner_type='lora', max_length=65536,
                    torch_dtype='bfloat16', template='qwen3_5', enable_thinking=False,
                    add_non_thinking_prefix=True, freeze_vit=True, freeze_aligner=not full_merger)
    if any(training.get(k) != v for k, v in expected.items()):
        raise ValueError('Video checkpoint does not match the v5-rank16 inference contract')
    if training['val_dataset'] != [str(dataset / 'val.jsonl')]:
        raise ValueError('Video evaluation data is not the checkpoint validation dataset')
    plugins = {Path(p).name for p in training['external_plugins']}
    if not {'qwen35_native_template.py', 'qwen35_native_chunks.py'} <= plugins:
        raise ValueError('Expected a checkpoint trained with native video plugins')
    if full_merger:
        from v5_video_merger_config import validate_checkpoint
        validate_checkpoint(adapter)
    return manifest, baseline


def initialize(args):
    """Verify all 888 pairings, including prompts, targets, cameras and sampling."""
    from prepare_v5_native_video import convert_sample
    options = {'full_merger': True} if getattr(args, 'full_merger', False) else {}
    manifest, baseline = checkpoint(args.adapter, args.native_video_dataset, args.input_bundle, **options)
    args.reference_adapter = Path(baseline['checkpoint'])
    args.dataset_dir = Path(baseline['dataset_dir'])
    if args.model != baseline['model'] or args.vision_chunk_patches != v5.VISION_CHUNK_PATCHES:
        raise ValueError('Expected the same v5 base model and 16384-patch vision budget')
    qwen = shared.initialize_runtime(args.reference_adapter)
    report_path = args.native_video_dataset / 'native_video.json'
    report = shared.read(report_path)
    val = args.native_video_dataset / 'val.jsonl'
    if shared.sha(val) != report['files']['val.jsonl']:
        raise ValueError('Native video validation data changed')
    groups = shared.read_groups(args.input_bundle / 'inputs')
    ordered = sorted((r for records in groups.values() for r in records), key=lambda r: r['row'])
    samples = shared.rows(val)
    videos = {v['episode_raw_id']: v for v in shared.rows(args.input_bundle / 'inputs/video_manifest.jsonl')}
    descriptors = {}
    args.native_video_rows = {}
    for record, sample in zip(ordered, samples, strict=True):
        if len(sample.get('videos', [])) != 1:
            raise ValueError(f"Expected one native video descriptor at row {record['row']}")
        descriptor = Path(sample['videos'][0])
        content_hash = shared.sha(descriptor)
        if descriptor.name != content_hash + '.clip.json':
            raise ValueError(f'Native video descriptor changed: {descriptor}')
        archived = shared.read(descriptor)
        # val.jsonl's pinned hash fixes each descriptor's content hash. Use its
        # exact timestamps without depending on deleted teacher work directories.
        # Rebuild prompts and match captions/endpoints, cameras, IDs and targets
        # against the independent frozen v5 reference rows below.
        clip, messages = convert_sample(record['manifest'], record['sample'],
            videos[record['manifest']['episode_raw_id']], archived['times_s'])
        if (archived != clip or sample['messages'] != messages or sample.get('images')):
            raise ValueError(f"Native video differs from the v5 conversion at row {record['row']}")
        descriptors[str(descriptor)] = content_hash
        args.native_video_rows[record['row']] = sample
    if (len(groups), len(samples)) != (manifest['episode_count'], manifest['reference_rows']):
        raise ValueError('Native video evaluation does not cover the exact v5 test set')
    args.native_video_pin = dict(validation_sha256=shared.sha(val), report_sha256=shared.sha(report_path),
        descriptors=descriptors, reference_checkpoint=baseline['checkpoint'],
        video_spatial_tokens=256, timestamp_policy='absolute episode seconds',
        main_endpoints='merged into video, deduplicated',
        count_sampling='same model localization/recovery and 4/2/1 FPS as v5',
        recovery_sampling='same main-window sampling as v5 count_observation_v1')
    return qwen


def write_descriptor(output, cameras, times, kind, eid):
    if not times or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('Video times must be nonempty and strictly increasing')
    output.mkdir(parents=True, exist_ok=True)
    data = dict(cameras={k: str(cameras[k]) for k in ('scene', 'left', 'right')},
                times_s=times, kind=kind, episode_raw_id=eid)
    content = (json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    path = output / (hashlib.sha256(content).hexdigest() + '.clip.json')
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f'Descriptor content changed: {path}')
    path.write_bytes(content)
    return str(path.resolve())


class EpisodeMedia:
    """Keep model history/localization in predict_episode; adapt only its media."""
    def __init__(self, args, eid, records, info, output):
        self.args, self.eid, self.records, self.info, self.output = args, eid, records, info, output

    def request(self, kind, identity, content, images):
        from prepare_v5_native_video import LAYOUT
        if kind == 'window':
            record, = [r for r in self.records if r['manifest']['kind'] == 'window'
                       and r['manifest']['window_index'] == identity]
            sample = self.args.native_video_rows[record['row']]
            # Bind only the actual model-generated history from the pipeline.
            _, tail = content.split(shared.HISTORY_START, 1)
            history, _ = tail.split(shared.HISTORY_END, 1)
            actions = json.loads(history)
            import qwen_protocol as qwen
            prompt = qwen.bind_handoff(shared.unbind_teacher_history(sample['messages'][0]['content']), actions)
            return dict(messages=[dict(role='user', content=prompt)], videos=list(sample['videos']))
        if kind == 'recovery':
            # v5 count_observation_v1 recovery uses the current main-window frames.
            record, = [r for r in self.records if r['manifest']['kind'] == 'window'
                       and list(r['sample']['images']) == list(images)]
            descriptor = self.args.native_video_rows[record['row']]['videos'][0]
            if '<image>' in content:
                raise ValueError('Unexpected contact-sheet markup in v5 recovery prompt')
            return dict(messages=[dict(role='user', content=content.rstrip() + '\n' + LAYOUT + '\n<video>')],
                        videos=[descriptor])
        if kind != 'count' or len(images) != 1 or not str(images[0]).endswith('.clip.json'):
            raise ValueError('Native video count review must receive one sampling descriptor')
        if content.count('<video>') != 1 or '<image>' in content:
            raise ValueError('Unexpected native count media placeholders')
        return dict(messages=[dict(role='user', content=content)], videos=list(images))

    def prepare_count(self, videos, requirements, windows, output, *, fps, **options):
        """Use v5's exact inclusive linspace and prompt without rendering JPEG sheets."""
        import qwen_prompt_builders as prompts
        from prepare_v5_native_video import LAYOUT, OLD_COUNT
        if len(windows) != 1 or len(requirements) != 1:
            raise ValueError('Closed-loop count review requires a single action per call')
        window = windows[0]
        start, end = window['start_s'], window['end_s']
        rate = window['sample_fps']
        if rate != fps or rate not in (1, 2, 4) or end <= start:
            raise ValueError('Invalid v5 count sampling policy')
        count = max(2, math.ceil((end-start)*rate)+1)
        times = [start + index*(end-start)/(count-1) for index in range(count)]
        metadata = {**window, 'fps': rate, 'sample_times_s': times, 'sheet_count': math.ceil(count/4)}
        prompt = prompts.count_review_prompt(requirements, [metadata], cycle_units=True,
            motion_proxy_inference=True, protocol=options['protocol'], blind=True)
        if prompt.count(OLD_COUNT) != 1:
            raise ValueError('Unrecognized v5 count prompt')
        prompt = prompt.replace(OLD_COUNT, LAYOUT).rstrip() + '\n<video>'
        descriptor = write_descriptor(output, videos, times, 'count_review', self.eid)
        sampling = dict(windows=[metadata], requested_fps=fps, video_descriptors=[descriptor])
        shared.write(output / 'sampling.json', sampling)
        (output / 'prompt.txt').write_text(prompt, encoding='utf-8')
        return {'contents': [{'parts': [{'text': prompt}]}]}, sampling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('describe', 'preflight', 'run', 'resume', 'merge'))
    parser.add_argument('--bundle-dir', type=Path, default=v5.DEFAULT_BUNDLE)
    parser.add_argument('--adapter', type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument('--dataset-dir', type=Path, default=DATASET)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--devices')
    parser.add_argument('--full-merger', action='store_true', help='Use a validated full-merger v5-video adapter')
    parser.add_argument('--max-new-tokens', type=int, default=8192)
    args = parser.parse_args()
    args.adapter, args.dataset_dir, args.bundle_dir = args.adapter.resolve(), args.dataset_dir.resolve(), args.bundle_dir.resolve()
    manifest, baseline = checkpoint(args.adapter, args.dataset_dir, args.bundle_dir, full_merger=args.full_merger)
    if args.action == 'describe':
        print(json.dumps(dict(variant='video-rank16-merger' if args.full_merger else 'video-rank16',
            protocol=PROTOCOL, full_merger=args.full_merger, teacher_history_used=False,
            checkpoint=str(args.adapter), checkpoint_ready=True, bundle=str(args.bundle_dir),
            video_dataset=str(args.dataset_dir), episodes=manifest['episode_count'],
            reference_rows=manifest['reference_rows'], cohorts=manifest['cohorts'])))
        return
    command = [sys.executable, '-u', str(shared.REPO/'scripts/evaluate_v4_episodes.py'),
        '--adapter', str(args.adapter), '--model', baseline['model'], '--input-bundle', str(args.bundle_dir),
        '--native-video-dataset', str(args.dataset_dir), '--dataset-dir', baseline['dataset_dir'],
        '--vision-chunk-patches', str(v5.VISION_CHUNK_PATCHES), '--output-dir', str(args.output_dir),
        '--max-new-tokens', str(args.max_new_tokens)]
    if args.devices:
        command += ['--devices', args.devices]
    if args.full_merger:
        command += ['--full-merger']
    if args.action == 'preflight':
        if (args.output_dir / 'episode_plan.json').exists():
            command.append('--resume')
        command.append('--plan-only')
    elif args.action == 'run' and (args.output_dir / 'episode_plan.json').exists():
        if (args.output_dir / 'episodes').exists():
            parser.error('Existing episode outputs: use resume or a new output directory')
        command.append('--resume')
    else:
        command += {'resume': ['--resume'], 'merge': ['--merge-only']}.get(args.action, [])
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
