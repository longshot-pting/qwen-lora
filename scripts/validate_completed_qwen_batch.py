"""Validate the pinned Qwen batch on CPU; never train or call a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from export_completed_qwen_batch import (
    TEACHER_REPO, read, rows, write, write_rows, digest, result_digest, compatible_requirements,
)
from count_sampling import count_fps_limit


def validate(dataset, qwen_repo, model, *, reuse_images=False, extend_images=False):
    sys.path.insert(0, str(qwen_repo/'scripts'))
    import qwen_protocol as protocol
    import qwen_prompt_builders as prompts
    from subtask_dataset import check
    from tokenizers import Tokenizer
    from PIL import Image

    aligned = check(dataset, TEACHER_REPO, dataset/'train_4gpu.jsonl')
    summary = read(dataset/'summary.json')
    observation_only = summary.get('count_review_revision') == prompts.COUNT_REVIEW_REVISION
    visual_limit = summary['image_max_token_num']
    strict = summary.get('strict_windows', False)
    unit_timelines = read(dataset/'source_unit_boundaries.json') if strict else {}
    fragment_reviews = {}
    if strict:
        for item in rows(dataset/'fragment_review_manifest.jsonl'):
            if digest(dataset/item['path']) != item['sha256']:
                raise ValueError('Fragment review hash changed')
            fragment_reviews[item['episode_raw_id'],item['original_l2_index']] = read(dataset/item['path'])
    merged_parents = {}
    tokenizer = Tokenizer.from_file(str(model/'tokenizer.json'))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    selected = read(dataset/'bench_selected.json')
    bench = {e['episode_raw_id']:e for e in selected}
    canonical = {r['episode_raw_id']:r for r in rows(dataset/'source_results.jsonl')}
    pins = rows(dataset/'selection_manifest.jsonl')
    if len(bench) != len(selected) or len(pins) != len(bench) or set(bench) != set(canonical):
        raise ValueError('Pinned episode lists differ or contain duplicates')
    for item in pins:
        if result_digest(canonical[item['episode_raw_id']]) != item['source_result_sha256']:
            raise ValueError('Canonical result snapshot hash differs')
        if digest(item['source_l2_path']) != item['source_l2_sha256']:
            raise ValueError('Pinned source L2 changed')
    manifests = rows(dataset/'manifest.jsonl')
    images, ids, budgets, examples, all_coverage, all_counts = set(), {}, [], {}, {}, Counter()
    grid_cache = {}
    exact_counter = None

    def image_grid_tokens(path):
        # Same resize and spatial merge as ms-swift's Qwen3VL/Qwen3.5 image path.
        from qwen_vl_utils.vision_process import smart_resize, IMAGE_MIN_TOKEN_NUM
        if path not in grid_cache:
            config = read(model/'preprocessor_config.json')
            factor = config['patch_size'] * config['merge_size']
            with Image.open(path) as image:
                width, height = image.size
            resized_h, resized_w = smart_resize(height, width, factor=factor,
                min_pixels=IMAGE_MIN_TOKEN_NUM*factor**2, max_pixels=visual_limit*factor**2)
            grid_cache[path] = resized_h*resized_w//factor**2
        return grid_cache[path]
    for split in ('train','val'):
        entries = [m for m in manifests if m['split'] == split]
        samples = rows(dataset/f'{split}.jsonl')
        examples[split] = samples
        if len(entries) != len(samples):
            raise ValueError('Manifest/example count differs')
        ids[split] = {m['episode_raw_id'] for m in entries}
        history = {}
        for line,(manifest,sample) in enumerate(zip(entries,samples),1):
            eid = manifest['episode_raw_id']
            if [m['role'] for m in sample['messages']] != ['user','assistant']:
                raise ValueError('Unexpected message roles')
            content = sample['messages'][0]['content']
            answer = json.loads(sample['messages'][1]['content'])
            if content.count('<image>') != len(sample['images']):
                raise ValueError('Image placeholder count mismatch')
            if '{{' in content:
                raise ValueError('Unbound prompt placeholder')
            images.update(sample['images'])
            sop_text = bench[eid]['sop']
            requirements = prompts.count_requirements(sop_text)
            if not observation_only:
                requirements = compatible_requirements(prompts.legacy_count_requirements(sop_text), requirements)
            if manifest['kind'] == 'window':
                core = manifest['core_l2_indexes']
                intervals = {u['index']:(u['start_s'],u['end_s']) for u in manifest['core_l2_mapping']}
                protocol.parse_window(answer,core,manifest['start_s'],manifest['end_s'],manifest['final_window'],
                    {r['action_id'] for r in requirements},manifest['core_start_s'],manifest['core_end_s'],intervals)
                if len(core) > 4:
                    raise ValueError('Too many whole subtasks in one Qwen window')
                if (manifest['end_s']-manifest['start_s'] >= 80-1e-8) != manifest['duration_limit_exception']:
                    raise ValueError('Unreported duration exception')
                if strict and manifest['duration_limit_exception']:
                    raise ValueError('v4 strict windows may not retain duration exceptions')
                if manifest['duration_limit_exception'] and len(core) != 1:
                    raise ValueError('A duration exception must retain exactly one whole subtask')
                # All five actual label values must equal the pinned canonical
                # labels, including previously approved manual corrections.
                source = {r['l2_index']:r for r in canonical[eid]['l2_labels']}
                for row in answer['subtask_checks']:
                    for kind,dimension in protocol.CHECKS.items():
                        unit = next(u for u in manifest['core_l2_mapping'] if u['index'] == row['subtask_index'])
                        parent = unit.get('original_l2_index', row['subtask_index'])
                        if strict and unit['part_count'] > 1:
                            reviewed = fragment_reviews[eid,parent]['parts'][unit['part_index']-1]
                            expected_label = reviewed['label'][dimension][kind]
                        else:
                            expected_label = source[parent][dimension][kind]
                        if row[kind]['label'] != expected_label:
                            raise ValueError(f'Canonical/reviewed label changed: {eid}/{row["subtask_index"]}/{kind}')
                        merged_parents.setdefault((eid,parent,kind),[]).append(row[kind]['label'])
                all_coverage.setdefault(eid,[]).extend(core)
                previous = history.setdefault(eid,[])
                handoff = 'Actual actions observed in earlier core windows, in their original time order (empty in the first window):\n'
                if handoff not in content:
                    raise ValueError('Cumulative handoff header missing')
                passed = json.JSONDecoder().raw_decode(content.split(handoff,1)[1])[0]
                if passed != previous:
                    raise ValueError('Cumulative action history differs from preceding targets')
                previous.extend({'window_index':manifest['window_index'],**a} for a in answer['observed_actions'])
                if manifest['final_window']:
                    expected_omission = protocol.rename(canonical[eid]['final_omission'])
                    if strict:
                        from prepare_v4_strict_windows import remap_omission
                        parents = {}
                        for u in unit_timelines[str(eid)]:
                            parents.setdefault(u['original_l2_index'],[]).append(u)
                        expected_omission = remap_omission(expected_omission,parents)
                    if answer['final_omission'] != expected_omission:
                        raise ValueError('Final omission or unfinished-action review changed')
            elif manifest['kind'] == 'count_review':
                req = [r for r in requirements if r['action_id'] == manifest['action_id']]
                if len(req) != 1 or len(answer['counts']) != 1 or req[0]['target_count'] != manifest['required_count']:
                    raise ValueError('Count rows must contain one recognized action')
                actual = prompts.parse_count_review(answer, req, observations=observation_only)
                source = {r['action_id']:r for r in canonical[eid]['count_review']}
                action = manifest['action_id']
                if observation_only:
                    old_action = manifest['source_action_id']
                    expected = prompts.observation_target(source[old_action], action)
                    if answer['counts'][0] != expected or actual[action]['verdict'] != source[old_action]['verdict']:
                        raise ValueError('Canonical count answer changed')
                    sampling_path = manifest['source_sampling']
                    if 'training_sampling' in manifest:
                        sampling_path = dataset / manifest['training_sampling']
                    windows = [{**w, 'action_id': action} for w in read(sampling_path)['windows']
                               if w['action_id'] == old_action]
                    if summary.get('count_sampling_policy'):
                        if any(w['fps'] > count_fps_limit(w['end_s'] - w['start_s']) for w in windows):
                            raise ValueError(f'Count sampling rate exceeds the duration limit: {eid}/{action}')
                        if sum(w['sheet_count'] for w in windows) != len(sample['images']):
                            raise ValueError(f'Count sampling and training image counts differ: {eid}/{action}')
                    if content != prompts.count_observation_content(req, windows):
                        raise ValueError('Count review input differs from the target-blind prompt')
                elif answer['counts'][0] != source[action]:
                    raise ValueError('Canonical archived count answer changed')
            else:
                raise ValueError('Unexpected example kind')
            all_counts[f'{split}_{manifest["kind"]}'] += 1
            text = '\n'.join(m['content'] for m in sample['messages'])
            text_tokens = len(tokenizer.encode(text,add_special_tokens=False).ids)
            conservative = text_tokens+len(sample['images'])*visual_limit+2048
            budget = conservative
            visual_tokens = len(sample['images'])*visual_limit
            method = 'per_image_token_cap'
            if conservative > 65536:
                visual_tokens = sum(image_grid_tokens(path) for path in sample['images'])
                budget = text_tokens+visual_tokens+2048
                method = 'actual_resized_image_grid_plus_template_reserve'
                if budget > 65536:
                    if exact_counter is None:
                        from qwen_training_length import TrainingTokenCounter
                        exact_counter = TrainingTokenCounter(model, visual_limit)
                    budget = exact_counter.count(sample)
                    method = 'exact_swift_training_template_and_image_grid'
            budgets.append(dict(split=split,line=line,episode_raw_id=eid,kind=manifest['kind'],
                text_tokens=text_tokens,images=len(sample['images']),visual_tokens=visual_tokens,
                sequence_token_budget_estimate=budget,conservative_token_budget_estimate=conservative,
                budget_method=method))
            if budget > 65536:
                raise ValueError(f'Estimated sequence budget exceeds max_length: {budgets[-1]}')
    benchmark_ids = {e['episode_raw_id'] for e in read(TEACHER_REPO/'benchmark_object_sop_visible_l2_40/bench_selected.json')}
    if ids['train'] & ids['val'] or (ids['train']|ids['val']) & benchmark_ids:
        raise ValueError('Train, validation or Benchmark episode lists overlap')
    if summary.get('approved_split'):
        plan = read(dataset/'split_summary.json')
        for split in ('train','val'):
            expected = read(dataset/f'{split}_episode_ids.json')
            if (len(expected) != len(set(expected)) or set(expected) != ids[split] or
                    {r['episode_raw_id'] for r in pins if r['split'] == split} != ids[split] or
                    plan['counts'][split]['episodes'] != len(ids[split])):
                raise ValueError(f'Exported {split} episodes differ from the approved split')
        reserved = {int(eid) for eid in plan['reserved_episode_reasons']}
        cross_version = read(dataset/'val_cross_version_episode_ids.json')
        if ((ids['train'] | ids['val']) & reserved or not set(cross_version) <= ids['val'] or
                len(set(cross_version)) != plan['counts']['val_cross_version']['episodes']):
            raise ValueError('Reserved or cross-version episode assignment changed')
    else:
        validation_ids = {e['episode_raw_id'] for e in read(REPO.parent/'fine_label_500_20261021/bench_selected.json')}
        if len(ids['train']) != 1000 or not ids['val'] <= validation_ids:
            raise ValueError('Unexpected legacy train size or validation source')
    for eid,indexes in all_coverage.items():
        count = len(unit_timelines[str(eid)]) if strict else bench[eid]['l2_count']
        if indexes != list(range(1,count+1)):
            raise ValueError('Missing/duplicated original or fragment subtask')
    for (eid,parent,kind), values in merged_parents.items():
        value = next(v for v in (1,'unknown',0,'not_applicable') if v in values)
        source = next(r for r in canonical[eid]['l2_labels'] if r['l2_index'] == parent)
        if value != source[protocol.CHECKS[kind]][kind]:
            raise ValueError(f'Merged fragment checks differ from original: {eid}/{parent}/{kind}')
    if set(all_coverage) != set(bench):
        raise ValueError('A selected episode has no main-window examples')
    padded = rows(dataset/'train_4gpu.jsonl')
    padding = read(dataset/'summary.json')['train_4gpu']['padded_from_train_lines']
    if padded != examples['train']+[examples['train'][i-1] for i in padding] or len(padded)%4:
        raise ValueError('Unexpected 4-GPU training padding')

    def verify_image(path):
        p = Path(path)
        if not p.is_relative_to(dataset):
            raise ValueError(f'Training asset outside the published batch: {p}')
        payload = p.read_bytes()
        with Image.open(BytesIO(payload)) as image:
            image.verify()
        return dict(path=str(p.relative_to(dataset)),sha256=hashlib.sha256(payload).hexdigest(),size_bytes=len(payload))

    if reuse_images or extend_images:
        verified = rows(dataset/'image_integrity.jsonl')
        existing = {str(dataset/v['path']) for v in verified}
        if not existing <= images or (reuse_images and existing != images):
            raise ValueError('Previously verified images do not match current examples')
        print(f'Checking relocated sizes for {len(verified)} previously verified images...',flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            actual_sizes = pool.map(lambda v: (dataset/v['path']).stat().st_size, verified)
            if any(size != value['size_bytes'] for size, value in zip(actual_sizes, verified)):
                raise ValueError('A previously verified image changed size')
        print(f'Reusing completed JPEG/hash checks for {len(existing)} unchanged image paths.',flush=True)
        if extend_images:
            new = images - existing
            print(f'Checking {len(new)} added JPEGs and computing image hashes...',flush=True)
            with ThreadPoolExecutor(max_workers=24) as pool:
                verified.extend(pool.map(verify_image, sorted(new)))
            verified.sort(key=lambda row: row['path'])
    else:
        print(f'Checking {len(images)} unique JPEGs and computing image hashes...',flush=True)
        with ThreadPoolExecutor(max_workers=24 if summary.get('approved_split') else 12) as pool:
            verified = list(pool.map(verify_image,sorted(images)))
    write_rows(dataset/'image_integrity.jsonl',verified)
    budgets.sort(key=lambda row:row['sequence_token_budget_estimate'],reverse=True)
    write_rows(dataset/'sequence_budgets.jsonl',budgets)
    write(dataset/'token_budget_plan.json',dict(image_max_token_num=visual_limit,
        max_512=max(b['text_tokens']+b['images']*512+2048 for b in budgets),
        max_adjusted=budgets[0]['sequence_token_budget_estimate'],
        grid_refined_samples=[b for b in budgets if b['budget_method'] != 'per_image_token_cap'],
        note='Start with per-image upper bounds and 2048 template reserve; refine over-limit rows with actual image grids, then the exact ms-swift SFT token stream if needed. No GPU memory measurement.'))
    # Select actual longest token budgets for a future memory probe, without
    # performing a forward pass or requesting a GPU now.
    chosen = budgets[:16]
    probe = [examples[x['split']][x['line']-1] for x in chosen]
    write_rows(dataset/'memory_probe.jsonl',probe)
    write_rows(dataset/'memory_probe_4gpu.jsonl',probe)
    write_rows(dataset/'memory_probe_manifest.jsonl',
        [{k:x[k] for k in ('split','line','episode_raw_id','kind')} for x in chosen])
    summary = read(dataset/'summary.json')
    for name in ('image_integrity.jsonl','sequence_budgets.jsonl','memory_probe.jsonl',
                 'memory_probe_4gpu.jsonl','memory_probe_manifest.jsonl','token_budget_plan.json'):
        summary['dataset_sha256'][name] = digest(dataset/name)
    write(dataset/'summary.json',summary)
    check(dataset, TEACHER_REPO, dataset/'train_4gpu.jsonl')
    report = dict(status='passed',prompt_owner=aligned['prompt_owner'],
        episode_split={k:len(v) for k,v in ids.items()},samples=dict(all_counts),
        original_l2_checked=sum(e['l2_count'] for e in selected),
        effective_subtasks_checked=sum(len(v) for v in all_coverage.values()),
        strict_window_seconds=80 if strict else None,
        max_main_window_seconds=max(m['end_s']-m['start_s'] for m in manifests if m['kind']=='window'),
        merged_fragment_labels_preserved=True,
        train_validation_overlap=[],benchmark_40_overlap=[],
        unique_images_verified=len(verified),image_bytes=sum(v['size_bytes'] for v in verified),
        completed_image_integrity_checks_reused=reuse_images or extend_images,
        max_sequence_token_budget_estimate=budgets[0],sequence_budget_limit=65536,
        visual_tokens_per_image_limit=visual_limit,gpu_memory_probe_executed=False,training_submitted=False,
        canonical_label_values_preserved=True,count_answers_preserved=True,
        duration_exception_windows=summary['duration_exception_windows'],
        omitted_count_examples=summary['omitted_count_examples'])
    write(dataset/'validation_report.json',report)
    summary['dataset_sha256']['validation_report.json'] = digest(dataset/'validation_report.json')
    write(dataset/'summary.json',summary)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=REPO/'data/fine_label_train1000_v4_count_observations')
    parser.add_argument('--qwen-repo',type=Path,default=REPO)
    parser.add_argument('--model',type=Path,default=REPO.parents[3]/'liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B')
    image_checks = parser.add_mutually_exclusive_group()
    image_checks.add_argument('--reuse-image-integrity',action='store_true',
                        help='Reuse completed image checks after a text-only migration; check path set and sizes')
    image_checks.add_argument('--extend-image-integrity',action='store_true',
                        help='Retain verified image paths and verify newly added images in an additive export')
    args=parser.parse_args()
    print(json.dumps(validate(args.dataset.resolve(),args.qwen_repo.resolve(),args.model.resolve(),
                             reuse_images=args.reuse_image_integrity,extend_images=args.extend_image_integrity),
                    ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
