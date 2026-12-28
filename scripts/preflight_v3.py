"""Read-only checks for Qwen v3 data, local prompts, model files and token budgets.

No cloud jobs or GPU training are started. --refresh-probe updates only the
memory-test subset to cover the largest current requests.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == '__main__':
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--dataset-dir', type=Path)
    selected, _ = bootstrap.parse_known_args()
    if selected.dataset_dir:
        dataset = selected.dataset_dir.resolve()
        archive = dataset / 'qwen_prompt_sources'
        if archive.is_dir() and not (dataset / 'source_results.jsonl').is_file():
            sys.path.insert(0, str(archive))

import qwen_protocol as qwen
import qwen_prompt_builders as prompts
from subtask_dataset import DEFAULT_OUTPUT, check, sha256
from build_dataset import DEFAULT_TEACHER_REPO
from reexport_short_windows import write_jsonl

DEFAULT_MODEL = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B')


def preflight(dataset, model, output, *, refresh_probe=False):
    aligned = check(dataset, DEFAULT_TEACHER_REPO)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    index = json.loads((model/'model.safetensors.index.json').read_text())
    shards = sorted(set(index['weight_map'].values()))
    if any(not (model/name).is_file() for name in shards):
        raise ValueError('A base-model weight shard is missing')
    summary = json.loads((dataset/'summary.json').read_text())
    if summary.get('whole_subtasks_preserved') and (dataset/'source_results.jsonl').is_file():
        from validate_completed_qwen_batch import validate
        report = validate(dataset.resolve(), Path(__file__).resolve().parents[1], model.resolve())
        report.update(base_model=str(model), weight_shards=shards, dataset=str(dataset.resolve()))
        output.mkdir(parents=True, exist_ok=True)
        (output/'preflight.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        return report
    manifests = [json.loads(s) for s in (dataset/'manifest.jsonl').read_text().splitlines()]
    samples, budgets, image_paths, ids = {}, [], set(), {}
    counts = Counter()
    max_duration = 0.0
    for split in ('train', 'val'):
        entries = [m for m in manifests if m['split'] == split]
        rows = [json.loads(s) for s in (dataset/f'{split}.jsonl').read_text().splitlines()]
        if len(entries) != len(rows):
            raise ValueError('Manifest and sample counts differ')
        ids[split] = {m['episode_raw_id'] for m in entries}
        samples[split] = rows
        for line, (manifest, row) in enumerate(zip(entries, rows), 1):
            content = row['messages'][0]['content']
            answer = json.loads(row['messages'][-1]['content'])
            if content.count('<image>') != len(row['images']):
                raise ValueError('Image placeholder count differs')
            image_paths.update(row['images'])
            if manifest['kind'] == 'window':
                core = manifest['core_l2_indexes']
                duration = manifest['end_s'] - manifest['start_s']
                if not 0 < duration < 80 - 1e-8 or len(core) > 4:
                    raise ValueError('Qwen v3 requires core4 and a shown window strictly below 80 seconds')
                max_duration = max(max_duration, duration)
                task = content.split('Task SOP:\n', 1)[1].split('\n\nWindow and judging scope:', 1)[0]
                req = prompts.count_requirements(task)
                intervals = {u['index']: (u['start_s'], u['end_s']) for u in manifest['core_l2_mapping']}
                qwen.parse_window(answer, core, manifest['start_s'], manifest['end_s'],
                    answer['final_omission'] is not None, {r['action_id'] for r in req},
                    min(a for a, _ in intervals.values()), max(b for _, b in intervals.values()), intervals)
                if 'last_action' in content or 'time_s' in content:
                    raise ValueError('Removed action metadata remains in a Qwen prompt')
            else:
                if set(answer) != {'counts'} or len(answer['counts']) != 1:
                    raise ValueError('Each count sample must review one action')
                if 'verdict' in answer['counts'][0]:
                    match = re.search(r'^- (C\d+): .*? \(required ([^;]+); video interval', content, re.M)
                    if match is None:
                        raise ValueError('Count sample lacks its action ID and required count')
                    parsed_requirement = prompts.count_requirements(match[2])
                    if len(parsed_requirement) != 1:
                        raise ValueError('Count requirement is ambiguous')
                    requirement = {**parsed_requirement[0], 'action_id': match[1]}
                    prompts.parse_count_review(answer, [requirement])
                else:
                    target = manifest['required_count']
                    requirement = dict(action_id=manifest['action_id'], target_count=target,
                                       target_phrase='圈' if target % 1 else '')
                    prompts.parse_count_review(answer, [requirement], observations=True)
            counts[f'{split}_{manifest["kind"]}'] += 1
            text = '\n'.join(m['content'] for m in row['messages'])
            text_tokens = len(tokenizer.encode(text, add_special_tokens=False))
            budget = text_tokens + len(row['images']) * 512 + 2048
            if budget > 65536:
                raise ValueError(f'Estimated sequence budget exceeds max_length at {split}:{line}')
            budgets.append({'split': split, 'line': line, 'episode_raw_id': manifest['episode_raw_id'],
                'kind': manifest['kind'], 'images': len(row['images']), 'text_tokens': text_tokens,
                'sequence_token_budget_estimate': budget})
    if ids['train'] & ids['val'] or len(ids['train']) != 492 or len(ids['val']) != 108:
        raise ValueError('Expected the original disjoint 492/108 episode split')
    print(f'Checking {len(image_paths)} unique image paths...', flush=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        missing = [p for p, exists in zip(image_paths, pool.map(lambda p: Path(p).is_file(), image_paths)) if not exists]
    if missing:
        raise ValueError(f'Missing image paths: {missing[:5]}')
    if refresh_probe:
        selection = [json.loads(s) for s in (dataset/'memory_probe_manifest.jsonl').read_text().splitlines()]
        seen = {(m['split'], m['line']) for m in selection}
        for field in ('sequence_token_budget_estimate', 'text_tokens', 'images'):
            for item in sorted(budgets, key=lambda b: b[field], reverse=True)[:5]:
                if (item['split'], item['line']) not in seen:
                    selection.append({k: item[k] for k in ('split', 'line', 'episode_raw_id', 'kind')})
                    seen.add((item['split'], item['line']))
        probe = [samples[m['split']][m['line']-1] for m in selection]
        padded = list(probe)
        while len(padded) % 4:
            padded.append(probe[len(padded) % len(probe)])
        write_jsonl(dataset/'memory_probe.jsonl', probe)
        write_jsonl(dataset/'memory_probe_4gpu.jsonl', padded)
        write_jsonl(dataset/'memory_probe_manifest.jsonl', selection)
        summary = json.loads((dataset/'summary.json').read_text())
        summary['memory_probe_samples'] = len(probe)
        for path in dataset.glob('memory_probe*.jsonl'):
            summary['dataset_sha256'][path.name] = sha256(path)
        (dataset/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
        check(dataset, DEFAULT_TEACHER_REPO)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output/'sequence_budgets.jsonl', sorted(budgets, key=lambda b:b['sequence_token_budget_estimate'], reverse=True))
    report = {**aligned, 'dataset': str(dataset.resolve()), 'base_model': str(model), 'weight_shards': shards,
        'episode_split': {k: len(v) for k,v in ids.items()}, 'samples': dict(counts),
        'unique_images_checked': len(image_paths), 'max_window_seconds': max_duration,
        'max_sequence_token_budget_estimate': max(budgets, key=lambda b:b['sequence_token_budget_estimate']),
        'visual_tokens_per_image_limit': 512, 'max_length': 65536,
        'token_budget_note': 'text tokens + 512 per image + 2048 template reserve; not a GPU-memory measurement',
        'gpus': 4, 'per_device_batch_size': 1, 'gradient_accumulation_steps': 4, 'effective_batch_size': 16,
        'epochs': 3, 'expected_steps_per_epoch': math.ceil(len(samples['train']) / 16),
        'expected_optimizer_steps': math.ceil(len(samples['train']) / 16) * 3,
        'count_schema_targets_verified': counts['train_count_review'] + counts['val_count_review'],
        'memory_probe_samples_unpadded': len((dataset/'memory_probe.jsonl').read_text().splitlines()),
        'memory_probe_samples_4gpu': len((dataset/'memory_probe_4gpu.jsonl').read_text().splitlines()),
        'gpu_memory_probe_executed': False, 'training_submitted': False,
        'packages_available': {k: importlib.util.find_spec(k) is not None for k in ('torch','transformers','swift','PIL')}}
    (output/'preflight.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--output-dir', type=Path, default=Path('output/v3_preflight'))
    parser.add_argument('--refresh-probe', action='store_true')
    args = parser.parse_args()
    print(json.dumps(preflight(args.dataset_dir,args.model,args.output_dir,refresh_probe=args.refresh_probe),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
