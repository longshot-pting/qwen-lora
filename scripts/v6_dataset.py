"""Prepare, validate and pin the v6 window-label SFT contract on CPU."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

from aggregate_window_labels import ROOT, PROTOCOL, export, sha, convert_sample, prompt_replacements

SOURCE = ROOT / 'data/fine_label_v5_20261202_count_fps421'
DATASET = ROOT / 'data/fine_label_v6_window_checks'
MODEL = Path('/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/panting/glove_data_check/base_models/Qwen3.5-4B')
TEMPLATE = ROOT / 'scripts/prompts/qwen_window_checks_v1.md'
SOURCES = ['scripts/v6_dataset.py', 'scripts/aggregate_window_labels.py',
           'scripts/prompts/qwen_window_checks_v1.md', 'scripts/train.sh',
           'scripts/run_observed_only_experiment.sh', 'scripts/run_v6_experiment.sh',
           'scripts/v6_training_config.sh', 'scripts/v5_training_config.sh',
           'scripts/current_training_dataset.sh', 'scripts/qwen35_chunked_vision.py',
           'scripts/gpu_memory_callback.py']


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def contract():
    return dict(protocol=PROTOCOL, owner='qwen', sources={p: sha(ROOT / p) for p in SOURCES})


def check(dataset, train_dataset=None, image_tokens=512, max_length=65536):
    summary = read(dataset / 'summary.json')
    if summary.get('version') != 'v6' or summary['protocol'] != PROTOCOL:
        raise ValueError('Prepare the v6 dataset first')
    for name, digest in summary['dataset_sha256'].items():
        if sha(dataset / name) != digest:
            raise ValueError(f'Changed v6 artifact: {name}')
    if read(dataset / 'prompt_contract.json') != contract():
        raise ValueError('v6 source/Prompt contract changed; prepare a new version before training')
    report = read(dataset / 'validation_report.json')
    if (report['status'] != 'passed' or image_tokens != 512 or max_length != 65536
            or report['max_sequence_budget'] > max_length):
        raise ValueError('Unvalidated visual or sequence budget')
    if train_dataset is not None and train_dataset.resolve() not in {
            (dataset / n).resolve() for n in ['train_4gpu.jsonl', 'memory_probe_4gpu.jsonl']}:
        raise ValueError('Unpinned training list')
    return dict(version='v6', status='ready', train_rows=7496, val_rows=888,
                image_max_token_num=image_tokens, max_length=max_length,
                max_sequence_budget=report['max_sequence_budget'])


def prepare(dataset):
    # Reuse the frozen v5 split/visual validation, then validate every transformed target and prompt.
    from check_v5_training import check as check_v5
    check_v5(SOURCE, 512, 65536)
    if dataset.exists():
        pending = read(dataset / 'summary.json')
        if pending.get('version') == 'v6' or (dataset / 'prompt_contract.json').exists():
            raise FileExistsError('Completed datasets are immutable; use check or a new output directory')
        # Resume CPU validation of an interrupted export only after verifying its source and outputs.
        if pending.get('source_dataset') != str(SOURCE) or pending.get('protocol') != PROTOCOL:
            raise ValueError('Cannot resume an unrelated dataset')
        for name, digest in pending['source_sha256'].items():
            if sha(SOURCE / name) != digest:
                raise ValueError(f'Changed migration source: {name}')
        for name, digest in pending['dataset_sha256'].items():
            if sha(dataset / name) != digest:
                raise ValueError(f'Changed pending dataset: {name}')
    else:
        export(SOURCE, dataset)
    print('Export verified; checking SFT rows and token budgets.', flush=True)
    if (dataset / 'prompt_template.txt').read_bytes() != TEMPLATE.read_bytes():
        raise ValueError('Exported prompt differs from the reviewed v6 template')
    replacements = prompt_replacements((SOURCE / 'prompt_template.txt').read_text())
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    manifest = [json.loads(s) for s in (SOURCE / 'manifest.jsonl').open()]
    budgets, media, counts = [], set(), Counter()
    for split in ['train', 'val']:
        metadata = [m for m in manifest if m['split'] == split]
        with (SOURCE / f'{split}.jsonl').open() as src, (dataset / f'{split}.jsonl').open() as dst:
            for line, (old, new, meta) in enumerate(zip(src, dst, metadata, strict=True), 1):
                old, new = json.loads(old), json.loads(new)
                if new != convert_sample(old, replacements, meta):
                    raise ValueError(f'Conversion mismatch {split}:{line}')
                if meta['kind'] == 'window' and (len(meta['core_l2_indexes']) > 4 or meta['end_s']-meta['start_s'] >= 80):
                    raise ValueError('Invalid core4/strict80 window')
                text_tokens = sum(len(tokenizer.encode(m['content'], add_special_tokens=False)) for m in new['messages'])
                # Upper bound: per-image cap plus 2048 tokens for chat/vision wrappers.
                budget = text_tokens + len(new['images'])*512 + 2048
                if budget > 65536:
                    raise ValueError(f'Sequence budget exceeded: {split}:{line} = {budget}')
                budgets.append(dict(split=split, line=line, kind=meta['kind'],
                                    episode_raw_id=meta['episode_raw_id'], budget=budget))
                counts[split+'_'+meta['kind']] += 1
                media.update(new['images'])
    # Export converted versions of the same v5 memory-probe inputs for comparability.
    for name in ['memory_probe.jsonl', 'memory_probe_4gpu.jsonl']:
        with (SOURCE / name).open() as src, (dataset / name).open('w') as dst:
            for line in src:
                dst.write(json.dumps(convert_sample(json.loads(line), replacements), ensure_ascii=False)+'\n')
    train = Counter((dataset / 'train.jsonl').read_text().splitlines())
    padded = Counter((dataset / 'train_4gpu.jsonl').read_text().splitlines())
    if train-padded or set(padded)-set(train) or sum((padded-train).values()) != 3:
        raise ValueError('Changed four-GPU padding')
    # The current dataset reuses existing media; check existence, without decoding every image.
    print(f'Checking {len(media)} media paths with 16 concurrent readers.', flush=True)
    paths = sorted(media)
    with ThreadPoolExecutor(max_workers=16) as pool:
        missing = [p for p, exists in zip(paths, pool.map(lambda p: Path(p).is_file(), paths)) if not exists]
    if missing:
        raise ValueError(f'Missing source media: {missing[:3]}')
    report = dict(status='passed', samples=dict(counts), media_files=len(media),
                  max_sequence_budget=max(b['budget'] for b in budgets),
                  longest_samples=sorted(budgets, key=lambda b: b['budget'], reverse=True)[:16],
                  budget_method='tokenized_text_plus_512_per_image_plus_2048_wrappers',
                  evidence_and_auxiliary_fields_preserved=True, prompts_verified=True,
                  train_padding_preserved=True, source_validation_report_sha256=sha(SOURCE/'validation_report.json'))
    write(dataset / 'validation_report.json', report)
    write(dataset / 'prompt_contract.json', contract())
    with (dataset / 'sequence_budgets.jsonl').open('w') as sink:
        for b in budgets:
            sink.write(json.dumps(b)+'\n')
    summary = read(dataset / 'summary.json')
    summary.update(version='v6', prompt_contract=contract(),
                   notes=['Window labels aggregate v5-rank16 targets. Evidence strings, media, count rows and teacher history are preserved.',
                          'Training and CPU validation support window_checks_v1. Legacy closed-loop evaluators require a separate window-level adapter.'])
    for p in dataset.iterdir():
        if p.is_file() and p.name != 'summary.json':
            summary['dataset_sha256'][p.name] = sha(p)
    write(dataset / 'summary.json', summary)
    return check(dataset)


def pin(dataset, output):
    check(dataset)
    if output.exists() and any(output.glob('v*/checkpoint-*')):
        raise ValueError('Use a distinct v6 output directory; implicit resume is not supported')
    output.mkdir(parents=True, exist_ok=True)
    for src, name in [('summary.json', 'training_dataset_summary.json'),
                      ('prompt_contract.json', 'prompt_contract.json'),
                      ('validation_report.json', 'validation_report.json')]:
        target = output / name
        if target.exists() and target.read_bytes() != (dataset / src).read_bytes():
            raise ValueError(f'Existing training snapshot differs: {target}')
        shutil.copyfile(dataset / src, target)
    for rel in SOURCES:
        dest = output / 'qwen_prompt_sources' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'check', 'pin-training'])
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--train-dataset', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--image-max-tokens', type=int, default=512)
    parser.add_argument('--max-length', type=int, default=65536)
    args = parser.parse_args()
    if args.action == 'prepare':
        result = prepare(args.dataset)
    elif args.action == 'check':
        result = check(args.dataset, args.train_dataset, args.image_max_tokens, args.max_length)
    else:
        if args.output is None:
            parser.error('--output is required for pin-training')
        result = pin(args.dataset, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
