"""Apply episode exclusions to every training protocol without altering frozen sources.

Hashed-image samples are identified through their aligned source manifests;
native-video samples through their content-addressed clip descriptors. Retained
JSONL lines are copied verbatim. Validation data is never filtered.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'data/training_exclusions.json'
INDEX = ROOT / 'data/training_excluded_media.json'
FILTER_BLOCK = '''# Exclusions apply after checking the frozen protocol, to every training version.
exclusion_python="${PROTOCOL_PYTHON:-${repo_root}/.venv/bin/python}"
train_dataset="$("$exclusion_python" "$repo_root/scripts/training_exclusions.py" --input "$train_dataset")"

'''
PIN_BLOCK = '''  "$exclusion_python" "$repo_root/scripts/training_exclusions.py" \\
    --input "$train_dataset" --pin-output "$output_dir"
'''
V6_BLOCK = '''  dataset_dir="$("$protocol_python" "$repo_root/scripts/training_exclusions.py" --v6-dataset "$dataset_dir")"
'''


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def signature(row):
    return hashlib.sha256(json.dumps({k:row[k] for k in ('images', 'videos') if k in row},
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def build_index(data_root=ROOT/'data', registry=REGISTRY, output=INDEX):
    blocked = {r['episode_raw_id'] for r in read(registry)['episodes']}
    signatures, sources, coverage = {}, {}, {}
    for directory in sorted(Path(data_root).iterdir()):
        if not directory.is_dir():
            continue
        manifest = next((directory/n for n in ('training_manifest.jsonl', 'manifest.jsonl')
                         if (directory/n).is_file()), None)
        if manifest is None:
            continue
        metas = [json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
        coverage[directory.name] = sorted({m['episode_raw_id'] for m in metas
            if m.get('split') == 'train' and m.get('episode_raw_id') in blocked})
        train = directory/'train.jsonl'
        if not train.is_file():
            continue
        sources[str(manifest.resolve())] = digest(manifest)
        sources[str(train.resolve())] = digest(train)
        with train.open() as stream:
            for meta, line in zip((m for m in metas if m['split']=='train'), stream, strict=True):
                eid = meta['episode_raw_id']
                if eid in blocked and any(json.loads(line).get(k) for k in ('images','videos')):
                    key = signature(json.loads(line))
                    if key in signatures and signatures[key] != eid:
                        raise ValueError('Ambiguous excluded sample media')
                    signatures[key] = eid
    result = dict(registry_sha256=digest(registry), media_signatures=signatures,
                  source_sha256=sources, manifest_episode_coverage=coverage)
    write(output, result)
    return result


def episode_id(row, index):
    if type(row.get('episode_raw_id')) is int:
        return row['episode_raw_id']
    key = signature(row)
    if key in index['media_signatures']:
        return index['media_signatures'][key]
    for item in row.get('videos', []):
        if isinstance(item, str) and item.endswith('.clip.json'):
            return read(item)['episode_raw_id']
    for item in row.get('images', []):
        match = re.search(r'/episodes/(\d+)/', str(item))
        if match:
            return int(match.group(1))
    return None


def materialize(source, registry=REGISTRY, index_path=INDEX):
    source = Path(source).resolve()
    rules, index = read(registry), read(index_path)
    if index['registry_sha256'] != digest(registry):
        raise ValueError('Exclusion media index is stale; rebuild before training')
    blocked = {r['episode_raw_id'] for r in rules['episodes']}
    source_hash = digest(source)
    canonical = source.parent/'train.jsonl'
    local_manifest = next((source.parent/n for n in ('training_manifest.jsonl','manifest.jsonl')
                           if (source.parent/n).is_file()),None)
    if local_manifest is not None and canonical.is_file():
        for path in (local_manifest,canonical):
            if index['source_sha256'].get(str(path.resolve())) != digest(path):
                raise ValueError('New or changed training dataset: rebuild exclusion media index before training')
    key = hashlib.sha256((str(source)+source_hash+digest(registry)+digest(index_path)).encode()).hexdigest()[:20]
    directory = source.parent/'training_inputs'/key
    target, metadata = directory/source.name, directory/'exclusion_manifest.json'
    if metadata.exists():
        info = read(metadata)
        if info['source_sha256'] != source_hash or digest(target) != info['training_sha256']:
            raise ValueError('Frozen filtered training input has changed')
        return target, info
    directory.mkdir(parents=True, exist_ok=True)
    removed, kept, padding, first = Counter(), 0, 0, []
    # Each process writes its own staging file; concurrent ranks publish the
    # same bytes atomically instead of sharing a writable temporary file.
    with tempfile.NamedTemporaryFile(dir=directory, mode='wb', delete=False) as out:
        stage = Path(out.name)
        with source.open('rb') as stream:
            for line in stream:
                if not line.strip():
                    continue
                eid = episode_id(json.loads(line), index)
                if eid in blocked:
                    removed[eid] += 1
                else:
                    if not line.endswith(b'\n'):
                        line += b'\n'
                    out.write(line)
                    kept += 1
                    if len(first) < 4:
                        first.append(line)
        if not kept:
            stage.unlink()
            raise ValueError('Episode exclusions leave no training examples')
        if '4gpu' in source.stem:
            padding = -kept % 4
            for i in range(padding):
                out.write(first[i % len(first)])
    if digest(source) != source_hash:
        stage.unlink()
        raise ValueError('Training source changed during filtering')
    stage.replace(target)
    info = dict(source=str(source), source_sha256=source_hash,
                training_file=str(target), training_sha256=digest(target),
                registry=str(Path(registry).resolve()), registry_sha256=digest(registry),
                media_index=str(Path(index_path).resolve()), media_index_sha256=digest(index_path),
                excluded_episode_ids=sorted(blocked), removed_rows=dict(removed),
                retained_source_rows=kept, padding_rows=padding, training_rows=kept+padding,
                validation_unchanged=True)
    write(metadata, info)
    return target, info


def pin(target, output, registry=REGISTRY, index_path=INDEX):
    target, output = Path(target), Path(output)/'training_exclusion_snapshot'
    output.mkdir(parents=True, exist_ok=True)
    for source, name in ((target, 'train.jsonl'),
                         (target.parent/'exclusion_manifest.json', 'exclusion_manifest.json'),
                         (Path(registry), 'training_exclusions.json'),
                         (Path(index_path), 'training_excluded_media.json'),
                         (Path(__file__), 'training_exclusions.py')):
        destination = output/name
        if destination.exists() and digest(destination) != digest(source):
            raise ValueError(f'Existing training exclusion snapshot differs: {destination}')
        shutil.copy2(source, destination)


def refresh_v6_protocol(dataset, repo=ROOT):
    """Create an independent launcher-contract revision; retain strict checking.

    Accept only the three exact exclusion integration blocks in train.sh. Every
    other source and every dataset artifact must match the frozen v6 contract.
    """
    from v6_dataset import contract
    dataset,repo=Path(dataset).resolve(),Path(repo)
    frozen,current=read(dataset/'prompt_contract.json'),contract()
    if frozen==current:
        return dataset
    if (frozen.get('protocol'),frozen.get('owner')) != (current['protocol'],current['owner']):
        raise ValueError('Changed v6 protocol ownership')
    changed={k for k in set(frozen['sources'])|set(current['sources'])
             if frozen['sources'].get(k)!=current['sources'].get(k)}
    if changed != {'scripts/train.sh'}:
        raise ValueError(f'Only the explicit training exclusion integration may refresh v6: {sorted(changed)}')
    launcher=(repo/'scripts/train.sh').read_text()
    for block in (FILTER_BLOCK,PIN_BLOCK,V6_BLOCK):
        if launcher.count(block)!=1:
            raise ValueError('Training launcher differs from the reviewed exclusion integration')
        launcher=launcher.replace(block,'')
    if hashlib.sha256(launcher.encode()).hexdigest()!=frozen['sources']['scripts/train.sh']:
        raise ValueError('Training launcher has changes beyond episode exclusions')
    summary=read(dataset/'summary.json')
    for name,h in summary['dataset_sha256'].items():
        if digest(dataset/name)!=h:
            raise ValueError(f'Frozen v6 artifact changed: {name}')
    key=hashlib.sha256((json.dumps(current,sort_keys=True)+digest(Path(__file__))).encode()).hexdigest()[:20]
    output=dataset/'training_protocols'/key
    if (output/'summary.json').exists():
        return output
    output.mkdir(parents=True,exist_ok=True)
    for source in dataset.iterdir():
        if source.name in {'summary.json','prompt_contract.json','training_inputs','training_protocols'}:
            continue
        (output/source.name).symlink_to(source,target_is_directory=source.is_dir())
    write(output/'prompt_contract.json',current)
    revision=dict(parent_dataset=str(dataset),parent_summary_sha256=digest(dataset/'summary.json'),
        parent_prompt_contract_sha256=digest(dataset/'prompt_contract.json'),
        training_launcher_original_sha256=frozen['sources']['scripts/train.sh'],
        training_launcher_current_sha256=current['sources']['scripts/train.sh'],
        exclusion_helper_sha256=digest(Path(__file__)),
        change='Only integrate explicit global episode exclusions; original launcher recovered byte-for-byte',
        samples_labels_prompts_and_validation_unchanged=True)
    write(output/'protocol_revision.json',revision)
    updated=copy.deepcopy(summary)
    updated['prompt_contract']=current
    updated['training_exclusion_protocol_revision']=revision
    for name in ('prompt_contract.json','protocol_revision.json'):
        updated['dataset_sha256'][name]=digest(output/name)
    write(output/'summary.json',updated)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path)
    p.add_argument('--build-index', action='store_true')
    p.add_argument('--materialize-all', action='store_true')
    p.add_argument('--pin-output', type=Path)
    p.add_argument('--report', type=Path)
    p.add_argument('--v6-dataset',type=Path)
    args = p.parse_args()
    if args.v6_dataset:
        print(refresh_v6_protocol(args.v6_dataset))
        return
    if args.build_index:
        build_index()
    if args.materialize_all:
        reports = []
        for directory in sorted((ROOT/'data').iterdir()):
            if directory.is_dir():
                for name in ('train.jsonl','train_4gpu.jsonl','episode_train.jsonl','count_train.jsonl','memory_probe_4gpu.jsonl'):
                    source = directory/name
                    if source.is_file():
                        _, report = materialize(source)
                        reports.append(report)
        if args.report:
            write(args.report, reports)
        print(json.dumps({'files_checked':len(reports),
                          'files_with_exclusions':sum(bool(r['removed_rows']) for r in reports)}))
    elif args.input:
        if args.pin_output:
            pin(args.input, args.pin_output)
        else:
            target, _ = materialize(args.input)
            print(target)


if __name__ == '__main__':
    main()
