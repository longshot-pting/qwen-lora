"""Pin complete annotations and export Qwen-owned, multimodal SFT examples.

No model calls. Source results and JPEGs remain read only. Whole subtasks are
retained, including explicit duration exceptions; no fragment labels are made up.
"""
from __future__ import annotations

import argparse
import base64
import copy
import errno
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEACHER_REPO = REPO.parent / 'glove_sop_nonsense_quality_check'
sys.path.insert(0, str(TEACHER_REPO))
from scripts import run_integrated_fine_labels as integrated
from bench import l2_windows
sys.path.insert(0, str(REPO / "scripts"))


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def result_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def compatible_requirements(qwen_requirements, teacher_requirements):
    teacher = {r['action_id']:r for r in teacher_requirements}
    return [r for r in qwen_requirements if r['action_id'] in teacher and
            r['target_count'] == teacher[r['action_id']]['target_count']]


def source_count_map(result, sop_text, prompts):
    """Map archived action IDs by action definition, including shifted IDs."""
    requirements = prompts.count_requirements(sop_text)
    native = result.get('protocol') == 'subtask_checks_v2' or 'subtask_checks_v2' in result.get('pipeline_id', '')
    source = requirements if native else prompts.legacy_count_requirements(sop_text)
    available = requirements.copy()
    matched = {}
    keys = ('sop_clause', 'target_count', 'target_phrase')
    for old in source:
        match = next((item for item in available if all(item[k] == old[k] for k in keys)), None)
        if match is not None:
            matched[old['action_id']] = match
            available.remove(match)
    return matched


def source_count_locations(result, requirements, source_map, prompts):
    source = result['count_locations']
    if isinstance(source, list):
        source = {item['action_id']: item['l2_indexes'] for item in source}
    locations = {item['action_id']: [] for item in requirements}
    for old, new in source_map.items():
        locations[new['action_id']] = list(source.get(old, []))
    _, blocked = prompts.count_location_candidates(
        requirements, locations, result['l2_labels'], result['error_events'],
        result['final_omission'], result['observed_actions'])
    return locations, blocked


def artifact_roots(result, source):
    eid = str(result['episode_raw_id'])
    roots = []
    for raw in result.get('response_raw_paths', []):
        path = Path(raw)
        for parent in path.parents:
            if parent.name == eid and parent.parent.name == 'episodes' and parent not in roots:
                roots.append(parent)
                break
    if source is not None:
        candidate = Path(source).parent / 'episodes' / eid
        if candidate not in roots:
            roots.append(candidate)
    return roots


def window_artifact(result, window, roots):
    for root in roots:
        folder = root / 'windows' / f'{window["window_index"]:03d}'
        if not (folder / 'sampling.json').is_file():
            continue
        sample = read(folder / 'sampling.json')
        if (sample['core_l2_indexes'] != window['core_l2_indexes'] or
                abs(sample['start_s'] - window['start_s']) > 1e-6 or
                abs(sample['end_s'] - window['end_s']) > 1e-6):
            continue
        meta = folder / 'inference_meta.json'
        if meta.is_file() and read(meta)['request_sha256'] != window['request_sha256']:
            continue
        return folder, sample
    raise ValueError(f'No matching window artifact: {result["episode_raw_id"]}/{window["window_index"]}')


class Assets:
    def __init__(self, stage, output):
        self.stage, self.output = stage, output
        self.inventory = {}

    def add(self, source):
        source = Path(source).resolve()
        key = str(source)
        if key not in self.inventory:
            ident = hashlib.sha256(key.encode()).hexdigest()
            relative = Path('images') / ident[:2] / (ident[:24] + source.suffix)
            dest = self.stage / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and not source.samefile(dest) and digest(source) != digest(dest):
                # An interrupted copy may leave an incomplete private cache.
                # Remove only our destination and rebuild it from the source.
                dest.unlink()
            if dest.exists():
                method = 'hardlink' if source.samefile(dest) else 'copy'
            else:
                try:
                    os.link(source, dest)
                    method = 'hardlink'
                except OSError as error:
                    if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.EPERM, errno.EACCES):
                        raise
                    shutil.copy2(source, dest)
                    method = 'copy'
            self.inventory[key] = dict(source_path=key, local_path=str(relative),
                                       size_bytes=dest.stat().st_size, method=method)
        return str(self.output / self.inventory[key]['local_path'])

    def generated(self, relative, image, jpeg):
        path = self.stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(jpeg(image))
        return str(self.output / relative)

    def archived_image(self, request, index, payload):
        key = f'{request}#image={index}'
        ident = hashlib.sha256(key.encode()).hexdigest()
        relative = Path('restored_count_images') / ident[:2] / f'{ident}.jpg'
        dest = self.stage / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        self.inventory[key] = dict(source_path=str(request), source_image_index=index,
                                   local_path=str(relative), size_bytes=len(payload),
                                   method='archived_request_image')
        return str(self.output / relative)


def window_images(folder, sampling, window, assets, relative, jpeg, *, sheet_cap=None, audit=None):
    """Reuse teacher sampling, crop sheet columns, and expose endpoint times.

    New endpoint images use the nearest *included* teacher sample. Their true
    timestamps are present in the image and manifest; no new video inference.
    """
    from PIL import Image
    times = sampling['sample_times_s']
    width = sampling['tile_width_px']
    candidates = []
    for index in range(sampling['sheet_count']):
        stamps = times[4 * index:4 * (index + 1)]
        keep = [i for i, stamp in enumerate(stamps)
                if window['start_s'] - 1e-8 <= stamp < window['end_s'] - 1e-8]
        if not keep:
            continue
        candidates.append((index, stamps, keep))
    original_sheet_count = len(candidates)
    if sheet_cap is not None and original_sheet_count > sheet_cap:
        # Keep the endpoints and visual coverage across the whole subtask.
        candidates = [candidates[round(i * (original_sheet_count - 1) / (sheet_cap - 1))]
                      for i in range(sheet_cap)]
        if audit is not None:
            audit.update(source_sample_sheets=original_sheet_count, exported_sample_sheets=sheet_cap)
    images, groups, endpoints = [], [], []
    for index, stamps, keep in candidates:
        source = folder / f'sheet_{index+1:03d}.jpg'
        groups.append(stamps[keep[0]:keep[-1] + 1])
        if len(keep) == len(stamps):
            images.append(assets.add(source))
        else:
            with Image.open(source) as sheet:
                if sheet.width != width * len(stamps):
                    raise ValueError(f'Sheet column mismatch: {source}')
                cropped = sheet.crop((width * keep[0], 0, width * (keep[-1]+1), sheet.height))
                images.append(assets.generated(relative / f'sheet_{len(groups):03d}.jpg', cropped, jpeg))
        endpoints.append((source, keep[0], keep[-1], stamps[keep[0]], stamps[keep[-1]]))
    if not groups:
        raise ValueError('No saved video sample falls within the exported window')
    endpoint_times = []
    endpoint_images = []
    for is_first, endpoint in ((True, endpoints[0]), (False, endpoints[-1])):
        source, first, last, start, end = endpoint
        original_time = sampling['start_s'] if is_first else sampling['end_s']
        new_time = window['start_s'] if is_first else window['end_s']
        filename = 'first_views.jpg' if is_first else 'last_views.jpg'
        if abs(original_time-new_time) < 1e-8:
            endpoint_images.append(assets.add(folder / filename))
            endpoint_times.append(original_time if is_first else max(original_time-.04, sampling['start_s']))
        else:
            col = first if is_first else last
            with Image.open(source) as sheet:
                image = sheet.crop((col*width, 0, (col+1)*width, sheet.height))
                endpoint_images.append(assets.generated(relative / filename, image, jpeg))
            endpoint_times.append(start if is_first else end)
    return [endpoint_images[0], *images, endpoint_images[1]], groups, endpoint_times


def wire_for_window(result, window, events, requirements, final, protocol):
    indexes = set(window['core_l2_indexes'])
    # Canonical merged labels include approved manual corrections and endpoint
    # backfills; saved raw response.json may predate both.
    value = {'l2_labels': [copy.deepcopy(row) for row in result['l2_labels'] if row['l2_index'] in indexes],
             'error_events': copy.deepcopy(result['error_events']),
             'count_locations': [{'action_id': item['action_id'],
                 'l2_indexes': [i for i in result['count_locations'].get(item['action_id'], []) if i in indexes]}
                 for item in requirements],
             'observed_actions': [{k:v for k,v in action.items() if k != 'window_index'}
                 for action in result['observed_actions'] if action['l2_index'] in indexes],
             'final_omission': copy.deepcopy(result['final_omission']) if final else None}
    # Imported runs sometimes retain locations in list form.
    # Whole original subtask IDs are unchanged when regrouping windows, so
    # final unfinished-action references remain valid and must be retained.
    intervals = {e['index']:(e['start_s'],e['end_s']) for e in events}
    wire = protocol.to_wire(value, core_intervals=intervals)
    protocol.parse_window(wire, window['core_l2_indexes'], window['start_s'], window['end_s'],
                          final, {r['action_id'] for r in requirements},
                          window['core_start_s'], window['core_end_s'], intervals)
    return wire


def archived_count_images(folder, sampling, action, assets):
    """Extract the exact JPEG inputs of the hash-matched archived teacher call."""
    path = folder/'request.json'
    if not path.is_file():
        return []
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sampling.get('request_sha256'):
        return []
    parts = json.loads(payload)['contents'][0]['parts']
    media = [part['inlineData'] for part in parts if 'inlineData' in part]
    actions = [window['action_id'] for window in sampling['windows']
               for _ in range(window['sheet_count'])]
    captions = [parts[index - 1].get('text', '') for index, part in enumerate(parts)
                if index and 'inlineData' in part]
    if (len(media) != len(actions) or len(captions) != len(actions)
            or any(tag.get('mimeType') != 'image/jpeg' or not caption.startswith(f'{aid}, sheet ')
                   for aid, tag, caption in zip(actions, media, captions))):
        return []
    return [assets.archived_image(path, index, base64.b64decode(tag['data'], validate=True))
            for index, (aid, tag) in enumerate(zip(actions, media), 1) if aid == action]


def count_samples(result, roots, source_map, assets, prompts, *, blocked=(), skip=(), sheet_cap=None):
    """One saved visual action per row; omit only incompatible/unseen targets."""
    candidates = []
    for root in roots:
        folder = root / 'count_review'
        if (folder/'sampling.json').is_file():
            candidates.append(folder/'sampling.json')
        candidates.extend(sorted(folder.glob('*/sampling.json')))
        candidates.extend(sorted(folder.glob('*/fps_*/sampling.json')))
    canonical = result.get('count_review_sampling')
    if canonical is not None:
        canonical = canonical.get('per_action', canonical.get('groups', [canonical]))
    used, records, omissions = set(), [], []
    for answer in result['count_review']:
        old_action = answer['action_id']
        if old_action in skip:
            continue
        requirement = source_map.get(old_action)
        if requirement is None:
            omissions.append(dict(action_id=old_action, reason='Archived count requirement differs from the current requirement'))
            continue
        action = requirement['action_id']
        if action in blocked:
            omissions.append(dict(action_id=old_action, reason='Main-window evidence ruled out this count location'))
            continue
        try:
            prompts.parse_count_review({'counts':[{**answer, 'action_id': action}]}, [requirement])
        except ValueError as error:
            omissions.append(dict(action_id=old_action, reason=str(error)))
            continue
        found = None
        exceeds_image_budget = False
        for candidate in candidates:
            folder = candidate.parent
            sample = read(candidate)
            matched = [w for w in sample['windows'] if w['action_id'] == old_action]
            if not matched:
                continue
            if canonical is not None:
                request_hash = sample.get('request_sha256')
                comparable = [s for s in canonical if request_hash and s.get('request_sha256') == request_hash]
                visual_keys = ('action_id', 'start_s', 'end_s', 'sample_times_s', 'sheet_count')
                layout = [tuple(w[k] for k in visual_keys) for w in matched]
                if not any([tuple(w[k] for k in visual_keys) for w in source['windows']
                            if w['action_id'] == old_action] == layout for source in comparable):
                    continue
            sheets = sorted(folder.glob(f'sheet_{old_action}_*.jpg'))
            expected_sheets = sum(w['sheet_count'] for w in matched)
            if sheet_cap is not None and expected_sheets > sheet_cap:
                exceeds_image_budget = True
                continue
            if len(sheets) == expected_sheets:
                images = [assets.add(sheet) for sheet in sheets]
            else:
                images = archived_count_images(folder, sample, old_action, assets)
            if len(images) != expected_sheets:
                continue
            found = folder, matched, images
            break
        if found is None:
            # No localized image group means there is no visual SFT example;
            # keep the source count in the snapshot and record the omission.
            reason = ('Archived action exceeds the count-review image budget' if exceeds_image_budget else
                      'No matching saved localized count image group')
            omissions.append(dict(action_id=old_action, reason=reason))
            continue
        folder, windows, images = found
        if action in used:
            raise ValueError('Duplicate count action')
        used.add(action)
        content = prompts.count_observation_content([requirement], [{**w, 'action_id': action} for w in windows])
        target = prompts.observation_target(answer, action)
        record = {'messages':[{'role':'user','content':content},
                              {'role':'assistant','content':json.dumps({'counts':[target]},ensure_ascii=False,separators=(',',':'))}],
                  'images':images}
        manifest = dict(kind='count_review', action_id=action, l2_indexes=sorted({i for w in windows for i in w['l2_indexes']}),
                        start_s=min(w['start_s'] for w in windows), end_s=max(w['end_s'] for w in windows),
                        source_sampling=str(folder/'sampling.json'), source_action_id=old_action,
                        required_count=requirement['target_count'])
        records.append((manifest, record))
    return records, omissions


def pinned_split(split_dir, data, episodes, completed):
    plan = read(split_dir/'split_summary.json')
    if digest(data/'selection.json') != plan['sources']['selection']['sha256']:
        raise ValueError('The source episode selection differs from the split plan')
    ids = {name: read(split_dir/f'{name}_episode_ids.json')
           for name in ('train', 'val', 'val_cross_version')}
    sets = {name: set(values) for name, values in ids.items()}
    if any(len(values) != len(sets[name]) or not values for name, values in ids.items()):
        raise ValueError('Each split must contain unique episode IDs')
    eligible = sets['train'] | sets['val']
    reserved = {int(value) for value in plan['reserved_episode_reasons']}
    if (sets['train'] & sets['val'] or eligible & reserved or
            not sets['val_cross_version'] <= sets['val'] or
            set(completed) != eligible | reserved):
        raise ValueError('The split differs from the complete, disjoint approved episode assignment')
    for name, values in ids.items():
        if len(values) != plan['counts'][name]['episodes']:
            raise ValueError(f'The {name} list does not match its audit')
    if any(row['status'] != 'ok' for row in completed.values()):
        raise ValueError('The current label snapshot contains unfinished results')
    by_id = {row['episode_raw_id']: row for row in episodes}
    return [by_id[eid] for eid in ids['train']], [by_id[eid] for eid in ids['val']], {
        'files': {name: str(split_dir/f'{name}_episode_ids.json') for name in ids},
        'audit_path': str(split_dir/'split_summary.json'),
        'original_label_sha256': plan['sources']['results']['sha256'],
        'cross_version_episodes': len(ids['val_cross_version']),
    }


def export(args):
    qwen_repo = args.qwen_repo.resolve()
    sys.path.insert(0, str(qwen_repo/'scripts'))
    import qwen_protocol as protocol
    import qwen_prompt_builders as prompts
    from merge_datasets import write_four_gpu_train
    from window_inputs import split_window
    from bench import sop_correctness_benchmark as video

    data, output = args.data_dir.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    stage = output.with_name('.' + output.name + '.building')
    stage.mkdir(parents=True, exist_ok=args.resume_build)
    episodes, videos = integrated.runner.validate_source(data, expected_count=None)
    fixed = getattr(args, 'split_dir', None)
    histories = {}
    if fixed is not None:
        fixed = fixed.resolve()
        source_snapshot = data/'fine_labels/current_results.jsonl'
        source_hash = digest(source_snapshot)
        completed = {row['episode_raw_id']: row for row in rows(source_snapshot)}
        training, validation, split_plan = pinned_split(fixed, data, episodes, completed)
        split_plan['export_label_sha256'] = source_hash
        validation_data, old_videos = data, videos
    else:
        completed = integrated.completed_results(data, episodes)
        training = [e for e in episodes if int(e['episode_raw_id']) in completed][:args.count]
        if len(training) != args.count:
            raise ValueError(f'Only {len(training)} complete episodes available')
        train_ids = {e['episode_raw_id'] for e in training}
        validation_data = args.validation_data_dir.resolve()
        old_episodes, old_videos = integrated.runner.validate_source(validation_data, expected_count=None)
        from scripts.consolidate_fine_label_data import result_inventory
        histories, _ = result_inventory(old_episodes)
        validation = [e for e in old_episodes
                      if e['episode_raw_id'] not in train_ids and e['episode_raw_id'] in histories]
        if not validation:
            raise ValueError('No complete, disjoint validation episodes remain in the old batch')
    train_ids = {e['episode_raw_id'] for e in training}
    selected = training + validation
    canonical = {e['episode_raw_id']: (completed[e['episode_raw_id']] if e['episode_raw_id'] in completed
                                      else histories[e['episode_raw_id']][-1]['result']) for e in selected}
    annotations = l2_windows.load_boundaries(data/'neutral_l2_annotations.json', training)
    annotations.update(l2_windows.load_boundaries(validation_data/'neutral_l2_annotations.json', validation))
    splits = {e['episode_raw_id']:('train' if e['episode_raw_id'] in train_ids else 'val') for e in selected}
    origins = {e['episode_raw_id']:(data if e['episode_raw_id'] in train_ids else validation_data) for e in selected}
    video_paths = {e['episode_raw_id']:{v:str((data/videos[e['episode_raw_id']][v]).resolve())
                   for v in ('scene','left','right')} for e in training}
    video_paths.update({e['episode_raw_id']:{v:str((validation_data/old_videos[e['episode_raw_id']][v]).resolve())
                        for v in ('scene','left','right')} for e in validation})
    imported = {m['episode_raw_id']:m for m in rows(data/'fine_labels/reuse_manifest.jsonl')}
    sources = {eid: data/m['local_result_path'] for eid,m in imported.items()}
    run_root = data/'fine_label_runs'
    run_results = run_root.glob('*/*/run/results.jsonl') if fixed is not None else run_root.glob('**/results.jsonl')
    for path in sorted(run_results):
        latest = {r['episode_raw_id']:r for r in rows(path)}
        for eid, value in latest.items():
            if eid in canonical and eid not in sources and value == canonical[eid]:
                sources[eid] = path
    for eid in canonical.keys() - sources.keys():
        if eid not in histories:
            raise ValueError(f'Missing annotation provenance for episode {eid}')
        sources[eid] = Path(histories[eid][-1]['source_file'])
    benchmark_ids = {r['episode_raw_id'] for r in read(TEACHER_REPO/'benchmark_object_sop_visible_l2_40/bench_selected.json')}
    if benchmark_ids & set(canonical):
        raise ValueError('Benchmark episodes must remain excluded from both training and validation')
    assets = Assets(stage, output)
    if fixed is not None:
        for filename in ('train_episode_ids.json', 'val_episode_ids.json',
                         'val_cross_version_episode_ids.json', 'split_summary.json'):
            shutil.copyfile(fixed/filename, stage/filename)
    write(stage/'bench_selected.json', selected)
    write_rows(stage/'source_results.jsonl', [canonical[e['episode_raw_id']] for e in selected])
    write(stage/'source_boundaries.json', annotations)
    write_rows(stage/'video_manifest.jsonl', [dict(episode_raw_id=e['episode_raw_id'],
        **video_paths[e['episode_raw_id']]) for e in selected])
    records = {'train':[], 'val':[]}
    pins, omitted, exceptions = [], [], []
    prompt_contract = protocol.contract()
    main_template = protocol.TEMPLATE.read_text()

    def export_episode(episode):
        eid = episode['episode_raw_id']; result = canonical[eid]
        examples, long_windows = [], []
        events = annotations[episode['annotation_collect_id']]
        if isinstance(result['count_locations'], list):
            result = copy.deepcopy(result)
            result['count_locations'] = {r['action_id']:r['l2_indexes'] for r in result['count_locations']}
        roots = artifact_roots(result, imported.get(eid,{}).get('source_file', sources.get(eid)))
        main_requirements = prompts.count_requirements(episode['sop'])
        source_map = source_count_map(result, episode['sop'], prompts)
        locations, blocked = source_count_locations(result, main_requirements, source_map, prompts)
        result = {**result, 'count_locations': locations}
        plans = []
        for original in result['windows']:
            folder, sampling = window_artifact(result, original, roots)
            base = {**original,
                    'core_start_s':events[original['core_l2_indexes'][0]-1]['start_s'],
                    'core_end_s':events[original['core_l2_indexes'][-1]-1]['end_s'],
                    'shown_l2_indexes':[e['index'] for e in events
                        if e['end_s'] > original['start_s'] and e['start_s'] < original['end_s']]}
            plans.extend((folder,sampling,window) for window in split_window(base,events,max_core_l2=4,cap_seconds=80))
        if [i for _,_,w in plans for i in w['core_l2_indexes']] != list(range(1,len(events)+1)):
            raise ValueError(f'Incomplete or duplicated exported L2 coverage: {eid}')
        history = []
        for index, (folder,sampling,window) in enumerate(plans,1):
            window = {**window,'index':index}
            final = index == len(plans)
            wire = wire_for_window(result,window,events,main_requirements,final,protocol)
            sample_audit = {}
            images, groups, endpoint_times = window_images(folder,sampling,window,assets,
                Path('rendered')/str(eid)/f'{index:03d}',video.jpeg_bytes,
                sheet_cap=100 if fixed is not None else None,audit=sample_audit)
            template = prompts.template_for(main_template,main_requirements)
            prompt = prompts.window_prompt(template,episode['sop'],events,window,[t for g in groups for t in g])
            prompt = protocol.bind_handoff(prompt,history)
            parts = protocol.window_parts(prompt,groups)
            content = ''.join(p['text'] if 'text' in p else '<image>' for p in parts)
            # Explicitly timestamp the extra endpoint images when regrouping.
            content = content.replace('First video frames (start pose):',f'First video frames (sample at {endpoint_times[0]:.2f}s):')
            content = content.replace('Last video frames (end pose):',f'Last video frames (sample at {endpoint_times[1]:.2f}s):')
            record = {'messages':[{'role':'user','content':content},
                {'role':'assistant','content':json.dumps(wire,ensure_ascii=False,separators=(',',':'))}], 'images':images}
            exception = window['end_s']-window['start_s'] >= 80-1e-8
            manifest = dict(kind='window',window_index=index,core_l2_indexes=window['core_l2_indexes'],
                core_l2_mapping=[events[i-1] for i in window['core_l2_indexes']],
                start_s=window['start_s'],end_s=window['end_s'],core_start_s=window['core_start_s'],core_end_s=window['core_end_s'],
                source_sampling=str(folder/'sampling.json'),duration_limit_exception=exception,
                endpoint_sample_times_s=endpoint_times,final_window=final,**sample_audit)
            if exception:
                if len(window['core_l2_indexes']) != 1:
                    raise ValueError('Only a whole single long subtask may exceed the duration preference')
                long_windows.append(dict(episode_raw_id=eid,window_index=index,
                    subtask_index=window['core_l2_indexes'][0],duration_s=window['end_s']-window['start_s']))
            examples.append((manifest,record,eid))
            history.extend({'window_index':index,**a} for a in wire['observed_actions'])
        counts, exclusions = count_samples(result, roots, source_map, assets, prompts, blocked=blocked,
                                           sheet_cap=120 if fixed is not None else None)
        examples.extend((m,r,eid) for m,r in counts)
        identity_file = origins[eid]/f'l2_source_meta/{eid}.json'
        if not identity_file.is_file():
            identity_file = Path(episode['l2_meta_path'])
        pin = dict(episode_raw_id=eid,split=splits[eid],source_dataset=str(origins[eid]),
            source_result_path=str(sources[eid]),source_result_sha256=result_digest(canonical[eid]),
            source_l2_path=str(identity_file),source_l2_sha256=digest(identity_file),teacher_model=result['model'],
            teacher_pipeline_id=result['pipeline_id'],manual_review=result.get('manual_review'))
        return pin, examples, exclusions, long_windows

    with ThreadPoolExecutor(max_workers=getattr(args, 'workers', 1)) as workers:
        for number, (pin, examples, exclusions, long_windows) in enumerate(workers.map(export_episode, selected), 1):
            records[pin['split']].extend(examples)
            pins.append(dict(selection_index=number,**pin))
            omitted.extend(dict(episode_raw_id=pin['episode_raw_id'],**e) for e in exclusions)
            exceptions.extend(long_windows)
            if number % 25 == 0:
                print(json.dumps(dict(stage='export',episodes=number,linked_images=len(assets.inventory),
                    samples=sum(len(v) for v in records.values()))),flush=True)
    summary = dict(protocol=protocol.PROTOCOL,prompt_owner='qwen',prompt_contract=prompt_contract,
        created_at_utc=datetime.now(timezone.utc).isoformat(),source_dataset=str(data),episodes=len(selected),
        training_episodes=len(training),validation_episodes=len(validation),validation_source_dataset=str(validation_data),
        selection_policy='first complete episodes in bench_selected.json source order',
        split_policy='all first 1000 complete episodes train; all other complete old first-batch episodes validate',
        benchmark_40_overlap_episode_ids=[],train_validation_overlap_episode_ids=[],
        max_core_l2=4,preferred_window_seconds=80,padding_seconds=4,image_max_token_num=args.image_max_token_num,
        whole_subtasks_preserved=True,duration_exception_windows=len(exceptions),
        endpoint_policy='reuse original endpoints or nearest included teacher-sampled frame; true times in manifest',
        count_review_granularity='action',count_review_revision=prompts.COUNT_REVIEW_REVISION,
        teacher_calls=0,labels_rejudged=False,
        omitted_count_examples=len(omitted),source_models=dict(Counter(r['model'] for r in canonical.values())),counts={})
    summary['incompatible_count_policy'] = ('keep current actions in the main prompt; train only count observations '
        'with matching archived action definitions and associated frames')
    if fixed is not None:
        summary.update(selection_policy='approved v5 episode ID lists',
                       split_policy='90:10 assignment from the same reviewed source dataset',
                       approved_split=split_plan, main_window_sample_sheet_cap=100,
                       count_review_sample_sheet_cap=120)
    manifests = []
    probe_candidates = []
    for split, entries in records.items():
        examples = [r for _,r,_ in entries]
        write_rows(stage/f'{split}.jsonl',examples)
        manifests.extend(dict(episode_raw_id=eid,split=split,protocol=protocol.PROTOCOL,**m) for m,_,eid in entries)
        kinds = Counter(m['kind'] for m,_,_ in entries)
        summary['counts'][split] = dict(episodes=len({eid for _,_,eid in entries}),samples=len(entries),
                                       windows=kinds['window'],count_reviews=kinds['count_review'])
        for line,(m,row,eid) in enumerate(entries,1):
            if row['messages'][0]['content'].count('<image>') != len(row['images']):
                raise ValueError('Image placeholders differ from image paths')
            probe_candidates.append((len(row['images'])*512+len(row['messages'][0]['content'])+len(row['messages'][1]['content']),
                                     dict(split=split,line=line,episode_raw_id=eid,kind=m['kind']),row))
        if split == 'train':
            summary['train_4gpu'] = write_four_gpu_train(stage,examples)
    write_rows(stage/'manifest.jsonl',manifests)
    write_rows(stage/'selection_manifest.jsonl',pins)
    write_rows(stage/'asset_manifest.jsonl',(assets.inventory[key] for key in sorted(assets.inventory)))
    write_rows(stage/'omitted_count_examples.jsonl',omitted)
    write_rows(stage/'duration_exceptions.jsonl',exceptions)
    probe_candidates.sort(key=lambda x:x[0],reverse=True)
    probes = probe_candidates[:16]
    write_rows(stage/'memory_probe.jsonl',[r for _,_,r in probes])
    padded_probes = [r for _,_,r in probes]
    while len(padded_probes) % 4:
        padded_probes.append(probes[len(padded_probes) % len(probes)][2])
    write_rows(stage/'memory_probe_4gpu.jsonl',padded_probes)
    write_rows(stage/'memory_probe_manifest.jsonl',[m for _,m,_ in probes])
    summary['memory_probe_samples'] = len(probes)
    write(stage/'prompt_contract.json',prompt_contract)
    (stage/'prompt_template.txt').write_bytes(protocol.TEMPLATE.read_bytes())
    if fixed is not None:
        protocol.snapshot(stage/'qwen_prompt_sources')
    if protocol.contract() != prompt_contract:
        raise ValueError('The Qwen prompt contract changed during export')
    summary['qwen_source_repository'] = str(qwen_repo)
    image_dirs = {'images', 'rendered', 'restored_count_images'}
    summary['dataset_sha256'] = {str(f.relative_to(stage)):digest(f) for f in stage.rglob('*')
        if f.is_file() and f.relative_to(stage).parts[0] not in image_dirs}
    write(stage/'summary.json',summary)
    # Pin the final source selection again: concurrent annotation may add new
    # episodes, but must never change an episode while it is being exported.
    if fixed is not None:
        if digest(source_snapshot) != source_hash:
            raise ValueError('The upstream label snapshot changed during export')
    else:
        latest = integrated.completed_results(data,episodes)
        if any(eid in latest and result_digest(latest[eid]) != result_digest(value) for eid,value in canonical.items()):
            raise ValueError('A selected source annotation changed during export')
    stage.rename(output)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=integrated.FINAL)
    parser.add_argument('--qwen-repo',type=Path,default=REPO)
    parser.add_argument('--count',type=int,default=1000)
    parser.add_argument('--image-max-token-num',type=int,default=480,
                        help='Record the per-image model budget; validate token lengths before training')
    parser.add_argument('--validation-data-dir',type=Path,default=REPO.parent/'fine_label_500_20261021')
    parser.add_argument('--split-dir',type=Path,help='Use the approved v5 split ID lists and audit in this directory')
    parser.add_argument('--workers',type=int,default=1,help='Parallel episode export workers')
    parser.add_argument('--resume-build',action='store_true',help='Reuse image cache from an interrupted local export')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.count < 2:
        parser.error('--count must be at least 2')
    if args.image_max_token_num < 32:
        parser.error('--image-max-token-num must be at least 32')
    if args.workers < 1:
        parser.error('--workers must be positive')
    export(args)


if __name__ == '__main__':
    main()
