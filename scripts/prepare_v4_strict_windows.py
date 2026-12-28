"""Apply the strict80/core4 subdivision to an exported Qwen batch.

Requires reviewed targets for every divided L2. Parent judgments, episode split,
count-review answers, full temporal coverage, and the approved prompt are pinned.
"""
from __future__ import annotations
import argparse,copy,json,math,os,re,shutil,sys
from collections import Counter,defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'scripts'))
import qwen_protocol as protocol
import qwen_prompt_builders as prompts
from strict_windows import effective_timeline
from export_completed_qwen_batch import Assets,read,rows,write,write_rows,digest,window_images
from merge_datasets import write_four_gpu_train


def merged_value(values):
    return next(v for v in (1,'unknown',0,'not_applicable') if v in values)


def review_row(part, index):
    row={'subtask_index':index}
    for kind,dim in protocol.CHECKS.items():
        label=part['label'][dim][kind]
        check={'label':label}
        if label==1:
            pairs=list(dict.fromkeys((e['expected'],e['observed']) for e in part['error_events']
                                     if e['dimension']==dim and e['error_type']==kind))
            if not pairs:raise ValueError(f'Missing fragment positive evidence: {index}/{kind}')
            check['evidence']=[dict(expected=a,observed=b) for a,b in pairs]
        row[kind]=check
    return row


def remap_omission(omission, parents):
    value=copy.deepcopy(omission)
    if value is not None:
        for action in value.get('unfinished_actions',[]):
            action['subtask_index']=parents[action['subtask_index']][-1]['index']
    return value


def sampled_groups(sample):
    matches=re.findall(r'Sample sheet \d+: columns left to right are ([^;]+);',sample['messages'][0]['content'])
    groups=[[float(x) for x in re.findall(r'([\d.]+)s',text)] for text in matches]
    if len(groups)!=len(sample['images'])-2:raise ValueError('Saved image groups differ')
    return groups


class FragmentImages:
    def __init__(self,dataset):
        self.dataset=dataset;self.new={};self.provenance=[]

    def save(self,relative,image,source,**details):
        target=self.dataset/relative;target.parent.mkdir(parents=True,exist_ok=True)
        image.save(target,format='JPEG',quality=90)
        with Image.open(target) as saved:saved.verify()
        self.new[str(relative)]=dict(path=str(relative),sha256=digest(target),size_bytes=target.stat().st_size)
        self.provenance.append(dict(source_path=str(source),local_path=str(relative),
                                    method='strict_fragment_crop',**details))
        return str(target)

    def subset(self,sample,old,new,relative):
        groups=sampled_groups(sample)
        if old['start_s']==new['start_s'] and old['end_s']==new['end_s']:
            return sample['images'],groups,old['endpoint_sample_times_s']
        images=[];selected=[];endpoints=[]
        for path,stamps in zip(sample['images'][1:-1],groups):
            keep=[i for i,t in enumerate(stamps) if new['start_s']-.005<=t<new['end_s']-.005]
            if not keep:continue
            with Image.open(path) as sheet:
                width=sheet.width//len(stamps)
                if width*len(stamps)!=sheet.width:raise ValueError('Invalid sheet columns')
                if len(keep)==len(stamps):images.append(path)
                else:images.append(self.save(relative/f'sheet_{len(images)+1:03d}.jpg',
                    sheet.crop((keep[0]*width,0,(keep[-1]+1)*width,sheet.height)),path,columns=keep))
                endpoints.append((path,width,keep[0],keep[-1]))
            selected.append([stamps[i] for i in keep])
        if not selected:raise ValueError('Fragment has no included source frame')
        endpoint_images=[];endpoint_times=[]
        for first,entry in ((True,endpoints[0]),(False,endpoints[-1])):
            name='first_views.jpg' if first else 'last_views.jpg'
            boundary='start_s' if first else 'end_s'
            if new[boundary]==old[boundary]:
                endpoint_images.append(sample['images'][0 if first else -1])
                endpoint_times.append(old['endpoint_sample_times_s'][0 if first else -1])
            else:
                path,width,left,right=entry;column=left if first else right
                with Image.open(path) as sheet:
                    endpoint_images.append(self.save(relative/name,
                        sheet.crop((column*width,0,(column+1)*width,sheet.height)),path,column=column))
                endpoint_times.append(selected[0][0] if first else selected[-1][-1])
        return [endpoint_images[0],*images,endpoint_images[-1]],selected,endpoint_times


def prepare(dataset,new_reviews,audit):
    dataset=dataset.resolve();summary=read(dataset/'summary.json')
    v5=bool(summary.get('approved_split'))
    if summary.get('strict_window_seconds')==80:raise ValueError('Strict conversion already applied')
    if audit.exists():raise ValueError(f'Audit folder already exists: {audit}')
    for name,expected in summary['dataset_sha256'].items():
        if digest(dataset/name)!=expected:raise ValueError(f'Input changed: {name}')
    canonical_hash=digest(dataset/'source_results.jsonl')
    audit.mkdir(parents=True);before=audit/'before';before.mkdir()
    for name in summary['dataset_sha256']:
        # Full text/metadata backup; original images remain available in place.
        source=dataset/name
        target=before/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    shutil.copy2(dataset/'summary.json',before/'summary.json')
    bench={r['episode_raw_id']:r for r in read(dataset/'bench_selected.json')}
    boundaries=read(dataset/'source_boundaries.json')
    canonical={r['episode_raw_id']:r for r in rows(dataset/'source_results.jsonl')}
    manifests=rows(dataset/'manifest.jsonl');groups=defaultdict(list)
    for split in ('train','val'):
        records=rows(dataset/f'{split}.jsonl')
        entries=[m for m in manifests if m['split']==split]
        if len(records)!=len(entries):raise ValueError('Input lengths differ')
        for m,r in zip(entries,records):groups[split,m['episode_raw_id']].append((m,r))
    reviews={};review_sources={}
    review_folders=(new_reviews,) if v5 else (REPO/'output/reannotation_v3_80s_20261123',new_reviews)
    for folder in review_folders:
        for path in folder.glob('*.review.json'):
            review=read(path);key=review['episode_raw_id'],review['original_l2_index']
            if key in reviews:raise ValueError(f'Duplicate fragment review: {key}')
            reviews[key]=review;review_sources[key]=path
    timelines={};parent_maps={};needed={}
    for eid,episode in bench.items():
        events=boundaries[episode['annotation_collect_id']]
        units,parents=effective_timeline(events);timelines[str(eid)]=units;parent_maps[eid]=parents
        source={r['l2_index']:r for r in canonical[eid]['l2_labels']}
        for parent,parts in parents.items():
            if len(parts)==1:continue
            key=eid,parent
            if key not in reviews:raise ValueError(f'Need visual fragment review: {key}')
            review=reviews[key]
            if len(parts)!=len(review['parts']):raise ValueError(f'Review part count differs: {key}')
            for u,p in zip(parts,review['parts']):
                if abs(u['start_s']-p['core_start_s'])>1e-6 or abs(u['end_s']-p['core_end_s'])>1e-6:
                    raise ValueError(f'Review time boundaries differ: {key}')
            checks={**protocol.CHECKS,'wrong_count':'sop'} if v5 else protocol.CHECKS
            for kind,dim in checks.items():
                if merged_value([p['label'][dim][kind] for p in review['parts']])!=source[parent][dim][kind]:
                    raise ValueError(f'Review changes canonical parent: {key}/{kind}')
            needed[key]=review
    expected_exceptions=summary['duration_exception_windows'] if v5 else 54
    if len(needed)!=expected_exceptions:raise ValueError(f'Expected {expected_exceptions} divided L2s, got {len(needed)}')
    review_root=dataset/'fragment_reviews';review_root.mkdir(exist_ok=True)
    review_index=[]
    for (eid,parent),review in needed.items():
        value=copy.deepcopy(review);source=review_sources[eid,parent]
        if review.get('overview') or not v5:
            overview=Path(review['overview'])
            if not overview.is_file():raise FileNotFoundError(overview)
            local=review_root/f'{eid}_l2_{parent:02d}.jpg';shutil.copy2(overview,local)
            value['overview']=str(local)
        local=review_root/f'{eid}_l2_{parent:02d}.review.json';write(local,value)
        review_index.append(dict(episode_raw_id=eid,original_l2_index=parent,
            path=str(local.relative_to(dataset)),sha256=digest(local),
            source_path=str(source),source_sha256=digest(source),
            inherited_v3_review=Path(review.get('inherited_review_path',source)).is_relative_to(
                REPO/'output/reannotation_v3_80s_20261123'),
            review_method=review.get('review_method')))
    assets=FragmentImages(dataset);out={'train':[],'val':[]};out_manifests=[]
    raw_assets=Assets(dataset,dataset) if v5 else None
    affected={key[0] for key in needed};changed=Counter()
    print(f'Converting {len(affected)} episodes / {len(needed)} divided L2s...',flush=True)
    for (split,eid),episode_records in groups.items():
        units=timelines[str(eid)];parents=parent_maps[eid]
        main=[(m,r) for m,r in episode_records if m['kind']=='window']
        if eid not in affected:
            for m,r in episode_records:
                m=copy.deepcopy(m)
                if m['kind']=='window':
                    m.update(core_l2_mapping=[units[i-1] for i in m['core_l2_indexes']],
                             original_core_l2_indexes=m['core_l2_indexes'],strict_window=True)
                out[split].append(r);out_manifests.append(m)
            continue
        plans=[]
        for old,sample in main:
            if old['duration_limit_exception']:
                parent=old['core_l2_indexes'][0]
                for unit in parents[parent]:
                    new=dict(old,start_s=max(0,unit['start_s']-4),end_s=min(units[-1]['end_s'],unit['end_s']+4),
                             core_start_s=unit['start_s'],core_end_s=unit['end_s'],core_l2_indexes=[unit['index']])
                    plans.append((old,sample,new))
            else:
                indexes=[parents[i][0]['index'] for i in old['core_l2_indexes']]
                plans.append((old,sample,dict(old,core_l2_indexes=indexes)))
        expected=[u['index'] for u in units]
        if [i for _,_,m in plans for i in m['core_l2_indexes']]!=expected:raise ValueError('Lost source interval')
        history=[]
        for index,(old,sample,new) in enumerate(plans,1):
            if not new['end_s']-new['start_s']<80-1e-8:raise ValueError('Strict duration cap exceeded')
            new=dict(new,index=index,window_index=index,
                shown_l2_indexes=[u['index'] for u in units if u['end_s']>new['start_s'] and u['start_s']<new['end_s']])
            answer=json.loads(sample['messages'][1]['content'])
            action_ids=[r['action_id'] for r in answer['count_locations']]
            requirements=[r for r in prompts.count_requirements(bench[eid]['sop']) if r['action_id'] in action_ids]
            checks=[];actions=[];locations={a:[] for a in action_ids}
            for idx in new['core_l2_indexes']:
                unit=units[idx-1];parent=unit['original_l2_index']
                if unit['part_count']>1:
                    part=needed[eid,parent]['parts'][unit['part_index']-1]
                    checks.append(review_row(part,idx))
                    for a in part['observed_actions']:
                        actions.append(dict(subtask_index=idx,action=a['action'],sop_step=a['sop_step'],status=a['status']))
                    for action_id in part['count_action_ids']:
                        if action_id in locations:locations[action_id].append(idx)
                else:
                    row=copy.deepcopy(next(r for r in answer['subtask_checks'] if r['subtask_index']==parent))
                    row['subtask_index']=idx;checks.append(row)
                    for a in answer['observed_actions']:
                        if a['subtask_index']==parent:actions.append({**a,'subtask_index':idx})
                    for location in answer['count_locations']:
                        if parent in location['subtask_indexes']:locations[location['action_id']].append(idx)
            final=index==len(plans)
            target=dict(subtask_checks=checks,count_locations=[dict(action_id=a,subtask_indexes=locations[a]) for a in action_ids],
                        observed_actions=actions,final_omission=remap_omission(answer['final_omission'],parents) if final else None)
            intervals={i:(units[i-1]['start_s'],units[i-1]['end_s']) for i in new['core_l2_indexes']}
            protocol.parse_window(target,new['core_l2_indexes'],new['start_s'],new['end_s'],final,set(action_ids),
                                  new['core_start_s'],new['core_end_s'],intervals)
            relative=Path('rendered_strict')/str(eid)/f'{index:03d}'
            if v5 and old.get('source_sample_sheets'):
                from bench.sop_correctness_benchmark import jpeg_bytes
                sampling=Path(old['source_sampling'])
                images,frame_groups,endpoint_times=window_images(sampling.parent,read(sampling),new,
                    raw_assets,relative,jpeg_bytes)
            else:
                images,frame_groups,endpoint_times=assets.subset(sample,old,new,relative)
            template=prompts.template_for(protocol.TEMPLATE.read_text(),requirements)
            prompt=prompts.window_prompt(template,bench[eid]['sop'],units,new,[t for g in frame_groups for t in g])
            prompt=protocol.bind_handoff(prompt,history)
            content=''.join(p['text'] if 'text' in p else '<image>' for p in protocol.window_parts(prompt,frame_groups))
            content=content.replace('First video frames (start pose):',f'First video frames (sample at {endpoint_times[0]:.2f}s):')
            content=content.replace('Last video frames (end pose):',f'Last video frames (sample at {endpoint_times[1]:.2f}s):')
            record=dict(messages=[dict(role='user',content=content),dict(role='assistant',content=json.dumps(target,ensure_ascii=False,separators=(',',':')))],images=images)
            metadata={**new,'split':split,'episode_raw_id':eid,'strict_window':True,'duration_limit_exception':False,
                'core_l2_mapping':[units[i-1] for i in new['core_l2_indexes']],
                'original_core_l2_indexes':sorted({units[i-1]['original_l2_index'] for i in new['core_l2_indexes']}),
                'endpoint_sample_times_s':endpoint_times,'final_window':final,
                'fragment_review_files':[str((review_root/f'{eid}_l2_{p:02d}.review.json').relative_to(dataset))
                    for p in sorted({units[i-1]['original_l2_index'] for i in new['core_l2_indexes']}) if (eid,p) in needed]}
            if v5:
                metadata.pop('source_sample_sheets',None)
                metadata.pop('exported_sample_sheets',None)
            out[split].append(record);out_manifests.append(metadata)
            history.extend(dict(window_index=index,**a) for a in actions)
        for m,r in episode_records:
            if m['kind']!='count_review':continue
            m=copy.deepcopy(m);old_indexes=m['l2_indexes'];indexes=[]
            for parent in old_indexes:
                parent_units=parents[parent]
                selected=[u for u in parent_units if u['part_count']==1 or
                    m['action_id'] in needed[eid,parent]['parts'][u['part_index']-1]['count_action_ids']]
                if v5 and not selected:
                    selected=[u for u in parent_units if u['start_s']<m['end_s'] and u['end_s']>m['start_s']]
                indexes.extend(u['index'] for u in selected)
            if old_indexes and not indexes:raise ValueError('Count action lost all locations')
            m.update(l2_indexes=indexes,original_l2_indexes=old_indexes)
            out[split].append(r);out_manifests.append(m)
        changed[split]+=len(plans)-len(main)
    # Validate the merged parent checks for every episode before publishing.
    found=defaultdict(lambda:defaultdict(list))
    for split in ('train','val'):
        entries=[m for m in out_manifests if m['split']==split]
        for m,r in zip(entries,out[split]):
            if m['kind']!='window':continue
            eid=m['episode_raw_id'];mapping={u['index']:u for u in m['core_l2_mapping']}
            for row in json.loads(r['messages'][1]['content'])['subtask_checks']:
                parent=mapping[row['subtask_index']]['original_l2_index']
                found[eid][parent].append(row)
    for eid,parents in found.items():
        source={r['l2_index']:r for r in canonical[eid]['l2_labels']}
        if set(parents)!=set(source):raise ValueError('Lost canonical L2')
        for parent,labels in parents.items():
            for kind,dim in protocol.CHECKS.items():
                if merged_value([r[kind]['label'] for r in labels])!=source[parent][dim][kind]:
                    raise ValueError(f'Parent judgment changed: {eid}/{parent}/{kind}')
    stage=audit/'stage';stage.mkdir()
    for split in ('train','val'):write_rows(stage/f'{split}.jsonl',out[split])
    if v5:
        train_4gpu=write_four_gpu_train(stage,out['train'])
    else:
        padding=summary['train_4gpu']['padded_from_train_lines'][:(-len(out['train']))%4]
        while (len(out['train'])+len(padding))%4:padding.append(1)
        write_rows(stage/'train_4gpu.jsonl',out['train']+[out['train'][i-1] for i in padding])
        train_4gpu=dict(samples=len(out['train'])+len(padding),padded_from_train_lines=padding)
    write_rows(stage/'manifest.jsonl',out_manifests)
    write(stage/'source_unit_boundaries.json',timelines)
    write_rows(stage/'fragment_review_manifest.jsonl',review_index)
    write_rows(stage/'duration_exceptions.jsonl',[])
    all_images={p for split in out.values() for r in split for p in r['images']}
    verified={v['path']:v for v in rows(dataset/'image_integrity.jsonl')};verified.update(assets.new)
    inventory=[]
    for path in sorted(all_images):
        rel=str(Path(path).relative_to(dataset))
        if rel not in verified:
            if not v5:raise ValueError(f'Unverified image: {path}')
            with Image.open(path) as image:image.verify()
            verified[rel]=dict(path=rel,sha256=digest(path),size_bytes=Path(path).stat().st_size)
        inventory.append(verified[rel])
    write_rows(stage/'image_integrity.jsonl',inventory)
    provenance=rows(dataset/'asset_manifest.jsonl')+assets.provenance
    if v5:
        known={row['local_path'] for row in provenance}
        provenance.extend(row for row in raw_assets.inventory.values() if row['local_path'] not in known)
    write_rows(stage/'asset_manifest.jsonl',provenance)
    # Temporary probe references are refreshed by the final CPU validation.
    probe=out['train'][:16]
    write_rows(stage/'memory_probe.jsonl',probe);write_rows(stage/'memory_probe_4gpu.jsonl',probe)
    write_rows(stage/'memory_probe_manifest.jsonl',[dict(split='train',line=i+1,episode_raw_id=out_manifests[i]['episode_raw_id'],kind=out_manifests[i]['kind']) for i in range(16)])
    if not v5:
        source_config=read(dataset/'training_v4_config.json')
        steps=math.ceil(train_4gpu['samples']/16)
        source_config.update(expected_optimizer_steps_per_epoch=steps,expected_optimizer_steps=steps*3,
            strict_window_seconds=80,strict_max_core_l2=4,training_samples=len(out['train']),
            training_samples_4gpu=train_4gpu['samples'],validation_samples=len(out['val']))
        write(stage/'training_v4_config.json',source_config)
    summary.update(whole_subtasks_preserved=False,strict_window_seconds=80,exclusive_window_seconds=80,
        strict_windows=True,duration_exception_windows=0,divided_original_l2=len(needed),
        effective_subtasks=sum(len(v) for v in timelines.values()),fragment_parts=sum(len(r['parts']) for r in needed.values()),
        fragment_review_method=('reuse compatible historical reviews and localize the original labeled errors' if v5 else
            '22 inherited v3 reviews plus 32 saved-frame visual localizations; canonical parent labels unchanged'),
        train_4gpu=train_4gpu)
    for split in ('train','val'):
        kinds=Counter(m['kind'] for m in out_manifests if m['split']==split)
        summary['counts'][split].update(samples=len(out[split]),windows=kinds['window'],count_reviews=kinds['count_review'])
    record=dict(strict_window_seconds=80,old_exceptions=expected_exceptions,new_exceptions=0,divided_l2=len(needed),
        fragment_parts=summary['fragment_parts'],additional_windows=dict(changed),
        parent_labels_preserved=True,canonical_source_sha256=canonical_hash,
        old_dataset_backup=str(before),training_submitted=False)
    write(stage/'strict_window_migration.json',record)
    for path in stage.iterdir():os.replace(path,dataset/path.name)
    if v5 and 'validation_report.json' in summary['dataset_sha256']:
        (dataset/'validation_report.json').unlink()
        summary['dataset_sha256'].pop('validation_report.json')
    for path in dataset.glob('fragment_reviews/*'):
        summary['dataset_sha256'][str(path.relative_to(dataset))]=digest(path)
    for name in set(summary['dataset_sha256'])|{'source_unit_boundaries.json','fragment_review_manifest.jsonl','strict_window_migration.json'}:
        summary['dataset_sha256'][name]=digest(dataset/name)
    write(dataset/'summary.json',summary)
    if digest(dataset/'source_results.jsonl')!=canonical_hash:raise ValueError('Canonical source labels changed')
    write(audit/'migration.json',record)
    print(json.dumps(dict(**record,counts=summary['counts'],train_4gpu=summary['train_4gpu'],
        effective_subtasks=summary['effective_subtasks'],new_images=len(assets.new)),ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--reviews',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    args=parser.parse_args()
    prepare(args.dataset,args.reviews,args.audit)
