"""CPU-only semantic review export for closed-loop generations."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote


def write_report(output, records, predictions, loaded, metrics, references):
    from compare_quality import decisions, value_key
    cases = []
    assets = output / 'review_assets'
    direct_media = metrics.get('checkpoint_type') == 'full'
    if not direct_media:
        assets.mkdir(exist_ok=True)
    roots = {}

    def image_url(name):
        path = Path(name).resolve()
        if direct_media:
            return quote(os.path.relpath(path, output))
        # One directory link per source folder, rather than copying images.
        parent = path.parent
        if parent not in roots:
            key = hashlib.sha256(str(parent).encode()).hexdigest()[:20]
            link = assets / key
            if not link.exists():
                link.symlink_to(parent, target_is_directory=True)
            elif link.resolve() != parent:
                raise ValueError(f'Review asset link changed: {link}')
            roots[parent] = key
        return 'review_assets/' + roots[parent] + '/' + quote(path.name)

    for record, reference in zip(records, references, strict=True):
        number, meta = record['row'], record['manifest']
        prediction, scored = predictions[number], loaded[number]
        expected = decisions(reference)
        actual = scored.get('decisions', {})
        differences = [dict(metric=key[0], anchor=key[1], reference=value,
                            prediction=actual.get(key, 'INVALID'))
                       for key, value in expected.items()
                       if key not in actual or value_key(actual[key]) != value_key(value)]
        case = dict(row=number, episode_raw_id=meta['episode_raw_id'], kind=meta['kind'],
            identity=meta.get('window_index', meta.get('action_id')), manifest=meta,
            differences=differences, valid='answer' in scored,
            error=prediction.get('pipeline_error', scored.get('error')),
            finish_reason=prediction.get('finish_reason'), source_kind=prediction.get('source_kind'),
            reference=reference, model=scored.get('answer', prediction['raw']),
            reference_positive=any(value == 1 or value == 'fail' for (metric, _), value in expected.items()
                                   if metric != 'count.observed_count'),
            input_messages=prediction.get('input_messages', []), input_images=prediction.get('input_images', []),
            input_videos=prediction.get('input_videos', []),
            teacher_history_used=metrics.get('teacher_history_used', False),
            review_fields=dict(action_description_supported=None, evidence_supported_by_frames=None,
                               sop_reasoning_correct=None, cross_window_history_correct=None,
                               count_reasoning_correct=None, reference_disputed=None, notes=None))
        cases.append(case)
    with (output / 'semantic_review.jsonl').open('w', encoding='utf-8') as sink:
        for case in cases:
            sink.write(json.dumps(case, ensure_ascii=False) + '\n')
    # The browser shows actual model inputs. Reference images are a separate fallback.
    browser_cases = []
    for case, record in zip(cases, records):
        item = dict(case)
        item['model_image_urls'] = [image_url(p) for p in case['input_images']]
        item['reference_image_urls'] = [image_url(p) for p in record['sample']['images']]
        item['input_video_metadata'] = [dict(descriptor=path, **json.loads(Path(path).read_text()))
                                        for path in case['input_videos']]
        item['source_video_urls'] = [dict(camera=camera, url=image_url(path))
            for clip in item['input_video_metadata'] for camera, path in clip['cameras'].items()]
        item['result_url'] = f'episodes/{case["episode_raw_id"]}/result.json'
        item['calls_url'] = f'episodes/{case["episode_raw_id"]}/calls.jsonl'
        browser_cases.append(item)
    payload = json.dumps(dict(cases=browser_cases, metrics=metrics), ensure_ascii=False).replace('<', '\\u003c')
    template = Path(__file__).with_name('prompts') / 'v4_semantic_review.html'
    version = 'v5' if metrics.get('protocol', '').startswith('qwen_v5_') else 'v4'
    template_text = template.read_text(encoding='utf-8')
    if metrics.get('native_video'):
        template_text = template_text.replace('模型实际输入图片', '模型实际输入：原生三视角视频')
    if metrics.get('teacher_history_used'):
        template_text = (template_text
            .replace('完整 episode 闭环评测', 'Astra 教师历史 · 固定输入评测')
            .replace('跨窗口只传递模型生成的 observed_actions；计数使用模型定位与恢复。',
                     '逐条复用训练时的验证输入与 Astra 动作历史；计数使用归档教师片段，不进行模型定位或恢复。')
            .replace('全部实际调用（含计数恢复）', '全部固定输入调用')
            .replace('模型实际输入（包含模型生成的累计历史）', '模型实际输入（保留 Astra 教师累计历史）')
            .replace('参考输入图片（计数位置可能与模型不同）', '参考输入图片（与模型输入相同）'))
    (output / 'semantic_review.html').write_text(
        template_text.replace('<!-- MODEL_VERSION -->', version)
        .replace('<!-- REVIEW_DATA -->', payload), encoding='utf-8')

