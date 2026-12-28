import copy
import json
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fullvideo_joint_dataset import (aggregate_episode, schema, render_one, revise_episode_labels,
                                    EPISODE_LABEL_RULES, EPISODE_LABEL_RULES_NA0, write, write_rows, sha)
from aggregate_window_labels import CHECKS


def window(index, core, final=None, labels=None):
    rows = []
    for i in core:
        checks = {name:{'label':0} for name in CHECKS}
        checks.update(copy.deepcopy((labels or {}).get(i, {})))
        rows.append(dict(subtask_index=i, **checks))
    target = dict(subtask_checks=rows, observed_actions=[dict(action='must not survive')],
                  count_locations=[dict(action_id='C1', subtask_indexes=core)], final_omission=final)
    return (dict(window_index=index, core_l2_indexes=core, final_window=final is not None),
            dict(messages=[dict(role='user', content='input'), dict(role='assistant', content=json.dumps(target))]))


class FullVideoJointDatasetTests(unittest.TestCase):
    def test_backfill_evidence_and_omission_are_separate(self):
        final = dict(label=1, reason='Never did C', missing_steps=[dict(sop_step='Do C.', reason='C never starts.')],
                     unfinished_actions=[dict(subtask_index=1, sop_step='Finish A.', reason='A remains open.')])
        evidence = {'expected':'B before C.  ', 'observed':'C was first.\n'}
        source = [window(1, [1]), window(2, [2], final, {2:{'wrong_order':{'label':1, 'evidence':[evidence]}}})]
        unchanged = copy.deepcopy(source)
        out = aggregate_episode(source)
        self.assertEqual(source, unchanged)
        self.assertEqual(out['classification_labels'], [0, 0, 1, 1, 0, 1])
        self.assertEqual(out['text_target']['error_evidence']['wrong_order'], [dict(subtask_index=2, **evidence)])
        self.assertEqual(out['text_target']['error_evidence']['wrong_execution'],
                         [dict(subtask_index=1, expected='Finish A.', observed='A remains open.')])
        self.assertEqual(out['text_target']['error_evidence']['final_omission'],
                         [dict(subtask_index=None, expected='Do C.', observed='C never starts.')])
        self.assertEqual(out['text_target']['count_locations'], [dict(action_id='C1', subtask_indexes=[1, 2])])
        self.assertNotIn('observed_actions', json.dumps(out))

    def test_uncertainty_priority_and_not_applicable(self):
        final = dict(label='unknown', reason='Cannot see C.', missing_steps=[], unfinished_actions=[])
        out = aggregate_episode([window(1,[1],labels={1:{'object_error':{'label':'unknown'},
            'object_visible':{'label':'not_applicable'}}}), window(2,[2],final,labels={2:{'object_visible':{'label':'not_applicable'}}})])
        self.assertEqual(out['classification_labels'], [2,3,0,0,0,2])
        self.assertEqual(out['text_target']['error_evidence'], {})

    def test_schema_and_invalid_backfill(self):
        self.assertEqual(schema()['output_dim'], 23)
        self.assertEqual(schema(False)['output_dim'], 19)
        self.assertEqual([g['offset'] for g in schema()['groups']], [0,4,8,12,16,20])
        final = dict(label=0, reason=None, missing_steps=[], unfinished_actions=[
            dict(subtask_index=2,sop_step='A',reason='not done')])
        with self.assertRaises(ValueError):
            aggregate_episode([window(1,[1]),window(2,[2],final)])

    def test_episode_na_zero_preserves_unknown_and_source_l2(self):
        final = dict(label='unknown', reason='Cannot see C.', missing_steps=[], unfinished_actions=[])
        source = [window(1, [1], final, {1: {
            'object_error': {'label': 'unknown'},
            'object_visible': {'label': 'not_applicable'},
            'extra_action': {'label': 'not_applicable'}}})]
        unchanged = copy.deepcopy(source)
        legacy = aggregate_episode(source)
        revised = aggregate_episode(source, not_applicable_to_zero=True)
        self.assertEqual(legacy['classification_labels'], [2, 3, 0, 0, 3, 2])
        self.assertEqual(revised['classification_labels'], [2, 0, 0, 0, 0, 2])
        self.assertNotIn('not_applicable', revised['episode_labels'].values())
        self.assertEqual(legacy['text_target'], revised['text_target'])
        self.assertEqual(source, unchanged)

    def test_label_revision_updates_all_exports_and_keeps_count_samples(self):
        with TemporaryDirectory() as tmp:
            parent, dataset = Path(tmp) / 'parent', Path(tmp) / 'revised'
            parent.mkdir()
            (parent / 'episodes').mkdir()
            labels = [0, 3, 0, 0, 3, 2]
            names = {g['name']: g['states'][v] for g, v in zip(schema()['groups'], labels)}
            sample = dict(messages=[dict(role='user', content=EPISODE_LABEL_RULES),
                                    dict(role='assistant', content='{"error_evidence":{},"count_locations":[]}')],
                          images=[], classification_labels=labels)
            count = dict(messages=[dict(role='user', content='Original count prompt'),
                                   dict(role='assistant', content='Original count answer')],
                         images=[], classification_labels=[-100] * 6)
            meta = dict(split='train', kind='full_episode', episode_raw_id=1,
                        episode_labels=names, classification_labels=labels)
            files = {
                'train.jsonl': [sample, count], 'val.jsonl': [sample, count],
                'train_4gpu.jsonl': [sample, count, sample, count],
                'memory_probe_4gpu.jsonl': [sample],
                'episode_train.jsonl': [sample], 'episode_val.jsonl': [sample],
                'count_train.jsonl': [count], 'count_val.jsonl': [count],
                'manifest.jsonl': [meta], 'training_manifest.jsonl': [meta, dict(classification_labels=[-100] * 6)],
                'target_provenance.jsonl': [dict(meta, text_target={})]}
            for name, values in files.items():
                write_rows(parent / name, values)
            summary = dict(classification_schema=schema(), plan_sha256={name: sha(parent / name) for name in files})
            write(parent / 'summary.json', summary)
            before = {p.name: sha(p) for p in parent.iterdir() if p.is_file()}
            with patch('fullvideo_joint_dataset.check'):
                revision = revise_episode_labels(parent, dataset)
                with self.assertRaises(FileExistsError):
                    revise_episode_labels(parent, dataset)
            actual = json.loads((dataset / 'train.jsonl').read_text().splitlines()[0])
            self.assertEqual(actual['classification_labels'], [0, 0, 0, 0, 0, 2])
            self.assertEqual(actual['messages'][0]['content'], EPISODE_LABEL_RULES_NA0)
            self.assertEqual(actual['messages'][1], sample['messages'][1])
            for name in ('count_train.jsonl', 'count_val.jsonl'):
                self.assertEqual((parent / name).read_bytes(), (dataset / name).read_bytes())
            for name in ('manifest.jsonl', 'training_manifest.jsonl', 'target_provenance.jsonl'):
                value = json.loads((dataset / name).read_text().splitlines()[0])
                self.assertEqual(value['episode_labels']['object_visible'], 0)
                self.assertEqual(value['episode_labels']['final_omission'], 'unknown')
                self.assertEqual(value['classification_labels'], [0, 0, 0, 0, 0, 2])
            self.assertEqual(json.loads((dataset / 'summary.json').read_text())['label_distribution']['train.extra_action'], {'0': 1})
            self.assertTrue(revision['l2_source_unchanged'])
            self.assertEqual({p.name: sha(p) for p in parent.iterdir() if p.is_file()}, before)

    def test_interrupted_render_can_resume_and_detect_changed_media(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root/'data'
            directory = dataset/'episodes'/'1'
            names = ['first_views.jpg','sheet_001.jpg','last_views.jpg']
            media = dict(episode_raw_id=1,cameras={},sample_times_s=[0],endpoint_times_s=[0,0.5],
                         images=[str(directory/'images'/n) for n in names])
            def fail(stage, *args):
                (stage/'images').mkdir()
                (stage/'images'/names[0]).write_bytes(b'partial')
                raise RuntimeError('simulated decoder interruption')
            def succeed(stage, *args):
                (stage/'images').mkdir()
                paths = [stage/'images'/n for n in names]
                for path in paths:
                    path.write_bytes(b'complete image fixture')
                return paths, [[0,0,0],[0.5,0.5,0.5]]
            with patch('fullvideo_joint_dataset.ROOT',root):
                with patch('full_episode_probe.make_images',side_effect=fail):
                    with self.assertRaises(RuntimeError):
                        render_one(dataset,media,None)
                self.assertFalse(directory.exists())
                with patch('full_episode_probe.make_images',side_effect=succeed):
                    self.assertEqual(render_one(dataset,media,None),'rendered')
                self.assertEqual(render_one(dataset,media,None),'already_rendered')
                Path(media['images'][0]).write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    render_one(dataset,media,None)


if __name__ == '__main__':
    unittest.main()
