import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from fullvideo_joint_dataset import schema, sha, write, write_rows, rows
from revise_fullvideo_human_labels import resolve, revise


class HumanLabelsTest(unittest.TestCase):
    def test_sop_fail_does_not_broadcast_and_known_labels_stay(self):
        labels = dict(object_error='unknown', object_visible=1, wrong_order='unknown',
                      wrong_execution='unknown', extra_action=0, final_omission='unknown')
        original = copy.deepcopy(labels)
        revised, changes, pending = resolve(labels, dict(target_object_label='fail',
                                                        visibility_label='pass', sop_label='fail'))
        self.assertEqual(labels, original)
        self.assertEqual(revised, dict(original, object_error=1))
        self.assertEqual([r['check'] for r in changes], ['object_error'])
        self.assertEqual({r['check'] for r in pending}, {'wrong_order', 'wrong_execution', 'final_omission'})

    def test_sop_pass_resolves_only_unknown(self):
        labels = dict(wrong_order='unknown', wrong_execution=1, extra_action='unknown', final_omission=0)
        revised, changes, pending = resolve(labels, dict(sop_label='pass'))
        self.assertEqual(revised, dict(wrong_order=0, wrong_execution=1, extra_action=0, final_omission=0))
        self.assertEqual(len(changes), 2)
        self.assertEqual(pending, [])
        with self.assertRaises(ValueError):
            resolve({'wrong_order': 'unknown'}, {'sop_label': 'uncertain'})

    def test_revision_all_exports_preserves_text_counts_and_parent(self):
        with TemporaryDirectory() as tmp:
            parent, dataset = Path(tmp) / 'parent', Path(tmp) / 'revised'
            parent.mkdir()
            (parent / 'episodes').mkdir()
            groups = schema()['groups']
            named = {g['name']: 'unknown' for g in groups}
            full = dict(messages=[dict(role='user', content='Frozen video prompt'),
                                  dict(role='assistant', content='{"error_evidence":{},"count_locations":[]}')],
                        images=[], classification_labels=[2] * 6)
            count = dict(messages=[dict(role='user', content='Original count prompt'),
                                   dict(role='assistant', content='Original count target')],
                         images=[], classification_labels=[-100] * 6)
            metas = [dict(episode_raw_id=i, split=split, kind='full_episode', episode_labels=named,
                          classification_labels=[2] * 6) for i, split in [(1, 'train'), (2, 'val')]]
            prov = [dict(m, text_target={'error_evidence': {}, 'count_locations': []}) for m in metas]
            files = {'manifest.jsonl': metas, 'training_manifest.jsonl':
                     [metas[0], dict(episode_raw_id=1, split='train', kind='count_review', classification_labels=[-100]*6),
                      metas[1], dict(episode_raw_id=2, split='val', kind='count_review', classification_labels=[-100]*6)],
                     'target_provenance.jsonl': prov,
                     'train.jsonl': [full, count], 'val.jsonl': [full, count],
                     'train_4gpu.jsonl': [full, count, full, count], 'memory_probe_4gpu.jsonl': [full] * 8,
                     'episode_train.jsonl': [full], 'episode_val.jsonl': [full],
                     'count_train.jsonl': [count], 'count_val.jsonl': [count]}
            for name, values in files.items():
                write_rows(parent / name, values)
            write_rows(parent / 'sequence_budgets.jsonl', [{'sequence_tokens': 20}])
            report = dict(status='ready', max_sequence_tokens=20, samples=4)
            write(parent / 'validation_report.json', report)
            summary = dict(classification_schema=schema(), longest_training_episode=1,
                           count_rows={'train': 1, 'val': 1},
                           plan_sha256={name: sha(parent / name) for name in files})
            write(parent / 'summary.json', summary)
            human = Path(tmp) / 'human.json'
            write(human, [dict(episode_raw_id=1, target_object_label='fail', visibility_label='pass', sop_label='pass'),
                          dict(episode_raw_id=2, target_object_label='pass', visibility_label='fail', sop_label='fail')])
            before = {p.name: sha(p) for p in parent.iterdir() if p.is_file()}
            with patch('revise_fullvideo_human_labels.check', return_value=report):
                result = revise(parent, dataset, human)
            self.assertEqual(result['overrides'], 8)
            self.assertEqual(result['unresolved'], 4)
            self.assertEqual(len(result['positive_labels_without_language_evidence']), 2)
            for name in ('train.jsonl', 'train_4gpu.jsonl', 'memory_probe_4gpu.jsonl', 'episode_train.jsonl'):
                samples = rows(dataset / name)
                self.assertEqual(samples[0]['classification_labels'], [1, 0, 0, 0, 0, 0])
                self.assertEqual(samples[0]['messages'], full['messages'])
                self.assertEqual(samples[0]['images'], full['images'])
            self.assertEqual(rows(dataset / 'episode_val.jsonl')[0]['classification_labels'], [0, 1, 2, 2, 2, 2])
            for name in ('manifest.jsonl', 'training_manifest.jsonl', 'target_provenance.jsonl'):
                r = rows(dataset / name)[0]
                self.assertEqual(r['episode_labels']['object_error'], 1)
                self.assertEqual(r['classification_labels'], [1, 0, 0, 0, 0, 0])
            self.assertEqual(rows(dataset / 'train.jsonl')[1], count)
            for name in ('count_train.jsonl', 'count_val.jsonl', 'sequence_budgets.jsonl'):
                self.assertEqual((parent / name).read_bytes(), (dataset / name).read_bytes())
            self.assertEqual(before, {p.name: sha(p) for p in parent.iterdir() if p.is_file()})


if __name__ == '__main__':
    unittest.main()
