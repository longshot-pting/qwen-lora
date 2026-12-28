import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from fullvideo_binary_dataset import (schema, revise_sample, validate_targets,
                                     BINARY_RULES, PROTOCOL)
from fullvideo_joint_dataset import EPISODE_LABEL_RULES_NA0


class BinaryDatasetTests(unittest.TestCase):
    def sample(self):
        return dict(classification_labels=[0, 0, 1, 0, 0, 0], images=['frozen.jpg'],
                    messages=[dict(role='user', content='Protocol: fullvideo_joint_v7_v1\n' +
                        EPISODE_LABEL_RULES_NA0 + '\nUse unknown when it could have happened unseen. '),
                        dict(role='assistant', content=json.dumps(dict(error_evidence=dict(
                            wrong_order=[dict(subtask_index=3, expected='A before B', observed='B before A')]),
                            count_locations=[])))])

    def test_schema_has_six_binary_groups(self):
        self.assertEqual(schema()['output_dim'], 12)
        self.assertEqual([g['offset'] for g in schema()['groups']], [0, 2, 4, 6, 8, 10])
        self.assertTrue(all(g['states'] == [0, 1] for g in schema()['groups']))

    def test_only_prompt_contract_changes(self):
        original = self.sample()
        before = copy.deepcopy(original)
        migrated = revise_sample(original)
        self.assertEqual(original, before)
        self.assertEqual(migrated['messages'][-1], original['messages'][-1])
        self.assertEqual(migrated['classification_labels'], original['classification_labels'])
        self.assertEqual(migrated['images'], original['images'])
        self.assertIn(BINARY_RULES, migrated['messages'][0]['content'])
        self.assertIn(PROTOCOL, migrated['messages'][0]['content'])
        self.assertNotIn('unknown', migrated['messages'][0]['content'])

    def test_count_mask_keeps_language_verbatim(self):
        count = dict(classification_labels=[-100]*6, images=['count.jpg'],
                     messages=[dict(role='user', content='Original count instructions'),
                               dict(role='assistant', content='Original count verdict')])
        self.assertEqual(revise_sample(count), count)

    def test_unknown_masks_and_unexplained_positive_are_rejected(self):
        for targets in ([0, 0, 2, 0, 0, 0], [0, 0, 'unknown', 0, 0, 0],
                        [0, 0, True, 0, 0, 0], [0, 0, -100, 0, 0, 0], [0]*5):
            with self.assertRaises(ValueError):
                validate_targets(targets)
        sample = self.sample()
        sample['messages'][-1]['content'] = '{"error_evidence":{},"count_locations":[]}'
        with self.assertRaises(ValueError):
            revise_sample(sample)

    def test_real_binary_model_and_swift_in_separate_process(self):
        # Swift plugins patch global model classes. Test v8 in a fresh process
        # so unittest discovery can also run the historical v7 model suite.
        completed = subprocess.run([sys.executable, str(ROOT/'tests/binary_model_checks.py'), '-v'],
                                   cwd=ROOT, capture_output=True, text=True, timeout=600)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == '__main__':
    unittest.main()
