import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from aggregate_window_labels import CHECKS, aggregate_label, aggregate_answer, convert_sample, migrate_prompt, prompt_replacements


class WindowAggregationTests(unittest.TestCase):
    def test_priority_and_invalid_labels(self):
        for values, expected in [([0, 'unknown'], 'unknown'), ([1, 'unknown', 0], 1),
                                 (['not_applicable', 0], 0), (['not_applicable'] * 2, 'not_applicable')]:
            self.assertEqual(aggregate_label(values), expected)
        for invalid in [[], [True], [2], [None]]:
            with self.assertRaises(ValueError):
                aggregate_label(invalid)

    def test_preserve_repeated_evidence_at_distinct_subtasks(self):
        evidence = {'expected': 'First A, then B.  ', 'observed': 'B starts; A has not been observed.\n'}
        rows = []
        for index in [5, 6]:
            row = {'subtask_index': index, **{k: {'label': 0} for k in CHECKS}}
            row['wrong_order'] = {'label': 1, 'evidence': [copy.deepcopy(evidence)]}
            rows.append(row)
        answer = dict(subtask_checks=rows, observed_actions=[{'subtask_index': 5, 'action': 'B'}],
                      count_locations=[], final_omission={'label': 1, 'unfinished_actions': [{'subtask_index': 2}]})
        original = copy.deepcopy(answer)
        result = aggregate_answer(answer, [5, 6])
        self.assertEqual(result['window_checks']['wrong_order']['evidence'],
                         [{'subtask_index': i, **evidence} for i in [5, 6]])
        for key in ['observed_actions', 'count_locations', 'final_omission']:
            self.assertEqual(result[key], answer[key])
        self.assertEqual(answer, original)
        with self.assertRaises(ValueError):
            aggregate_answer(answer, [5])
        rows[1]['subtask_index'] = 5
        with self.assertRaises(ValueError):
            aggregate_answer(answer)

    def test_prompt_conversion_and_drift(self):
        template = (Path(__file__).resolve().parents[1] / 'scripts/prompts/qwen_subtask_checks_v2.md').read_text()
        replacements = prompt_replacements(template)
        migrated = migrate_prompt(template, replacements)
        self.assertNotIn('subtask_checks', migrated)
        self.assertIn('Protocol: window_checks_v1', migrated)
        self.assertIn('{{OBSERVED_ACTIONS_HANDOFF}}', migrated)
        self.assertIn('{{COUNT_EXAMPLE}}', migrated)
        with self.assertRaises(ValueError):
            migrate_prompt(template.replace('Judge each `JUDGE` subtask once.', ''), replacements)

    def test_counts_unchanged(self):
        sample = {'messages': [{'role': 'user', 'content': 'Count prompt'},
                               {'role': 'assistant', 'content': '{"counts": []}'}], 'images': ['a.jpg']}
        self.assertEqual(convert_sample(sample, []), sample)


if __name__ == '__main__':
    unittest.main()
