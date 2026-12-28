"""Check the approved v5 split, reviewed windows, and launch budget."""

import argparse
import json
from pathlib import Path

from check_strict_training_data import check_strict_data


def check(dataset, image_max_tokens, max_length):
    summary, report = check_strict_data(dataset, image_max_tokens, max_length)
    if not summary.get('approved_split') or summary.get('max_core_l2') != 4:
        raise ValueError('v5 requires an approved v5 split and at most four core subtasks per window')
    if summary.get('count_review_revision') != 'count_observation_v1':
        raise ValueError('v5 requires target-blind count supervision')
    for split in ('train', 'val'):
        counts = summary['counts'][split]
        validated = report['samples'][split + '_window'] + report['samples'][split + '_count_review']
        if counts['episodes'] != report['episode_split'][split] or counts['samples'] != validated:
            raise ValueError(f'v5 {split} counts differ from the CPU validation report')
    return dict(version='v5', status='ready', strict_window_seconds=80,
                image_max_token_num=image_max_tokens, max_length=max_length,
                train_rows=summary['train_4gpu']['samples'], val_rows=summary['counts']['val']['samples'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--image-max-tokens', type=int, required=True)
    parser.add_argument('--max-length', type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.dataset, args.image_max_tokens, args.max_length)))
