"""Reject stale or non-strict v4 data before launching any model process."""
import argparse
import json
from pathlib import Path

from check_strict_training_data import check_strict_data


def check(dataset,image_max_tokens,max_length):
    summary, _ = check_strict_data(dataset, image_max_tokens, max_length)
    config=json.loads((dataset/'training_v4_config.json').read_text())
    if config['prompt_contract_sha256']!=summary['prompt_contract']['sha256']:
        raise ValueError('v4 configuration and dataset prompt contracts differ')
    return dict(version='v4',strict_window_seconds=80,status='ready',
                image_max_token_num=image_max_tokens,max_length=max_length)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--image-max-tokens',type=int,required=True)
    parser.add_argument('--max-length',type=int,required=True)
    args=parser.parse_args()
    print(json.dumps(check(args.dataset,args.image_max_tokens,args.max_length)))
