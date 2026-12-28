"""Reproduce the v6 training summary and curves from archived training logs."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import math
import os

from v6_episode_evaluation import CHECKPOINT, TRAIN_RUN, REPO
from evaluate_v4_episodes import read, rows, write, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=REPO/'output/v6_training_analysis_20261209')
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    state=read(CHECKPOINT/'trainer_state.json');history=state['log_history']
    train=[r for r in history if 'loss' in r];evaluation=[r for r in history if 'eval_loss' in r]
    if len(train)!=1407 or state['global_step']!=1407:raise ValueError('Expected completed 1407-step training')
    log=rows(CHECKPOINT.parent/'logging.jsonl')
    runtime=next(r['train_runtime'] for r in log if 'train_runtime' in r)
    epochs=[]
    for epoch in [1,2,3]:
        selected=[r for r in train if epoch-1<r['epoch']<=epoch]
        epochs.append(dict(epoch=epoch,steps=len(selected),**{k:statistics.mean(r[k] for r in selected)
            for k in ('loss','token_acc','grad_norm')}))
    memory=[]
    for p in sorted(TRAIN_RUN.glob('gpu_memory.rank*.jsonl')):
        records=rows(p)
        memory.append(dict(rank=records[0]['rank'],**{k:max(r[k] for r in records)
            for k in ('peak_allocated_gib','peak_reserved_gib')}))
    summary=dict(checkpoint=str(CHECKPOINT),step=1407,epochs=epochs,validation=evaluation,
        best_validation=min(evaluation,key=lambda r:r['eval_loss']),final_validation=evaluation[-1],
        train_runtime_seconds=runtime,mean_training_loss=statistics.mean(r['loss'] for r in train),
        gradient_norm_range=[min(r['grad_norm'] for r in train),max(r['grad_norm'] for r in train)],
        finite_training_metrics=all(math.isfinite(r[k]) for r in train for k in ('loss','token_acc','grad_norm')),
        learning_rate_peak=max(r['learning_rate'] for r in train),learning_rate_final=train[-1]['learning_rate'],
        memory=memory,aggregation='Per-epoch arithmetic mean of 469 step logs; not token-weighted.',
        sources={str(p):sha(p) for p in [CHECKPOINT/'trainer_state.json',CHECKPOINT.parent/'logging.jsonl']})
    write(out/'summary.json',summary)
    for name,records in [('train_steps',train),('validation',evaluation)]:
        with (out/f'{name}.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/qwen-v6-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    steps=[r['step'] for r in train];es=[r['step'] for r in evaluation]
    def moving(key):return [statistics.mean(x[key] for x in train[max(0,i-49):i+1]) for i in range(len(train))]
    ax=axes[0,0];ax.plot(steps,[r['loss'] for r in train],color='tab:blue',alpha=.18,linewidth=.6)
    ax.plot(steps,moving('loss'),label='Train (50-step mean)');ax.plot(es,[r['eval_loss'] for r in evaluation],'o-',label='Validation')
    ax.scatter([900],[summary['best_validation']['eval_loss']],marker='*',s=160,color='red',label='Best val: step 900')
    ax.set_title('Loss');ax.legend()
    ax=axes[0,1];ax.plot(steps,[100*v for v in moving('token_acc')],label='Train (50-step mean)')
    ax.plot(es,[100*r['eval_token_acc'] for r in evaluation],'o-',label='Validation');ax.set_title('Teacher-forced token accuracy (%)');ax.legend()
    ax=axes[1,0];ax.plot(steps,[r['learning_rate'] for r in train]);ax.set_title('Learning rate')
    ax=axes[1,1];ax.plot(steps,[r['grad_norm'] for r in train],alpha=.25,linewidth=.6);ax.plot(steps,moving('grad_norm'));ax.set_title('Gradient norm (before clipping)')
    for ax in axes.flat:
        for x in [469,938]:ax.axvline(x,color='gray',linestyle='--',alpha=.5)
        ax.set_xlabel('Optimizer step');ax.grid(alpha=.2)
    fig.suptitle('v6 window labels | LoRA rank16 | 3 epochs')
    fig.savefig(out/'training_curves.png',dpi=170);fig.savefig(out/'training_curves.svg');plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['epochs','train_runtime_seconds','gradient_norm_range','finite_training_metrics','memory']},indent=2))


if __name__=='__main__':main()
