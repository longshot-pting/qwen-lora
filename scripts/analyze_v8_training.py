"""Summarize archived v8 metrics; preserve their original normalization."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
from collections import Counter
from evaluate_v4_episodes import REPO, CHECKPOINT_ROOT, read, rows, write, sha

TRAIN_RUN = CHECKPOINT_ROOT / 'ei-songlinze-qwen35-sft-20261211-v8-full2fps-binary12'
CHECKPOINT = TRAIN_RUN / 'v0-20261212-061202/checkpoint-756'
DATASET = REPO / 'data/fine_label_v8_fullvideo_binary_20261211'
NAMES = ('object_error','object_visible','wrong_order','wrong_execution','extra_action','final_omission')


def main():
    out = REPO/'output/ei-songlinze-qwen35-test-20261213-v8-training-analysis'
    out.mkdir(parents=True, exist_ok=True)
    state = read(CHECKPOINT/'trainer_state.json')
    train = [r for r in state['log_history'] if 'loss' in r]
    evaluation = [r for r in state['log_history'] if 'eval_loss' in r]
    if state['global_step'] != 756 or len(train) != 756 or not (TRAIN_RUN/'train.completed').exists():
        raise ValueError('Expected completed v8 training, 756 steps')
    keys = ('loss','classification_loss','episode_lm_loss','count_lm_loss','token_acc','grad_norm')
    epochs = [dict(epoch=e, steps=252, **{k:statistics.mean(r[k] for r in train[(e-1)*252:e*252] if k in r) for k in keys}) for e in (1,2,3)]
    samples = rows(DATASET/'episode_val.jsonl')
    majority = {name:dict(distribution=dict(Counter(s['classification_labels'][i] for s in samples)),
        majority_accuracy=max(Counter(s['classification_labels'][i] for s in samples).values())/len(samples),
        final_accuracy=evaluation[-1]['eval_cls_acc_'+name]) for i,name in enumerate(NAMES)}
    memory=[]
    for p in sorted(TRAIN_RUN.glob('gpu_memory.rank*.jsonl')):
        records=rows(p)
        memory.append(dict(rank=records[0]['rank'], **{k:max(r[k] for r in records) for k in ('peak_allocated_gib','peak_reserved_gib')}))
    summary=dict(checkpoint=str(CHECKPOINT), epochs=epochs, validation=evaluation,
        best_validation=min(evaluation,key=lambda r:r['eval_loss']),final_validation=evaluation[-1],
        class_majority_baselines=majority, memory=memory,
        runtime_s=next(r['train_runtime'] for r in rows(CHECKPOINT.parent/'logging.jsonl') if 'train_runtime' in r),
        finite_metrics=all(math.isfinite(r[k]) for r in train for k in keys if k in r),
        lr_peak=max(r['learning_rate'] for r in train), lr_final=train[-1]['learning_rate'],
        normalization='Epoch means are arithmetic means of 252 step logs. Train LM component logs are gradient-accumulation-normalized; do not compare their absolute scale with evaluation LM losses. Total loss mixes episode CE + 0.2 LM and count LM; not comparable to v6 pure LM loss.',
        sources={str(p):sha(p) for p in [CHECKPOINT/'trainer_state.json',CHECKPOINT.parent/'logging.jsonl',DATASET/'episode_val.jsonl']})
    write(out/'summary.json',summary)
    for name,records in [('train_steps',train),('validation',evaluation)]:
        with (out/f'{name}.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in records))))
            writer.writeheader();writer.writerows(records)
    os.environ.setdefault('MPLCONFIGDIR','/tmp/qwen-v8-matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(13,11),constrained_layout=True)
    steps=[r['step'] for r in train];es=[r['step'] for r in evaluation]
    for ax,key,title in [(axes[0,0],'loss','Joint objective (mixed tasks)'),(axes[0,1],'classification_loss','Six-head cross entropy')]:
        moving=[statistics.mean(x[key] for x in train[max(0,i-49):i+1] if key in x) for i in range(len(train))]
        ax.plot(steps,moving,label='Train: 50-step mean');ax.plot(es,[r['eval_'+key] for r in evaluation],'o-',label='Validation');ax.set_title(title);ax.legend()
    for key in ['episode_lm_loss','count_lm_loss']:
        axes[1,0].plot(es,[r['eval_'+key] for r in evaluation],'o-',label=key)
    axes[1,0].set_title('Validation language losses');axes[1,0].legend()
    for name in NAMES:
        axes[1,1].plot(es,[r['eval_cls_acc_'+name]*100 for r in evaluation],'.-',label=name)
    axes[1,1].set_title('Validation class accuracy (%)');axes[1,1].legend(fontsize=8)
    moving=[statistics.mean(x['token_acc'] for x in train[max(0,i-49):i+1]) for i in range(len(train))]
    axes[2,0].plot(steps,[100*x for x in moving],label='Train: 50-step mean')
    axes[2,0].plot(es,[100*r['eval_token_acc'] for r in evaluation],'o-',label='Validation')
    axes[2,0].set_title('Teacher-forced token accuracy (%)');axes[2,0].legend()
    axes[2,1].plot(steps,[r['learning_rate'] for r in train]);axes[2,1].set_title('Learning rate')
    for ax in axes.flat:
        ax.set_xlabel('Optimizer step');ax.grid(alpha=.2)
        for x in [252,504]:ax.axvline(x,color='gray',linestyle='--',alpha=.4)
    fig.savefig(out/'training_curves.png',dpi=170);fig.savefig(out/'training_curves.svg');plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['epochs','class_majority_baselines','memory','runtime_s','finite_metrics']},indent=2))

if __name__=='__main__':main()
