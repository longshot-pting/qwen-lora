"""Small, testable components of the full-video classifier / language model.

The classifier reads a causal prefix state, never an assistant target state.
Count-review rows have six ignored targets and retain ordinary language loss.
"""
import torch
from torch import nn
from torch.nn import functional as F

CHECK_NAMES = ('object_error', 'object_visible', 'wrong_order', 'wrong_execution',
               'extra_action', 'final_omission')
GROUP_SIZES = (2, 2, 2, 2, 2, 2)
STATES = (0, 1)


def prefix_position(encoded):
    """Position before the first supervised token, including fixed chat prefix."""
    labels = encoded.get('labels')
    if labels is None:
        return len(encoded['input_ids']) - 1
    positions = [i for i, token in enumerate(labels) if token != -100]
    if not positions or positions[0] == 0:
        raise ValueError('A nonempty unsupervised prefix and assistant target are required')
    return positions[0] - 1


def classify_hidden(head, hidden, positions):
    if hidden.ndim != 3 or positions.shape != (hidden.shape[0],):
        raise ValueError('Expected hidden [batch,sequence,hidden] and one prefix position per row')
    if torch.any(positions < 0) or torch.any(positions >= hidden.shape[1]):
        raise ValueError('Classification prefix position is outside the input sequence')
    selected = hidden[torch.arange(hidden.shape[0], device=hidden.device), positions]
    # PEFT modules_to_save may maintain trainable weights in fp32.
    return head(selected.to(dtype=next(head.parameters()).dtype))


def classification_loss(logits, targets):
    """Mean of six independent CE losses. All-ignored count rows contribute zero."""
    if logits.ndim != 2 or logits.shape[-1] != sum(GROUP_SIZES):
        raise ValueError('Expected [batch,12] classification logits')
    if targets.shape != (logits.shape[0], len(GROUP_SIZES)):
        raise ValueError('Expected [batch,6] classification targets')
    active = targets != -100
    if torch.any(active.any(-1) != active.all(-1)):
        raise ValueError('A row must supervise all six checks or be a count-only row')
    if not active.any():
        return logits.sum() * 0
    losses = []
    for i, group in enumerate(logits.split(GROUP_SIZES, dim=-1)):
        y = targets[:, i]
        mask = y != -100
        if torch.any(y[mask] < 0) or torch.any(y[mask] >= GROUP_SIZES[i]):
            raise ValueError(f'Invalid label for {CHECK_NAMES[i]}')
        losses.append(F.cross_entropy(group[mask].float(), y[mask]))
    return torch.stack(losses).mean()


def decode_classification(logits):
    if logits.ndim != 2 or logits.shape[-1] != sum(GROUP_SIZES):
        raise ValueError('Expected [batch,12] classification logits')
    result = []
    groups = logits.float().split(GROUP_SIZES, dim=-1)
    for row in range(logits.shape[0]):
        checks = {}
        for name, group in zip(CHECK_NAMES, groups):
            probs = group[row].softmax(-1)
            i = int(probs.argmax())
            checks[name] = {'label': STATES[i], 'probabilities': probs.detach().cpu().tolist()}
        result.append(checks)
    return result


@torch.no_grad()
def classify_prefix(model, inputs):
    """Classify a prompt-only, device-placed HF/Swift inference batch.

    Encode without the assistant answer, in transformers inference mode. Use
    ordinary generate separately for evidence/count localization; do not pass
    quality_positions to generate, since cached continuation positions differ.
    """
    if model.training:
        raise ValueError('Call model.eval() for inference')
    if 'labels' in inputs:
        raise ValueError('Classification inference requires prompt-only input, without labels')
    values = dict(inputs)
    values.pop('classification_labels', None)
    values.pop('quality_positions', None)
    tokens = values.get('input_ids')
    if tokens is None:
        tokens = values['inputs_embeds']
    mask = values.get('attention_mask')
    if mask is None:
        positions = torch.full((tokens.shape[0],), tokens.shape[1]-1, device=tokens.device, dtype=torch.long)
    else:
        if mask.ndim != 2 or not mask.bool().any(-1).all():
            raise ValueError('Expected a nonempty 2D attention mask')
        indices = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
        positions = indices.masked_fill(~mask.bool(), -1).max(-1).values
    values.update(quality_positions=positions, logits_to_keep=1, use_cache=False)
    return decode_classification(model(**values).classification_logits)
