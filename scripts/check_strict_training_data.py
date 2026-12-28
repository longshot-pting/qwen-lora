"""Validate the strict-window data and its recorded token budget before launch."""

import hashlib
import json


def check_strict_data(dataset, image_max_tokens, max_length):
    summary = json.loads((dataset / 'summary.json').read_text())
    report_bytes = (dataset / 'validation_report.json').read_bytes()
    if hashlib.sha256(report_bytes).hexdigest() != summary['dataset_sha256']['validation_report.json']:
        raise ValueError('Validation report changed; rerun CPU validation')
    report = json.loads(report_bytes)
    if not summary.get('strict_windows') or summary.get('strict_window_seconds') != 80:
        raise ValueError('Training requires strict80/core4 data, including divided single long subtasks')
    if report.get('status') != 'passed' or report.get('strict_window_seconds') != 80:
        raise ValueError('Finish strict-window CPU validation before training')
    if report['duration_exception_windows'] or report['max_main_window_seconds'] >= 80 - 1e-8:
        raise ValueError('A main window exceeds the strict 80-second limit')
    if not report.get('merged_fragment_labels_preserved') or not report['count_answers_preserved']:
        raise ValueError('CPU validation must verify parent judgments and count targets')
    if image_max_tokens != report['visual_tokens_per_image_limit']:
        raise ValueError('Image token cap differs from the validated configuration')
    if report['max_sequence_token_budget_estimate']['sequence_token_budget_estimate'] > max_length:
        raise ValueError('Maximum sequence length is smaller than the validated token budget')
    return summary, report
