"""Show full experiment status without importing the training environment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'artifacts/dsi_full'
RUNS = (
    'E0_s42', 'E0_s2024', 'E0_s2025', 'E5_s42', 'E4_s42', 'E6_s42',
    'E1_s42', 'E2_s42', 'E3_swap_s42', 'E3_s42', 'E4_s2024', 'E4_s2025',
    'E6_s2024', 'E6_s2025', 'E7_s42',
)


def progress(key):
    directory = ROOT / key
    status = directory / 'progress.json'
    log = ROOT / 'logs' / f'{key}.log'
    if (directory / 'diagnostics.json').exists():
        return 'training and evaluation complete' if key != 'E7_s42' else 'embedding evaluation complete'
    if (ROOT / f'score_{key}.failed').exists():
        return 'evaluation failed; see score log'
    if (directory / 'completed.json').exists():
        return 'training complete; awaiting evaluation'
    if log.exists() and 'Traceback (most recent call last)' in log.read_text(errors='replace')[-5000:]:
        return 'failed; see training log'
    if status.exists():
        try:
            state = json.loads(status.read_text())
        except json.JSONDecodeError:
            return 'writing progress'
        return f"step {state['step']}/{state['max_steps']} (epoch {state['epoch']:.2f})"
    if log.exists():
        return 'starting'
    return 'queued'


if __name__ == '__main__':
    for name in RUNS:
        print(f'{name:14s} {progress(name)}')
    for file in ('ablation_results.csv', 'stability_summary.csv', 'retrieval_latency.csv',
                 'word_occlusion.csv', 'human_review/reviewer_1.csv'):
        if (ROOT / file).exists():
            print(f'Available: {file}')
