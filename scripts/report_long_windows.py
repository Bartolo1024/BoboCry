"""Summarize a completed matched-duration diagnostic and create local listening examples."""

import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.special import softmax

from infant_cry.common import ROOT, write_json
from infant_cry.preprocessing.audio import load_audio
from infant_cry.training.metrics import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='artifacts/expanded/long_windows_v1')
    parser.add_argument('--wandb', action='store_true', help='Log aggregate metrics only')
    args = parser.parse_args()
    root = ROOT / args.input
    results = json.loads((root / 'results.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    frame = pd.read_parquet(root / 'matched_validation.parquet')
    excluded = json.loads((root / 'excluded.json').read_text())
    audit = json.loads((root / 'export_amplitude_audit.json').read_text())
    logits = np.load(root / 'logits.npz')
    labels = results['labels']
    conditions = results['conditions']
    control_path = root / 'parent_short_control.json'
    if control_path.exists():
        control = json.loads(control_path.read_text())
        conditions = {'short': conditions['short'], 'parent_short_control': control,
                      **{k: v for k, v in conditions.items() if k != 'short'}}
    y = logits['y']
    majority = int(np.bincount(y, minlength=len(labels)).argmax())
    z = np.zeros((len(y), len(labels)))
    z[:, majority] = 1
    baseline = metrics(y, z, labels)
    intervals = {}
    if control_path.exists():
        rng = np.random.default_rng(42)
        groups = [np.flatnonzero(frame.infant_id.eq(k)) for k in sorted(frame.infant_id.unique())]
        control_pred = np.load(root / 'parent_short_logits.npy').argmax(1)

        def macro(target, prediction):
            cm = np.bincount(target * len(labels) + prediction, minlength=len(labels)**2).reshape(len(labels), len(labels))
            return float(np.mean(2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)))

        boot = [np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))]) for _ in range(2000)]
        reference = np.array([macro(y[ix], control_pred[ix]) for ix in boot])
        for name in results['conditions']:
            pred = logits[name].argmax(1)
            delta = np.array([macro(y[ix], pred[ix]) for ix in boot]) - reference
            intervals[name] = np.quantile(delta, [0.025, 0.975]).tolist()
        write_json(root / 'paired_infant_bootstrap.json', {
            'reference': 'parent_short_control', 'seed': 42, 'replicates': 2000,
            'unit': 'source infant, resampling all its bouts together',
            'macro_f1_difference_percentile_intervals': intervals,
            'limitation': 'Exploratory empirical bootstrap from only four infants, not population-level evidence',
        })
    lines = [
        '# Natural longer-window validation diagnostic', '',
        'Executed on 2026-12-03. No training, checkpoint selection, threshold tuning, or test evaluation was performed.', '',
        f"Checkpoint: `{protocol['checkpoint']}`. Existing completed partial AST model; the ongoing home-augmentation campaign was not changed.", '',
        f"Matched sample: **{len(frame)} original bouts**, one deterministic middle annotated cry per bout, **{results['source_infants']} source infants**. Excluded {len(excluded)} of {len(frame) + len(excluded)} validation bouts. Exclusion reasons: {pd.Series([x['reason'] for x in excluded]).value_counts().to_dict()}. Exact exclusion records and source checksums are saved alongside the results.", '',
        'This is a recording-level comparison on the same eligible bouts, not directly comparable to the prior 4,181-segment validation score. All conditions have identical source annotations and class counts. It is development evidence, not an independent home benchmark.', '',
        f"Class counts: {results['class_counts']}. Median short anchor: {frame.short_seconds.median():.3f}s. Short anchors exceeding five seconds use the existing center crop.", '',
        'The 5-second condition uses natural parent audio. The 10- and 20-second aggregate conditions average logits from two/four nonoverlapping five-second windows. The direct 10-second condition fills more of the official 1024-frame AST input, without modifying positions or feature normalization; it introduces a training/inference duration mismatch.', '',
        f"The parent-short control extracts the exact aligned short interval from the original bout. It distinguishes duration effects from short-clip export processing. The native RMS audit found {audit['count_outside_1_percent']}/{audit['count']} exported clips differed by more than 1% in RMS; median child/parent RMS ratio {audit['ratio_quantiles']['median']:.3f}, minimum {audit['ratio_quantiles']['min']:.3f}. This ratio alone does not establish whether the difference came from gain or edge fading.", '',
        '| Condition | Accuracy | Macro F1 | Balanced accuracy | Discomfort recall | NLL | ECE |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, result in conditions.items():
        m = result['raw']
        lines.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} | {m['per_class']['discomfort']['recall']:.4f} | {m['nll']:.4f} | {m['ece_10_bins']:.4f} |")
    lines += ['', f"Always-{labels[majority]} baseline: accuracy {baseline['accuracy']:.4f}, Macro F1 {baseline['macro_f1']:.4f}, balanced accuracy {baseline['balanced_accuracy']:.4f}.", '',
              '## Uncertainty and interpretation', '',
              'Only four validation infants are represented. Multiple bouts from an infant are correlated. Per-infant results are retained in local JSON; they are not sent to tracking services. The label is the source bout context, not a confirmed physiological cause. Longer windows may contain other vocalizations and background sounds. This test cannot establish performance on a baby monitor in the target house.', '',
              'Previously fitted short-clip temperature is reused, not refitted. Its results are apparent development calibration on related validation data, not independent calibration evidence.', '',
              '| Condition | NLL after existing temperature | ECE | Brier |', '|---|---:|---:|---:|']
    for name, result in conditions.items():
        m = result['fixed_short_clip_temperature']
        lines.append(f"| {name} | {m['nll']:.4f} | {m['ece_10_bins']:.4f} | {m['brier']:.4f} |")
    if intervals:
        lines += ['', 'Paired infant-bootstrap 95% percentile intervals for Macro F1 change versus the parent-short control (2,000 replicates, seed 42). With only four infants, these are exploratory and cannot establish population generalization.', '']
        for name, (low, high) in intervals.items():
            lines.append(f'- {name}: [{low:.4f}, {high:.4f}].')
    lines += ['', '## Annotated audio coverage', '']
    for seconds in (5, 10, 20):
        lines.append(f"- {seconds}s windows: mean eligible annotated-cry coverage {frame[f'annotated_fraction_{seconds}'].mean():.1%}.")
    lines += ['', 'Coverage counts the union of eligible annotated intervals. It is a lower bound: the remainder is not necessarily silence or non-cry. No unannotated portion was assigned a new label.', '',
              '## Reproduction', '', '```bash',
              "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/evaluate_long_windows.py --output artifacts/expanded/long_windows_v2",
              "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/evaluate_parent_short_control.py --input artifacts/expanded/long_windows_v2",
              '.venv/bin/python scripts/report_long_windows.py --input artifacts/expanded/long_windows_v2', '```', '',
              f"Evaluation ran on CPU with two threads in {results['seconds']:.1f} seconds. The GPU campaign continued separately.", '',
              f"Detailed metrics, per-infant results, all logits, verified source manifest, exclusions and protocol: `{args.input}`. Playable local examples: `{args.input}/listen.html`. Audio is neither uploaded nor played automatically."]
    # Plot count and row-normalized confusion matrices for every condition.
    fig, axes = plt.subplots(len(conditions), 2, figsize=(10, 4 * len(conditions)))
    for row, (name, value) in enumerate(conditions.items()):
        counts = np.asarray(value['raw']['confusion_matrix'])
        normalized = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        for col, matrix in enumerate((counts, normalized)):
            ax = axes[row, col]
            ax.imshow(matrix, cmap='Blues', vmin=0)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, f'{matrix[i,j]:.1%}' if col else str(matrix[i,j]), ha='center')
            ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels, xlabel='Predicted', ylabel='Source annotation', title=name + (' percentages' if col else ' counts'))
    fig.tight_layout()
    fig.savefig(root / 'confusion_matrices.png', dpi=140)
    plt.close(fig)
    # Select first case per class without using predictions/correctness.
    previews = root / 'previews'
    previews.mkdir(exist_ok=True)
    parts = ['<!doctype html><meta charset="utf-8"><title>BoboCry longer recordings</title><style>body{background:#09090b;color:#f4f4f5;font:16px system-ui;max-width:1000px;margin:40px auto;padding:24px}article{border:1px solid #27272a;padding:20px;margin:16px 0;border-radius:12px}audio{width:100%}h2{color:#2dd4bf}</style><h1>Same bout, more natural context</h1><p>Local validation examples. Experimental acoustic categories, not confirmed causes or medical diagnoses. No autoplay or external services. First deterministic case per class, independent of prediction.</p>']
    for label in labels:
        idx = frame.index[frame.normalized_label.eq(label)][0]
        row = frame.loc[idx]
        parent, sr = load_audio(row.parent_path)
        for condition, seconds in [('short', 0), ('natural_5s', 5), ('natural_10s_aggregate', 10), ('natural_20s_aggregate', 20)]:
            if seconds:
                a = round(row[f'start_{seconds}'] * sr)
                audio = parent[a:a+seconds*sr]
            else:
                audio, _ = load_audio(row.short_path)
            filename = f'{label}_{condition}.wav'
            sf.write(previews / filename, audio, sr, subtype='PCM_16')
            p = softmax(logits[condition][idx])
            predicted = labels[int(p.argmax())]
            parts.append(f'<article><h2>{html.escape(label)} · {html.escape(condition)}</h2><p>Model prediction: {html.escape(predicted)} · raw confidence {p.max():.1%} · {len(audio)/sr:.2f} seconds</p><audio controls preload="none" src="previews/{filename}"></audio></article>')
    parts.append('<script>document.querySelectorAll("audio").forEach(a=>a.addEventListener("play",()=>document.querySelectorAll("audio").forEach(b=>{if(a!==b)b.pause()})));</script>')
    (root / 'listen.html').write_text('\n'.join(parts))
    report = ROOT / 'reports' / (Path(args.input).name.upper() + '_REPORT.md')
    if report.exists():
        raise FileExistsError(report)
    report.write_text('\n'.join(lines) + '\n')
    write_json(root / 'majority_baseline.json', baseline)
    if args.wandb:
        from infant_cry.training.tracking import MetricTracker

        meta = json.loads((ROOT / protocol['checkpoint'] / 'metadata.json').read_text())
        config = meta['config']
        config['experiment']['name'] = Path(args.input).name
        config['tracking'].update(backend='wandb', mode='online', run_id=None)
        tracker = MetricTracker(config, root, 'validation_duration_diagnostic')
        try:
            for name, result in conditions.items():
                tracker.log({
                    f'duration/{name}/{key}': result['raw'][key]
                    for key in ('accuracy', 'macro_f1', 'balanced_accuracy', 'nll', 'ece_10_bins', 'brier')
                })
            tracker.log({'recording_groups': len(frame), 'source_infant_count': results['source_infants']})
        finally:
            tracker.finish()
        tracking = json.loads((root / 'tracking.json').read_text())
        with report.open('a') as f:
            f.write('\nW&B aggregate metrics: ' + str(tracking['url']) + '\n')
    print(report)


if __name__ == '__main__':
    main()
