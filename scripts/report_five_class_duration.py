"""Report the primary five-class duration comparison; aggregate-only W&B logging."""

import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.special import softmax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from infant_cry.common import ROOT, write_json
from infant_cry.splits.strategies import components
from infant_cry.training.metrics import metrics
from infant_cry.training.tracking import MetricTracker
from infant_cry.preprocessing.audio import load_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='artifacts/expanded/five_class_duration_v1')
    parser.add_argument('--wandb', action='store_true')
    args = parser.parse_args()
    root = ROOT / args.input
    results = json.loads((root / 'results.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    labels = results['labels']
    frame = pd.read_parquet(root / 'validation_manifest.parquet')
    frame['connected_group'] = components(frame)
    logits = np.load(root / 'logits.npz')
    connected = {}
    for name in results['conditions']:
        rows = frame[['normalized_label', 'connected_group']].copy()
        if rows.groupby('connected_group').normalized_label.nunique().max() > 1:
            raise ValueError('Conflicting labels inside duplicate/recording component')
        for i in range(len(labels)):
            rows[f'z{i}'] = logits[name][:, i]
        g = rows.groupby('connected_group').agg({'normalized_label': 'first', **{f'z{i}': 'mean' for i in range(len(labels))}})
        connected[name] = metrics([labels.index(k) for k in g.normalized_label], g[[f'z{i}' for i in range(len(labels))]].to_numpy(), labels)
    write_json(root / 'connected_group_metrics.json', connected)
    report = ROOT / 'reports' / (Path(args.input).name.upper() + '_REPORT.md')
    if report.exists():
        raise FileExistsError(report)
    lines = ['# Five-class reason model: original recording duration test', '',
             'The primary task is **Hungry, Belly pain, Burping, Discomfort, Tired**. Enes context classification (hungry, discomfort, isolation) is a separate auxiliary task; its metrics are not five-class reason results. Isolation is never mapped to tiredness.', '',
             f"Checkpoint: `{protocol['checkpoint']}`. Existing controlled partial-finetuning reference, unchanged. No new training or checkpoint selection was performed.", '',
             f"Evaluated all **{sum(results['counts'].values())} validation rows**, representing **{results['recording_groups']} recording groups**, with all five labels. Test evaluation remained disabled. Pinned split SHA256: `{protocol['manifest_sha256']}`.", '',
             '| Class | Validation rows |', '|---|---:|']
    lines += [f'| {label} | {results["counts"][label]} |' for label in labels]
    lines += ['', f"Original files span {results['duration_min']:.2f}–{results['duration_max']:.2f} seconds, median {results['duration_median']:.2f}s. **No validation file reaches ten seconds.** There is no genuine 10–20-second five-class comparison available in this pinned inventory. No clips were concatenated, repeated, or relabeled.", '',
              'Compared each center five-second crop with its full original recording. Five-second source files are unchanged between conditions. The official AST extractor retains its 1024-frame shape; full input changes audio duration, not positional embeddings. The reference model was trained using five-second crops.', '',
              '## Row-level results', '',
              '| Input | Accuracy | Macro F1 | Balanced accuracy | NLL | ECE | Brier |', '|---|---:|---:|---:|---:|---:|---:|']
    for name, result in results['conditions'].items():
        m = result['raw']
        lines.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} | {m['nll']:.4f} | {m['ece_10_bins']:.4f} | {m['brier']:.4f} |")
    lines += ['', '## Per-class results', '', '| Input | Class | Precision | Recall | F1 | Support |', '|---|---|---:|---:|---:|---:|']
    for name, result in results['conditions'].items():
        for label in labels:
            m = result['raw']['per_class'][label]
            lines.append(f"| {name} | {label} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1-score']:.4f} | {int(m['support'])} |")
    lines += ['', '## Recording-group aggregation', '', f"Mean logits within {frame.connected_group.nunique()} connected recording/duplicate groups. This accounts for recordings shared under different source recording IDs; the 161 raw recording IDs are not 161 independent recordings.", '', '| Input | Macro F1 | Balanced accuracy |', '|---|---:|---:|']
    for name, result in results['conditions'].items():
        m = connected[name]
        lines.append(f"| {name} | {m['macro_f1']:.4f} | {m['balanced_accuracy']:.4f} |")
    lines += ['', '## Limits', '',
              'No verified infant identifiers exist for these development recordings, so infant-independent generalization cannot be established. Donate a Cry and the Kaggle repackaging are not independent source corpora. Original annotation conflicts remain excluded by the existing pinned protocol.', '',
              'This is a historical development diagnostic, not independent home evaluation or hyperparameter optimization. The earlier reference Macro F1 used its existing sliding-window procedure and is not directly interchangeable with the center-crop/full-input results above. Previously fitted temperature results are saved in JSON; calibration was not refitted here and is not independently assessed.', '',
              'Longer five-class testing requires genuine longer source recordings with compatible context annotations. Enes audio cannot invent missing belly-pain, burping, or tired labels. No deployed model or active training configuration was changed.', '',
              f"CPU evaluation time: {results['seconds']:.1f}s. Confusion matrices: `{args.input}/confusion_matrices.png`. Full logits and metrics: `{args.input}`.", '',
              '## Reproduction', '', 'Choose a new output directory in a copy of the YAML; existing artifacts are protected.', '', '```bash',
              "CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/evaluate_five_class_duration.py --config configs/evaluation/five_class_duration.yaml",
              '.venv/bin/python scripts/report_five_class_duration.py --wandb', '```']
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for row, (name, value) in enumerate(results['conditions'].items()):
        counts = np.asarray(value['raw']['confusion_matrix'])
        for col, matrix in enumerate([counts, counts / np.maximum(counts.sum(1, keepdims=True), 1)]):
            ax = axes[row, col]
            ax.imshow(matrix, cmap='Blues', vmin=0)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, f'{matrix[i,j]:.1%}' if col else str(matrix[i,j]), ha='center', color='darkred')
            ax.set(xticks=range(5), yticks=range(5), xticklabels=labels, yticklabels=labels, xlabel='Predicted', ylabel='Source label', title=name + (' percentages' if col else ' counts'))
    fig.tight_layout()
    fig.savefig(root / 'confusion_matrices.png', dpi=140)
    plt.close(fig)
    previews = root / 'previews'
    previews.mkdir(exist_ok=True)
    page = ['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>BoboCry five-class examples</title><style>body{background:#09090b;color:#f4f4f5;font:16px system-ui;max-width:1000px;margin:40px auto;padding:24px}article{border:1px solid #27272a;padding:20px;margin:16px 0;border-radius:12px}audio{width:100%}h2{color:#2dd4bf}</style><h1>Five-class reason model</h1><p>Hungry · Belly pain · Burping · Discomfort · Tired</p><p>Local validation examples, first recording per source label; not selected for prediction correctness. Experimental acoustic categories, not confirmed causes or medical diagnoses. No autoplay or external audio upload.</p>']
    for label in labels:
        idx = frame.index[frame.normalized_label.eq(label)][0]
        wave, sr = load_audio(frame.loc[idx, 'audio_path'])
        start = (len(wave) - 5 * sr) // 2
        for condition, audio in [('center_5s', wave[start:start+5*sr]), ('full_original', wave)]:
            name = f'{label}_{condition}.wav'
            sf.write(previews / name, audio, sr, subtype='PCM_16')
            p = softmax(logits[condition][idx])
            pred = labels[int(p.argmax())]
            distribution = ' · '.join(f'{k.replace("_", " ")}: {v:.1%}' for k, v in zip(labels, p))
            page.append(f'<article><h2>{html.escape(label.replace("_", " "))} · {condition}</h2><p>Source annotation: {label.replace("_", " ")}<br>Prediction: {pred.replace("_", " ")} · {len(audio)/sr:.2f} seconds</p><audio controls preload="none" src="previews/{name}"></audio><p>Raw probabilities: {html.escape(distribution)}</p></article>')
    page.append('<script>document.querySelectorAll("audio").forEach(a=>a.addEventListener("play",()=>document.querySelectorAll("audio").forEach(b=>{if(a!==b)b.pause()})));</script>')
    (root / 'listen.html').write_text('\n'.join(page))
    lines += ['', f'Local playable examples for all five classes: `{args.input}/listen.html`.']
    if args.wandb:
        meta = json.loads((ROOT / protocol['checkpoint'] / 'metadata.json').read_text())
        cfg = meta['config']
        cfg['experiment']['name'] = Path(args.input).name
        cfg['tracking'].update(backend='wandb', mode='online', run_id=None)
        tracker = MetricTracker(cfg, root, 'validation_duration')
        try:
            for name, result in results['conditions'].items():
                values = {f'{name}/{k}': result['raw'][k] for k in ['accuracy', 'macro_f1', 'balanced_accuracy', 'nll', 'ece_10_bins', 'brier']}
                values.update({f'{name}/{label}/recall': result['raw']['per_class'][label]['recall'] for label in labels})
                tracker.log(values)
        finally:
            tracker.finish()
        lines += ['', 'W&B aggregate metrics: ' + json.loads((root / 'tracking.json').read_text())['url']]
    report.write_text('\n'.join(lines) + '\n')
    print(report)


if __name__ == '__main__':
    main()
