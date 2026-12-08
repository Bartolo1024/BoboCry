"""Matched natural-duration diagnostic, validation only; never selects checkpoints."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import correlate
from tqdm import tqdm

from infant_cry.common import ROOT, checksum, write_json
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.preprocessing.audio import load_audio
from infant_cry.training.checkpointing import load_model
from infant_cry.training.metrics import metrics


def bounds(center, seconds, duration):
    if duration < seconds:
        raise ValueError("A natural window cannot exceed the source duration")
    start = min(max(0.0, center - seconds / 2), duration - seconds)
    return start, start + seconds


def coverage(intervals, start, end):
    """Union coverage: overlapping annotations must not be double counted."""
    merged = []
    for a, b in sorted((max(start, a), min(end, b)) for a, b in intervals):
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return sum(b - a for a, b in merged) / (end - start)


def alignment(parent, child, sr, expected):
    """Verify native waveform match near metadata onset, allowing sample rounding."""
    lo = max(0, round((expected - 0.2) * sr))
    hi = min(len(parent), round((expected + 0.2) * sr) + len(child))
    region = parent[lo:hi].astype('float64')
    x = child.astype('float64')
    x -= x.mean()
    if len(region) < len(x) or np.linalg.norm(x) == 0:
        return 0.0, None
    n = len(x)
    sums = np.r_[0, np.cumsum(region)]
    squares = np.r_[0, np.cumsum(region * region)]
    energy = squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
    scores = correlate(region, x, mode='valid', method='fft') / np.sqrt(
        np.maximum(energy, 1e-20) * np.sum(x * x)
    )
    k = int(np.argmax(np.abs(scores)))
    return float(abs(scores[k])), (lo + k) / sr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='artifacts/expanded/long_windows_v1')
    parser.add_argument('--checkpoint', default='artifacts/experiments/enes_ast_partial_permission_v1/split/best_model')
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / 'data/domain_adaptation/enes_permission_v1/enes_supervised_reserved.parquet'
    bouts_path = ROOT / 'data/domain_adaptation/expanded_v1/enes_bouts_reserved.parquet'
    source_hash = checksum(source)
    segments = pd.read_parquet(source)
    bouts = pd.read_parquet(bouts_path)
    heldout = bouts[bouts.partition.eq('validation')].copy()
    segments = segments[segments.partition.eq('validation')].copy()
    assert set(heldout.infant_id).isdisjoint(bouts[bouts.partition.ne('validation')].infant_id)
    selected, excluded = [], []
    for row in heldout.sort_values('recording_id').itertuples():
        group = segments[segments.recording_id.eq(row.recording_id)].sort_values(['start_P', 'sample_id'])
        if row.duration_seconds < 20 or group.empty:
            excluded.append({'recording_id': row.recording_id, 'reason': 'less_than_20_seconds_or_no_eligible_segment'})
            continue
        # Midpoint by annotated temporal order, independent of model predictions.
        anchor = group.iloc[len(group) // 2]
        if group.normalized_label.nunique() != 1 or anchor.normalized_label != row.normalized_label:
            raise ValueError('Within-parent context disagreement')
        parent, sr = sf.read(row.audio_path, dtype='float32', always_2d=True)
        child, csr = sf.read(anchor.audio_path, dtype='float32', always_2d=True)
        if sr != csr:
            raise ValueError('Native child/parent rate mismatch')
        score, onset = alignment(parent.mean(1), child.mean(1), sr, float(anchor.start_P) - 0.05)
        if score < 0.95:
            excluded.append({'recording_id': row.recording_id, 'reason': 'native_alignment_below_0.95', 'correlation': score})
            continue
        center = onset + len(child) / sr / 2
        native_start = round(onset * sr)
        aligned = parent[native_start:native_start + len(child)].mean(1)
        rms_ratio = float(np.sqrt(np.mean(child.mean(1)**2) / np.mean(aligned**2)))
        record = {
            'sample_id': anchor.sample_id, 'recording_id': row.recording_id,
            'infant_id': row.infant_id, 'normalized_label': row.normalized_label,
            'parent_path': row.audio_path, 'short_path': anchor.audio_path,
            'parent_sha256': checksum(Path(row.audio_path)),
            'short_sha256': checksum(Path(anchor.audio_path)),
            'short_seconds': len(child) / sr, 'parent_seconds': len(parent) / sr,
            'center': center, 'native_alignment_correlation': score, 'partition': 'validation',
            'child_parent_rms_ratio': rms_ratio,
        }
        intervals = list(zip(group.start_P, group.end_P))
        for seconds in (5, 10, 20):
            a, b = bounds(center, seconds, len(parent) / sr)
            record[f'start_{seconds}'] = a
            record[f'annotated_fraction_{seconds}'] = coverage(intervals, a, b)
        selected.append(record)
    frame = pd.DataFrame(selected)
    if frame.empty:
        raise ValueError('No verified matched bouts')
    frame.to_parquet(out / 'matched_validation.parquet', index=False)
    ratios = frame.child_parent_rms_ratio.to_numpy()
    write_json(out / 'export_amplitude_audit.json', {
        'comparison': 'RMS of child export versus its aligned native parent interval',
        'count': len(ratios),
        'ratio_quantiles': dict(zip(['min', 'p25', 'median', 'p75', 'max'], np.quantile(ratios, [0, .25, .5, .75, 1]).tolist())),
        'count_outside_1_percent': int(np.sum(np.abs(ratios - 1) > .01)),
    })
    write_json(out / 'excluded.json', excluded)
    write_json(out / 'protocol.json', {
        'source_sha256': source_hash, 'bouts_sha256': checksum(bouts_path),
        'checkpoint': args.checkpoint, 'checkpoint_sha256': checksum(ROOT / args.checkpoint / 'weights.pt'),
        'selection': 'One middle annotated segment per validation bout; parent >=20s; native match >=0.95',
        'test_enabled': False, 'device': 'cpu', 'threads': 2,
        'aggregation': 'Arithmetic mean of logits from nonoverlapping 5s windows',
        'direct_10s': 'Official fixed 1024-frame extractor unchanged; longer waveform is an input distribution shift',
        'annotation_coverage': 'Union of eligible annotated cry intervals only; lower bound, not silence ground truth',
        'temperature': 'Previously fitted on short validation clips, not refitted here; not independent calibration assessment',
    })
    torch.set_num_threads(2)
    model, meta = load_model(ROOT / args.checkpoint, 'cpu')
    model.requires_grad_(False)
    proc = AudioProcessor(meta['config']['audio'], 'ast', model.extractor)
    assert proc.sr == 16000 and proc.length == 80000
    assert model.extractor.max_length == 1024
    outputs = {k: [] for k in ('short', 'natural_5s', 'natural_10s_aggregate', 'natural_20s_aggregate', 'natural_10s_direct')}
    started = time.monotonic()

    def predict(wave):
        with torch.inference_mode():
            tensor = proc.tensor(wave).unsqueeze(0)
            assert tuple(tensor.shape) == (1, 1024, 128)
            return model(tensor)[0].numpy()

    for row in tqdm(frame.itertuples(), total=len(frame), desc='Matched validation bouts'):
        wave, sr = load_audio(row.parent_path, proc.sr)
        outputs['short'].append(predict(proc.file(row.short_path)))
        for seconds in (5, 10, 20):
            start = round(getattr(row, f'start_{seconds}') * sr)
            clip = wave[start:start + seconds * sr]
            assert len(clip) == seconds * sr
            logits = [predict(proc.waveform(clip[i:i+proc.length], sr)) for i in range(0, len(clip), proc.length)]
            name = 'natural_5s' if seconds == 5 else f'natural_{seconds}s_aggregate'
            outputs[name].append(np.mean(logits, axis=0))
            if seconds == 10:
                outputs['natural_10s_direct'].append(predict(clip))
        # Incremental results allow inspection without touching the ongoing GPU run.
        np.savez(out / 'logits_in_progress.npz', **{k: np.asarray(v) for k, v in outputs.items()})
    labels = meta['labels']
    y = np.array([labels.index(k) for k in frame.normalized_label])
    results = {}
    for name, values in outputs.items():
        z = np.asarray(values)
        results[name] = {
            'raw': metrics(y, z, labels),
            'fixed_short_clip_temperature': metrics(y, z, labels, meta.get('temperature', 1)),
            'per_infant': {str(infant): metrics(y[mask], z[mask], labels) for infant in sorted(frame.infant_id.unique()) if (mask := frame.infant_id.eq(infant).to_numpy()).any()},
        }
    np.savez(out / 'logits.npz', y=y, **outputs)
    assert checksum(source) == source_hash
    write_json(out / 'results.json', {
        'conditions': results, 'seconds': time.monotonic() - started,
        'recording_groups': len(frame), 'source_infants': int(frame.infant_id.nunique()),
        'excluded_bouts': len(excluded), 'class_counts': frame.normalized_label.value_counts().to_dict(),
        'labels': labels, 'test_enabled': False,
    })
    print(json.dumps({k: v['raw']['macro_f1'] for k, v in results.items()}, indent=2))


if __name__ == '__main__':
    main()
