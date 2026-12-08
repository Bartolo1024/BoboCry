"""Compare five-second crops to full source recordings for the five-class task."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from infant_cry.common import ROOT, checksum, write_json
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.preprocessing.audio import load_audio
from infant_cry.training.checkpointing import load_model
from infant_cry.training.metrics import metrics


LABELS = ['hungry', 'belly_pain', 'burping', 'discomfort', 'tired']


def validate_config(cfg):
    if cfg['labels'] != LABELS:
        raise ValueError('This protocol requires all five everyday reason classes')
    if cfg['partition'] != 'validation' or cfg['test_enabled']:
        raise ValueError('Only development validation is permitted')
    if cfg['crop_seconds'] != 5 or cfg['maximum_source_seconds'] > 10:
        raise ValueError('Preserve five-second training crop and official AST capacity')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/evaluation/five_class_duration.yaml')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    validate_config(cfg)
    manifest = ROOT / cfg['manifest']
    assert checksum(manifest) == cfg['manifest_sha256']
    frame = pd.read_parquet(manifest)
    frame = frame[frame.partition.eq('validation')].reset_index(drop=True)
    assert set(frame.normalized_label) == set(LABELS)
    assert frame.duration_seconds.max() <= cfg['maximum_source_seconds']
    out = ROOT / cfg['output']
    out.mkdir(parents=True, exist_ok=False)
    frame.to_parquet(out / 'validation_manifest.parquet', index=False)
    write_json(out / 'protocol.json', cfg | {
        'checkpoint_sha256': checksum(ROOT / cfg['checkpoint'] / 'weights.pt'),
        'device': 'cpu', 'threads': 2,
        'scope': 'Matched validation comparison; full original audio, never repetition or concatenation',
    })
    torch.set_num_threads(2)
    model, meta = load_model(ROOT / cfg['checkpoint'], 'cpu')
    assert meta['labels'] == LABELS
    model.requires_grad_(False)
    processor = AudioProcessor(meta['config']['audio'], 'ast', model.extractor)
    assert processor.length == 80000 and model.extractor.max_length == 1024
    outputs = {'center_5s': [], 'full_original': []}
    durations = []
    start = time.monotonic()
    for row in tqdm(frame.itertuples(), total=len(frame), desc='Five-class validation'):
        assert checksum(ROOT / row.audio_path) == row.sha256
        wave, sr = load_audio(row.audio_path, processor.sr)
        duration = len(wave) / sr
        if not cfg['crop_seconds'] <= duration <= cfg['maximum_source_seconds']:
            raise ValueError('Decoded duration outside protocol; do not pad or truncate silently')
        durations.append(duration)
        for condition, audio in [('center_5s', processor.waveform(wave, sr)), ('full_original', wave)]:
            with torch.inference_mode():
                tensor = processor.tensor(audio).unsqueeze(0)
                assert tuple(tensor.shape) == (1, 1024, 128)
                outputs[condition].append(model(tensor)[0].numpy())
    y = np.array([LABELS.index(k) for k in frame.normalized_label])
    results = {}
    for name, logits in outputs.items():
        z = np.asarray(logits)
        results[name] = {'raw': metrics(y, z, LABELS), 'fixed_temperature': metrics(y, z, LABELS, meta.get('temperature', 1))}
        grouped = frame[['recording_id', 'normalized_label']].copy()
        for k in range(len(LABELS)):
            grouped[f'z{k}'] = z[:, k]
        if grouped.groupby('recording_id').normalized_label.nunique().max() > 1:
            raise ValueError('Conflicting labels inside recording group')
        g = grouped.groupby('recording_id', sort=True).agg({
            'normalized_label': 'first', **{f'z{k}': 'mean' for k in range(len(LABELS))}
        })
        results[name]['recording_group'] = metrics(
            [LABELS.index(k) for k in g.normalized_label], g[[f'z{k}' for k in range(len(LABELS))]].to_numpy(), LABELS
        )
    np.savez(out / 'logits.npz', y=y, **outputs)
    write_json(out / 'results.json', {
        'conditions': results, 'seconds': time.monotonic() - start,
        'labels': LABELS, 'test_enabled': False,
        'counts': frame.groupby('normalized_label').size().to_dict(),
        'recording_groups': int(frame.recording_id.nunique()),
        'duration_min': min(durations), 'duration_max': max(durations),
        'duration_median': float(np.median(durations)),
        'verified_infant_independence': False,
    })
    assert checksum(manifest) == cfg['manifest_sha256']
    print(json.dumps({k: v['raw']['macro_f1'] for k, v in results.items()}, indent=2))


if __name__ == '__main__':
    main()
