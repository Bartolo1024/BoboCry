"""Control for export processing when comparing short clips to natural parent windows."""

import argparse
import json
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

from infant_cry.common import ROOT, checksum, write_json
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.training.checkpointing import load_model
from infant_cry.training.metrics import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='artifacts/expanded/long_windows_v1')
    args = parser.parse_args()
    root = ROOT / args.input
    if (root / 'parent_short_control.json').exists():
        raise FileExistsError('Control already evaluated')
    protocol = json.loads((root / 'protocol.json').read_text())
    path = ROOT / protocol['checkpoint']
    assert checksum(path / 'weights.pt') == protocol['checkpoint_sha256']
    frame = pd.read_parquet(root / 'matched_validation.parquet')
    assert set(frame.partition) == {'validation'}
    torch.set_num_threads(1)
    model, meta = load_model(path, 'cpu')
    model.requires_grad_(False)
    processor = AudioProcessor(meta['config']['audio'], 'ast', model.extractor)
    outputs = []
    started = time.monotonic()
    for row in tqdm(frame.itertuples(), total=len(frame), desc='Parent short controls'):
        assert checksum(ROOT / row.parent_path) == row.parent_sha256
        with sf.SoundFile(row.parent_path) as source:
            sr = source.samplerate
            source.seek(round((row.center - row.short_seconds / 2) * sr))
            wave = source.read(round(row.short_seconds * sr), dtype='float32', always_2d=True).mean(1)
        with torch.inference_mode():
            value = processor.tensor(processor.waveform(wave, sr)).unsqueeze(0)
            outputs.append(model(value)[0].numpy())
    z = np.asarray(outputs)
    labels = meta['labels']
    y = np.array([labels.index(k) for k in frame.normalized_label])
    np.save(root / 'parent_short_logits.npy', z)
    write_json(root / 'parent_short_control.json', {
        'raw': metrics(y, z, labels),
        'fixed_short_clip_temperature': metrics(y, z, labels, meta.get('temperature', 1)),
        'per_infant': {str(infant): metrics(y[mask], z[mask], labels) for infant in sorted(frame.infant_id.unique()) if (mask := frame.infant_id.eq(infant).to_numpy()).any()},
        'seconds': time.monotonic() - started,
        'description': 'Same verified native interval as exported anchor; extracted from parent without export fade/gain processing',
    })


if __name__ == '__main__':
    main()
