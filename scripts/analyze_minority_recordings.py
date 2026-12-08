"""Per-recording audit, reusing saved validation logits without touching test."""

import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft
from scipy.special import softmax
from infant_cry.common import ROOT, write_json, jsonl
from infant_cry.preprocessing.audio import load_audio
from infant_cry.features.acoustic import extract
from infant_cry.research.features import pitch_harmonic, PITCH_NAMES


def main():
    root = ROOT / "artifacts/data_centric/v1"
    out = root / "minority"
    out.mkdir(exist_ok=False)
    df = pd.read_parquet(root / "features/metadata.parquet")
    val = df[df.partition == "validation"].reset_index(drop=True)
    raw = {r["path"]: r for r in jsonl(ROOT / "data/manifests/audio.jsonl")}
    predictions = {}
    for folder in sorted((ROOT / "artifacts/experiments").glob("controlled_ast_*/split")):
        m = json.loads((folder / "best_model/metadata.json").read_text())
        labels = m["labels"]
        split = pd.read_parquet(folder / "split_manifest.parquet")
        vv = split[split.partition == "validation"].reset_index(drop=True)
        z = np.load(folder / "best_validation_logits.npz")
        assert list(vv.sample_id) == list(val.sample_id)
        assert np.array_equal(z["y"], [labels.index(k) for k in vv.normalized_label])
        temperature = m["temperature"]
        a = softmax(z["logits"], axis=1)
        b = softmax(z["logits"] / temperature, axis=1)
        predictions[folder.parent.name] = [
            {
                "predicted_label": labels[int(p.argmax())],
                "raw_logits": dict(zip(labels, map(float, zz))),
                "raw_probabilities": dict(zip(labels, map(float, p))),
                "calibrated_probabilities": dict(zip(labels, map(float, q))),
                "temperature": temperature,
                "calibration_scope": "fitted and evaluated on same validation; apparent calibration",
            }
            for zz, p, q in zip(z["logits"], a, b)
        ]
    records = []
    for i, row in val.iterrows():
        if row.normalized_label not in ["discomfort", "tired"]:
            continue
        y, sr = load_audio(row.audio_path)
        stem = row.sample_id.split(":")[0]
        f, t, z = stft(y, sr, nperseg=512, noverlap=256)
        fig, axes = plt.subplots(2, 1, figsize=(10, 5), layout="constrained")
        axes[0].plot(np.arange(len(y)) / sr, y, linewidth=0.4)
        axes[0].set(
            xlabel="Seconds",
            ylabel="Amplitude",
            title=f"{row.normalized_label} | {row.dataset_name} | {stem}",
        )
        im = axes[1].pcolormesh(
            t,
            f,
            20 * np.log10(np.maximum(np.abs(z), 1e-8)),
            vmin=-80,
            vmax=0,
            shading="auto",
            cmap="magma",
        )
        axes[1].set(xlabel="Seconds", ylabel="Hz")
        fig.colorbar(im, ax=axes[1], label="dB amplitude")
        fig.savefig(out / (stem + ".png"), dpi=140)
        plt.close(fig)
        features = extract(y, sr)
        names = (
            [f"mfcc_{j}_mean" for j in range(20)]
            + [f"mfcc_{j}_std" for j in range(20)]
            + [
                f"{s}_{stat}"
                for stat in ["mean", "std"]
                for s in ["spectral_centroid", "spectral_bandwidth", "zcr", "rms"]
            ]
        )
        records.append(
            {
                "sample_id": row.sample_id,
                "dataset_name": row.dataset_name,
                "original_label": row.original_label,
                "normalized_label": row.normalized_label,
                "audio_path": row.audio_path,
                "recording_id": row.recording_id,
                "duplicate_group_id": row.duplicate_group_id,
                "infant_id": None,
                "original_metadata": raw.get(row.audio_path),
                "duration_seconds": len(y) / sr,
                "acoustics": dict(zip(PITCH_NAMES, map(float, pitch_harmonic(y, sr)))),
                "mfcc_spectral_statistics": dict(zip(names, map(float, features))),
                "figure": str((out / (stem + ".png")).relative_to(ROOT)),
                "predictions": {k: v[i] for k, v in predictions.items()},
                "annotation_assessment": "Weak source annotation; model disagreement does not establish a label error. No automatic correction.",
            }
        )
    assert len(records) == 20
    write_json(out / "records.json", records)
    summary = []
    for name in predictions:
        for label in ["discomfort", "tired"]:
            rr = [r for r in records if r["normalized_label"] == label]
            pp = [r["predictions"][name]["predicted_label"] for r in rr]
            summary.append(
                {
                    "model": name,
                    "label": label,
                    "support": len(rr),
                    "correct": pp.count(label),
                    "predicted_hungry": pp.count("hungry"),
                }
            )
    pd.DataFrame(summary).to_csv(out / "confusion_summary.csv", index=False)
    print("Audited", len(records), "recordings and", len(predictions), "controlled models")


if __name__ == "__main__":
    main()
