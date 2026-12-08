"""Bounded Enes context benchmark: four deterministic segments per reserved parent."""

import argparse
import gc
import json
import time
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.preprocessing.audio import load_audio
from infant_cry.research.features import fingerprint
from infant_cry.metric_learning.model import MaskedPooling
from infant_cry.splits.strategies import components


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="artifacts/metric_learning/enes_v1")
    p.add_argument("--per-parent", type=int, default=4, help="0 keeps all eligible segments")
    args = p.parse_args()
    root = ROOT / args.root
    root.mkdir(parents=True, exist_ok=True)
    gates = json.loads((ROOT / "artifacts/expanded/eligibility/decisions.json").read_text())
    if not gates["enes_baby_cries"]["eligible"]:
        raise ValueError("Permission gate")
    source = ROOT / "data/domain_adaptation/enes_permission_v1/enes_supervised_reserved.parquet"
    full = pd.read_parquet(source)
    g = components(full, infant=True)
    if pd.DataFrame({"g": g, "p": full.partition}).groupby("g").p.nunique().max() != 1:
        raise ValueError("Reserved infant/recording/duplicate leakage")
    dev = full[full.partition.isin(["train", "validation"])].sort_values(
        ["recording_id", "sample_id"]
    )
    picks = []
    for _, group in dev.groupby("recording_id", sort=True):
        picks.extend(
            group.iloc[
                np.linspace(
                    0, len(group) - 1, min(args.per_parent or len(group), len(group)), dtype=int
                )
            ].index
        )
    rows = dev.loc[picks].reset_index(drop=True)
    if (root / "manifest.parquet").exists():
        if not pd.read_parquet(root / "manifest.parquet").sample_id.equals(rows.sample_id):
            raise ValueError("Manifest collision")
    else:
        rows.to_parquet(root / "manifest.parquet", index=False)
    write_json(
        root / "protocol.json",
        {
            "source_sha256": checksum(source),
            "selection": f"Per-parent cap {args.per_parent or 'none'}; independent of labels/predictions",
            "task": "enes_context",
            "labels": ["hungry", "discomfort", "isolation"],
            "partitions": rows.groupby("partition").size().to_dict(),
            "infants": rows.groupby("partition").infant_id.nunique().to_dict(),
            "parents": rows.groupby("partition").recording_id.nunique().to_dict(),
            "test_enabled": False,
            "duration_median_seconds": float(rows.duration_seconds.median()),
            "duration_policy": "Natural short segments; deterministic center crop maximum 5s, model-specific official frontend",
            "limitation": "Segments are not five seconds of continuous baby-monitor audio",
        },
    )
    cache = json.loads(
        (ROOT / "artifacts/experiments/enes_ast_frozen_permission_v1/ast_cache.json").read_text()
    )["encoder_fingerprint"]
    if not (root / "original_ast.npy").exists():
        values = []
        for r in rows.itertuples():
            if checksum(ROOT / r.audio_path) != r.sha256:
                raise ValueError("Audio changed")
            key = fingerprint({"file_sha256": r.sha256, "encoder": cache})
            values.append(np.load(ROOT / "data/features/enes" / cache / (key + ".npy")))
        np.save(root / "original_ast.npy", np.stack(values))
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ["wavlm", "emotion2vec"]:
        if (root / (name + "_execution.json")).exists():
            continue
        out = root / name
        out.mkdir(exist_ok=True)
        # Reuse identical pilot cache files without duplicating their disk blocks.
        import os

        pilot = ROOT / "artifacts/metric_learning/enes_v1" / name
        if pilot != out and pilot.exists():
            for existing in pilot.glob("*.npz"):
                target = out / existing.name
                if not target.exists():
                    os.link(existing, target)
        start = time.monotonic()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if name == "wavlm":
            from transformers import WavLMModel, AutoFeatureExtractor

            source = ROOT / "models/pretrained/wavlm-base-plus"
            model = (
                WavLMModel.from_pretrained(source, local_files_only=True)
                .to(device)
                .eval()
                .requires_grad_(False)
            )
            extractor = AutoFeatureExtractor.from_pretrained(source, local_files_only=True)
            pooling = MaskedPooling(model.config.hidden_size, "mean_std").to(device)
            sha = checksum(source / "pytorch_model.bin")
        else:
            from funasr import AutoModel

            source = ROOT / "models/pretrained/emotion2vec-base"
            model = AutoModel(
                model=str(source),
                hub="hf",
                device=device,
                ncpu=2,
                disable_update=True,
                disable_pbar=True,
                trust_remote_code=False,
            )
            model.model.eval().requires_grad_(False)
            sha = checksum(source / "emotion2vec_base.pt")
        for r in tqdm(rows.itertuples(), total=len(rows), desc=name):
            target = out / (r.sha256 + ".npz")
            if target.exists():
                continue
            if checksum(ROOT / r.audio_path) != r.sha256:
                raise ValueError("Audio changed")
            y, sr = load_audio(r.audio_path)
            n = 5 * sr
            begin = max(0, (len(y) - n) // 2)
            y = y[begin : begin + n]
            if len(y) < 400:
                raise ValueError("Insufficient signal for encoder")
            with torch.inference_mode():
                if name == "wavlm":
                    inputs = {
                        k: v.to(device)
                        for k, v in extractor(
                            y, sampling_rate=sr, return_tensors="pt", return_attention_mask=True
                        ).items()
                    }
                    result = model(**inputs, output_hidden_states=True)
                    arrays = {}
                    for layer in [6, 9, 12]:
                        h = result.hidden_states[layer]
                        mask = model._get_feature_vector_attention_mask(
                            h.shape[1], inputs["attention_mask"]
                        )
                        a = pooling(h, mask)[0].float().cpu().numpy()
                        arrays[f"layer{layer}_mean_std"] = a
                        arrays[f"layer{layer}_mean"] = a[:768]
                else:
                    frames = np.asarray(
                        model.generate(input=y, granularity="frame", extract_embedding=True)[0][
                            "feats"
                        ]
                    )
                    arrays = {
                        "mean": frames.mean(0),
                        "mean_std": np.r_[frames.mean(0), frames.std(0)],
                    }
            if not all(np.isfinite(a).all() for a in arrays.values()):
                raise ValueError("Nonfinite features")
            np.savez(target, **arrays)
        for key in np.load(out / (rows.sha256.iloc[0] + ".npz")).files:
            np.save(
                root / (name + "_" + key + ".npy"),
                np.stack([np.load(out / (sha + ".npz"))[key] for sha in rows.sha256]),
            )
        write_json(
            root / (name + "_execution.json"),
            {
                "checkpoint_sha256": sha,
                "manifest_sha256": checksum(root / "manifest.parquet"),
                "seconds": time.monotonic() - start,
                "samples": len(rows),
                "device": device,
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20
                if device == "cuda"
                else 0,
                "crop": "center max 5s, no waveform padding; frame masks valid",
            },
        )
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
