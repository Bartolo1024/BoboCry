"""Export the selected aligned reason model as a local deployment bundle with temperature scaling.

The temperature is fitted on validation logits (clean + 3 evaluation houses), as the existing
trainer does; reported calibration after fitting is therefore apparent, not held-out.
"""

import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from infant_cry.common import ROOT, checksum, write_json

LABELS = ["hungry", "belly_pain", "burping", "discomfort", "tired"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", default="artifacts/representation_alignment/babycry_house_moco_v1/encoder")
    p.add_argument("--probe", default="artifacts/representation_alignment/final_probe_babycry_house_moco_v1_copies4")
    p.add_argument("--embeddings", default="artifacts/representation_alignment/eval_babycry_house_moco_v1/babycry_house_moco_v1_embeddings.npz")
    p.add_argument("--split", default="data/splits/aligned_five_class_v1.parquet")
    p.add_argument("--output", default="models/deploy/reason_aligned_v1")
    a = p.parse_args()
    out = ROOT / a.output
    if (out / "metadata.json").exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True, exist_ok=True)
    w = dict(np.load(ROOT / a.probe / "probe_weights.npz", allow_pickle=False))
    if list(w.pop("labels")) != LABELS:
        raise ValueError("Label order mismatch")
    df = pd.read_parquet(ROOT / a.split)
    df = df[df.partition.isin(["train", "validation"])].reset_index(drop=True)
    val = (df.partition == "validation").values
    y = df.normalized_label[val].map({k: i for i, k in enumerate(LABELS)}).values
    z = np.load(ROOT / a.embeddings, allow_pickle=True)
    xs = [z["clean"][val]] + [z[f"house{h}"] for h in range(3)]

    def logits(x):
        return ((x - w["mean"]) / w["scale"]) @ w["coef"].T + w["intercept"]

    L = np.vstack([logits(x) for x in xs])
    Y = np.tile(y, len(xs))

    def nll(t):
        return float(-log_softmax(L / t, axis=1)[np.arange(len(Y)), Y].mean())

    fit = minimize_scalar(nll, bounds=(0.05, 20), method="bounded")
    np.savez(out / "linear.npz", **w)
    meta = {
        "kind": "aligned_frozen_linear",
        "version": checksum(out / "linear.npz")[:16],
        "labels": LABELS,
        "encoder": a.encoder,
        "encoder_weights_sha256": checksum(ROOT / a.encoder / "model.safetensors"),
        "preprocessing": "infant_cry.preprocessing.alignment.align (8 kHz band-limit, "
        "loudest 2 s, RMS -20 dBFS)",
        "temperature": float(fit.x),
        "nll_before": nll(1.0),
        "nll_after_apparent": nll(float(fit.x)),
        "calibrated": True,
        "calibration_note": "Temperature fitted on validation (clean + simulated houses); apparent.",
        "annotation_type": "DBL Dunstan categories mapped to reasons + parent-suspected reasons; "
        "not confirmed causes",
        "validation_macro_f1": json.loads((ROOT / a.probe / "results.json").read_text())["clean"]["all"]["macro_f1"],
    }
    write_json(out / "metadata.json", meta)
    print(json.dumps({k: meta[k] for k in ("version", "temperature", "nll_before", "nll_after_apparent")}))


if __name__ == "__main__":
    main()
