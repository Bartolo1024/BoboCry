"""Compare frozen encoders on the aligned five-class split: clean, simulated-house, and per source.

Train partition fits a balanced logistic probe; validation is scored clean and under three
fixed-seed simulated houses (unseen during probe fitting). Source predictability is the
alignment metric (lower AUC = less source-specific). Test rows are never read.
"""

import argparse
import importlib.util
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import ASTModel, AutoFeatureExtractor
from infant_cry.common import ROOT, write_json

LABELS = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
_spec = importlib.util.spec_from_file_location("ssl", ROOT / "scripts/align_babycry_ssl.py")
_ssl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ssl)

# Fixed evaluation houses: stronger than nothing, drawn from the same simulator family.
EVAL_HOUSE = {
    "eq_probability": 1.0, "bandwidth_probability": 0.7, "shift_seconds": 0.0,
    "home": {"reverb_probability": 1.0, "reverb_seconds_min": 0.2, "reverb_seconds_max": 0.6,
             "home_noise_probability": 1.0, "snr_db_min": 5, "snr_db_max": 15,
             "home_gain_db_min": -6, "home_gain_db_max": 6},
}


def embed(encoder_path, waves, device):
    model = ASTModel.from_pretrained(encoder_path, local_files_only=True).to(device).eval()
    ex = AutoFeatureExtractor.from_pretrained(encoder_path, local_files_only=True)
    out = []
    for y in tqdm(waves, desc=str(encoder_path)[-40:]):
        x = ex(y, sampling_rate=16000, return_tensors="pt")["input_values"].to(device)
        with torch.inference_mode():
            out.append(model(input_values=x).pooler_output[0].float().cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.stack(out)


def probe():
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000)
    )


def score(y, p, src):
    res = {}
    for s in ["all", *sorted(set(src))]:
        m = np.ones(len(y), bool) if s == "all" else src == s
        rec = recall_score(y[m], p[m], labels=range(5), average=None, zero_division=0)
        res[s] = {"n": int(m.sum()),
                  "macro_f1": float(f1_score(y[m], p[m], labels=range(5), average="macro", zero_division=0)),
                  **{f"acc_{label}": float(r) for label, r in zip(LABELS, rec)}}
    return res


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--encoders", nargs="+", required=True, help="name=path pairs")
    pa.add_argument("--split", default="data/splits/aligned_five_class_v1.parquet")
    pa.add_argument("--output", required=True)
    a = pa.parse_args()
    out = ROOT / a.output
    if (out / "results.json").exists():
        raise SystemExit(f"{out} already has results")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / a.split)
    df = df[df.partition.isin(["train", "validation"])].reset_index(drop=True)
    y = df.normalized_label.map({label: i for i, label in enumerate(LABELS)}).values
    src = df.dataset_name.values
    train, val = (df.partition == "train").values, (df.partition == "validation").values
    clean = [sf.read(p, dtype="float32")[0] for p in df.audio_path]
    houses = []
    for h in range(3):
        rng = np.random.default_rng(1000 + h)
        houses.append([_ssl.house(clean[i], rng, EVAL_HOUSE) for i in np.where(val)[0]])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {"eval_house": EVAL_HOUSE}
    for pair in a.encoders:
        name, path = pair.split("=", 1)
        path = ROOT / path
        cache = out / f"{name}_embeddings.npz"
        if cache.exists() and (np.load(cache, allow_pickle=True)["sample_id"] == df.sample_id.values).all():
            z = np.load(cache, allow_pickle=True)
            x, xh = z["clean"], [z[f"house{i}"] for i in range(3)]
        else:
            x = embed(path, clean, device)
            xh = [embed(path, w, device) for w in houses]
            np.savez(cache, sample_id=df.sample_id.values, clean=x,
                     **{f"house{i}": v for i, v in enumerate(xh)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = probe().fit(x[train], y[train])
            r = {"clean": score(y[val], clf.predict(x[val]), src[val])}
            for i, v in enumerate(xh):
                r[f"house{i}"] = score(y[val], clf.predict(v), src[val])
            # Leave-one-source-out (Donate a Cry + Kaggle treated as one family of sources).
            dac = np.isin(src, ["donateacry", "kaggle_baby_cry"])
            dbl = src == "infantcry_dbl"
            r["dbl_to_donateacry"] = score(
                y[val & dac], probe().fit(x[train & dbl], y[train & dbl]).predict(x[val & dac]),
                src[val & dac])
            r["donateacry_to_dbl"] = score(
                y[val & dbl], probe().fit(x[train & dac], y[train & dac]).predict(x[val & dbl]),
                src[val & dbl])
            target = dbl.astype(int)
            s = np.zeros(len(y))
            for tr, te in GroupKFold(5).split(x, target, df.family.values):
                s[te] = probe().fit(x[tr], target[tr]).predict_proba(x[te])[:, 1]
            r["source_probe_auc_dbl"] = float(roc_auc_score(target, s))
        results[name] = r
        print(name, yaml.safe_dump({
            "clean_all": round(r["clean"]["all"]["macro_f1"], 3),
            "clean_dbl": round(r["clean"]["infantcry_dbl"]["macro_f1"], 3),
            "clean_donateacry": round(r["clean"]["donateacry"]["macro_f1"], 3),
            "house_all_mean": round(float(np.mean([r[f"house{i}"]["all"]["macro_f1"] for i in range(3)])), 3),
            "house_dbl_mean": round(float(np.mean([r[f"house{i}"]["infantcry_dbl"]["macro_f1"] for i in range(3)])), 3),
            "dbl_to_donateacry": round(r["dbl_to_donateacry"]["all"]["macro_f1"], 3),
            "donateacry_to_dbl": round(r["donateacry_to_dbl"]["all"]["macro_f1"], 3),
            "source_probe_auc_dbl": round(r["source_probe_auc_dbl"], 3),
        }, sort_keys=False))
    write_json(out / "results.json", results)


if __name__ == "__main__":
    main()
