"""Frozen-embedding checks on the aligned five-class split (train/validation only).

Reports: source predictability, per-source validation metrics for different training-source
mixes, and a shuffled-label null. Test rows are never read.
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import ASTModel, AutoFeatureExtractor, WavLMModel
from infant_cry.common import ROOT, write_json
from infant_cry.metric_learning.model import MaskedPooling

LABELS = ["hungry", "belly_pain", "burping", "discomfort", "tired"]


def embed(paths, device):
    waves = [sf.read(p, dtype="float32")[0] for p in paths]
    out = {}
    path = ROOT / "models/pretrained/ast"
    model = ASTModel.from_pretrained(path, local_files_only=True).to(device).eval()
    ex = AutoFeatureExtractor.from_pretrained(path, local_files_only=True)
    vals = []
    for y in tqdm(waves, desc="ast"):
        x = ex(y, sampling_rate=16000, return_tensors="pt")["input_values"].to(device)
        with torch.inference_mode():
            vals.append(model(input_values=x).pooler_output[0].float().cpu().numpy())
    out["original_ast"] = np.stack(vals)
    del model
    path = ROOT / "models/pretrained/wavlm-base-plus"
    model = WavLMModel.from_pretrained(path, local_files_only=True).to(device).eval()
    ex = AutoFeatureExtractor.from_pretrained(path, local_files_only=True)
    pool = MaskedPooling(model.config.hidden_size, "mean_std").to(device)
    vals = []
    for y in tqdm(waves, desc="wavlm"):
        i = ex(y, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        i = {k: v.to(device) for k, v in i.items()}
        with torch.inference_mode():
            h = model(**i, output_hidden_states=True).hidden_states[9]
            m = model._get_feature_vector_attention_mask(h.shape[1], i["attention_mask"])
            vals.append(pool(h, m)[0].float().cpu().numpy())
    out["wavlm_l9_mean_std"] = np.stack(vals)
    out["ast+wavlm9"] = np.hstack([out["original_ast"], out["wavlm_l9_mean_std"]])
    return out


def clf(c=0.01):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
    )


def scores(y, pred):
    rec = recall_score(y, pred, labels=range(5), average=None, zero_division=0)
    return {
        "n": int(len(y)),
        "macro_f1": float(f1_score(y, pred, labels=range(5), average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(set(y)) > 1 else None,
        **{f"recall_{label}": float(r) for label, r in zip(LABELS, rec)},
    }


def fit_eval(x, y, train, val, sources):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = clf().fit(x[train], y[train]).predict(x[val])
    res = {"all": scores(y[val], pred)}
    for s in np.unique(sources[val]):
        m = sources[val] == s
        res[s] = scores(y[val][m], pred[m])
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="data/splits/aligned_five_class_v1.parquet")
    p.add_argument("--output", default="artifacts/aligned_five_class_v1/frozen_checks")
    a = p.parse_args()
    out = ROOT / a.output
    if (out / "results.json").exists():
        raise SystemExit(f"{out} already has results")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / a.split)
    df = df[df.partition.isin(["train", "validation"])].reset_index(drop=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache = out / "embeddings.npz"
    if cache.exists() and (np.load(cache, allow_pickle=True)["sample_id"] == df.sample_id.values).all():
        z = np.load(cache, allow_pickle=True)
        reps = {k: z[k] for k in z.files if k != "sample_id"}
    else:
        reps = embed(df.audio_path.tolist(), device)
        np.savez(cache, sample_id=df.sample_id.values, **reps)
    y = df.normalized_label.map({label: i for i, label in enumerate(LABELS)}).values
    src = df.dataset_name.values
    fam = df.family.values
    train = (df.partition == "train").values
    val = ~train
    results = {"probe_auc": {}, "mixes": {}, "shuffled_null": {}}

    for name, x in reps.items():
        for target_name, target in {
            "is_dbl": src == "infantcry_dbl",
            "is_kaggle_44k": (df.source_sample_rate == 44100).values & (src == "kaggle_baby_cry"),
        }.items():
            s = np.zeros(len(y))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for tr, te in GroupKFold(5).split(x, target, fam):
                    s[te] = clf().fit(x[tr], target[tr]).predict_proba(x[te])[:, 1]
            results["probe_auc"][f"{name}:{target_name}"] = float(roc_auc_score(target, s))

    dac = np.isin(src, ["donateacry", "kaggle_baby_cry"])
    mixes = {
        "all_sources": train,
        "dbl_only": train & (src == "infantcry_dbl"),
        "donateacry_kaggle_only": train & dac,
    }
    for name, x in reps.items():
        results["mixes"][name] = {m: fit_eval(x, y, t, val, src) for m, t in mixes.items()}

    x = reps["ast+wavlm9"]
    shuffled = []
    for i in range(10):
        rng = np.random.default_rng(i)
        y2 = y.copy()
        y2[train] = rng.permutation(y[train])
        shuffled.append((y2, train))
    null = Parallel(n_jobs=10)(delayed(fit_eval)(x, y2, t, val, src) for y2, t in shuffled)
    for key in ("all", "donateacry", "infantcry_dbl"):
        f = [r[key]["macro_f1"] for r in null]
        results["shuffled_null"][key] = {"mean": float(np.mean(f)), "max": float(np.max(f))}
    write_json(out / "results.json", results)

    print("probe AUC", {k: round(v, 3) for k, v in results["probe_auc"].items()})
    rows = []
    for name, mx in results["mixes"].items():
        for mix, r in mx.items():
            for s, v in r.items():
                rows.append({"rep": name, "train": mix, "eval": s, **v})
    t = pd.DataFrame(rows)
    cols = ["macro_f1", "balanced_accuracy"] + [f"recall_{label}" for label in LABELS]
    print(t.set_index(["rep", "train", "eval"])[cols].round(3).to_string())
    print("shuffled-label null", results["shuffled_null"])


if __name__ == "__main__":
    main()
