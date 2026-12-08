"""Final five-class probe: frozen encoder + balanced logistic regression, house-augmented training.

Training rows: clean + K simulated-house copies (training simulator from the alignment config,
seeds disjoint from evaluation). C is chosen by family-grouped CV on training rows only.
Validation embeddings (clean + 3 fixed evaluation houses) come from evaluate_alignment.py.
Exports plain NumPy weights (no pickle). Test rows are never read.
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
from sklearn.metrics import f1_score, log_loss, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from infant_cry.common import ROOT, write_json

LABELS = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
C_GRID = [0.003, 0.01, 0.03, 0.1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=4000))


def scores(y, prob, src):
    pred = prob.argmax(1)
    out = {}
    for s in ["all", *sorted(set(src))]:
        m = np.ones(len(y), bool) if s == "all" else src == s
        rec = recall_score(y[m], pred[m], labels=range(5), average=None, zero_division=0)
        out[s] = {"n": int(m.sum()),
                  "macro_f1": float(f1_score(y[m], pred[m], labels=range(5), average="macro", zero_division=0)),
                  **{f"acc_{label}": float(r) for label, r in zip(LABELS, rec)}}
    out["all"]["nll"] = float(log_loss(y, np.clip(prob, 1e-7, 1), labels=range(5)))
    return out


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--encoder", required=True)
    pa.add_argument("--val-embeddings", required=True, help="npz from evaluate_alignment.py")
    pa.add_argument("--copies", type=int, default=4, help="0 = clean training only")
    pa.add_argument("--alignment-config", default="configs/representation_alignment/babycry_house_moco_v1.yaml")
    pa.add_argument("--split", default="data/splits/aligned_five_class_v1.parquet")
    pa.add_argument("--output", required=True)
    a = pa.parse_args()
    out = ROOT / a.output
    if (out / "results.json").exists():
        raise SystemExit(f"{out} already has results")
    out.mkdir(parents=True, exist_ok=True)
    ssl = _load("ssl", "scripts/align_babycry_ssl.py")
    ev = _load("ev", "scripts/evaluate_alignment.py")
    house_cfg = yaml.safe_load((ROOT / a.alignment_config).read_text())
    house_cfg = {k: house_cfg[k] for k in ("eq_probability", "bandwidth_probability", "shift_seconds", "home")}

    df = pd.read_parquet(ROOT / a.split)
    df = df[df.partition.isin(["train", "validation"])].reset_index(drop=True)
    y = df.normalized_label.map({label: i for i, label in enumerate(LABELS)}).values
    train = (df.partition == "train").values
    val = ~train
    z = np.load(ROOT / a.val_embeddings, allow_pickle=True)
    if not (z["sample_id"] == df.sample_id.values).all():
        raise ValueError("Embedding row order mismatch")
    x_clean = z["clean"]

    cache = out / "train_house_embeddings.npz"
    tr_idx = np.where(train)[0]
    copies = []
    if a.copies:
        if cache.exists():
            copies = [np.load(cache)[f"copy{k}"] for k in range(a.copies)]
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            waves = [sf.read(df.audio_path.iat[i], dtype="float32")[0] for i in tr_idx]
            for k in range(a.copies):
                rng = np.random.default_rng(50_000 + k)  # disjoint from evaluation seeds 1000-1002
                copies.append(ev.embed(ROOT / a.encoder, [ssl.house(w, rng, house_cfg) for w in waves], device))
            np.savez(cache, **{f"copy{k}": c for k, c in enumerate(copies)})
    x_tr = np.vstack([x_clean[tr_idx], *copies])
    y_tr = np.tile(y[tr_idx], 1 + len(copies))
    g_tr = np.tile(df.family.values[tr_idx], 1 + len(copies))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = {}
        for c in C_GRID:
            f = []
            for i, j in StratifiedGroupKFold(4, shuffle=True, random_state=7).split(x_tr, y_tr, g_tr):
                f.append(f1_score(y_tr[j], model(c).fit(x_tr[i], y_tr[i]).predict(x_tr[j]),
                                  average="macro"))
            cv[c] = float(np.mean(f))
        best = max(cv, key=cv.get)
        clf = model(best).fit(x_tr, y_tr)
    src = df.dataset_name.values[val]
    results = {"C_cv": cv, "C": best, "copies": a.copies, "encoder": a.encoder,
               "clean": scores(y[val], clf.predict_proba(x_clean[val]), src)}
    for h in range(3):
        results[f"house{h}"] = scores(y[val], clf.predict_proba(z[f"house{h}"]), src)
    sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    np.savez(out / "probe_weights.npz", labels=np.array(LABELS), mean=sc.mean_, scale=sc.scale_,
             coef=lr.coef_, intercept=lr.intercept_)
    write_json(out / "results.json", results)
    house = np.mean([results[f"house{h}"]["all"]["macro_f1"] for h in range(3)])
    house_dbl = np.mean([results[f"house{h}"]["infantcry_dbl"]["macro_f1"] for h in range(3)])
    print(f"C={best} clean_all={results['clean']['all']['macro_f1']:.3f} "
          f"clean_dbl={results['clean']['infantcry_dbl']['macro_f1']:.3f} "
          f"clean_dac={results['clean']['donateacry']['macro_f1']:.3f} "
          f"house_all={house:.3f} house_dbl={house_dbl:.3f}")


if __name__ == "__main__":
    main()
