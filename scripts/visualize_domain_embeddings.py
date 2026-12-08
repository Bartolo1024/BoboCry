"""Domain-gap figures and metrics for the original vs BABYCRY-aligned AST encoder.

Uses cached aligned five-class embeddings (train + validation; never test) from
evaluate_alignment.py, plus a fresh sample of unlabeled BABYCRY training-reservation clips.
Writes PNG figures (no identifiers) and metrics.json. Exploratory: UMAP layouts are not evidence
on their own; the metrics are computed in the full 768-d space.
"""

import argparse
import importlib.util
import json
import warnings
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler, normalize  # noqa: E402
from infant_cry.common import ROOT  # noqa: E402

_spec = importlib.util.spec_from_file_location("evalign", ROOT / "scripts/evaluate_alignment.py")
_ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ev)

A = ROOT / "artifacts/representation_alignment"
ENCODERS = {
    "Original AST (AudioSet)": (A / "eval_baseline_v1/original_ast_embeddings.npz", ROOT / "models/pretrained/ast"),
    "BABYCRY-aligned AST": (A / "eval_babycry_house_moco_v1/babycry_house_moco_v1_embeddings.npz",
                            A / "babycry_house_moco_v1/encoder"),
}
SOURCES = {"donateacry": "Donate a Cry (phones, parent labels)", "kaggle_baby_cry": "Kaggle (44.1 kHz, normalized)",
           "infantcry_dbl": "InfantCry-DBL (Dunstan)", "babycry": "BABYCRY (hospital newborns, unlabeled)"}
CLASSES = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
# Validated categorical palette (light surface): fixed slot order.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
SRC_COLOR = dict(zip(SOURCES, SLOTS))
INK, MUTED, BG_POINT = "#191919", "#666666", "#d4d4d4"


def babycry_sample(n, seed=0):
    m = pd.read_parquet(ROOT / "data/processed/babycry_aligned_v1/manifest.parquet")
    rng = np.random.default_rng(seed)
    infants = rng.permutation(m.infant_id.unique())[: n // 2]
    pick = m[m.infant_id.isin(infants)].groupby("infant_id", group_keys=False).apply(
        lambda g: g.sample(min(2, len(g)), random_state=seed))
    return pick.reset_index(drop=True)


def probe(C=0.01):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def metrics(x, src, groups, x_val, x_house):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = np.empty(len(src), dtype=object)
        for tr, te in GroupKFold(5).split(x, src, groups):
            pred[te] = probe().fit(x[tr], src[tr]).predict(x[te])
        source_bacc = balanced_accuracy_score(src, pred)
        # clean vs simulated house: grouped by clip so a clip's two versions never straddle folds
        xh = np.concatenate([x_val, x_house])
        yh = np.r_[np.zeros(len(x_val)), np.ones(len(x_house))]
        gh = np.r_[np.arange(len(x_val)), np.arange(len(x_val))]
        s = np.zeros(len(yh))
        for tr, te in GroupKFold(5).split(xh, yh, gh):
            s[te] = probe().fit(xh[tr], yh[tr]).predict_proba(xh[te])[:, 1]
        house_auc = roc_auc_score(yh, s)
    a, b = normalize(x_val), normalize(x_house)
    retrieval = float((np.argmax(b @ a.T, axis=1) == np.arange(len(b))).mean())
    return {"source_balanced_accuracy_4way": float(source_bacc), "chance": 0.25,
            "clean_vs_house_auc": float(house_auc),
            "house_to_clean_same_clip_retrieval": retrieval}


def scatter(ax, xy, mask, color, size=5, alpha=0.7, label=None, z=2):
    ax.scatter(xy[mask, 0], xy[mask, 1], s=size, c=color, alpha=alpha, linewidths=0, label=label, zorder=z,
               rasterized=True)


def style(ax, title):
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--babycry", type=int, default=1200)
    p.add_argument("--cache", default="artifacts/report_embeddings_v1")
    p.add_argument("--figures", default="docs/figures")
    a = p.parse_args()
    import umap

    cache, figs = ROOT / a.cache, ROOT / a.figures
    cache.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / "data/splits/aligned_five_class_v1.parquet")
    df = df[df.partition.isin(["train", "validation"])].reset_index(drop=True)
    val = (df.partition == "validation").values
    bc = babycry_sample(a.babycry)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out, layouts = {"n": {"labeled": len(df), "validation": int(val.sum()), "babycry": len(bc)}}, {}
    for name, (npz, enc) in ENCODERS.items():
        z = np.load(npz, allow_pickle=True)
        assert (z["sample_id"] == df.sample_id.values).all()
        bc_cache = cache / f"babycry_{enc.name}_{len(bc)}.npy"
        if bc_cache.exists():
            xb = np.load(bc_cache)
        else:
            xb = _ev.embed(enc, [sf.read(p_, dtype="float32")[0] for p_ in bc.audio_path], device)
            np.save(bc_cache, xb)
        x = np.concatenate([z["clean"], xb])
        src = np.r_[df.dataset_name.values, np.full(len(bc), "babycry")]
        groups = np.r_[df.family.astype(str).values, bc.infant_id.astype(str).values]
        out[name] = metrics(x, src, groups, z["clean"][val], z["house0"])
        allx = np.concatenate([x, z["house0"]])
        red = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(allx))
        layouts[name] = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(red)
        print(name, json.dumps(out[name]))
    (cache / "metrics.json").write_text(json.dumps(out, indent=1))

    n_lab, n_bc = len(df), len(bc)
    lab = np.r_[np.ones(n_lab, bool), np.zeros(n_bc + int(val.sum()), bool)]
    is_bc = np.r_[np.zeros(n_lab, bool), np.ones(n_bc, bool), np.zeros(int(val.sum()), bool)]
    src_all = np.r_[df.dataset_name.values, np.full(n_bc, "babycry"), np.full(int(val.sum()), "house")]
    cls_all = np.r_[df.normalized_label.values, np.full(n_bc + int(val.sum()), "")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})

    # Figure 1: sources
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, (name, xy) in zip(axes, layouts.items()):
        for s_ in ["babycry", "donateacry", "infantcry_dbl", "kaggle_baby_cry"]:
            scatter(ax, xy, (src_all == s_), SRC_COLOR[s_], size=4 if s_ == "babycry" else 6,
                    alpha=0.45 if s_ == "babycry" else 0.75, label=SOURCES[s_])
        m = out[name]
        style(ax, f"{name}\nsource predictable: balanced acc. {m['source_balanced_accuracy_4way']:.2f} (chance 0.25)")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=4, frameon=False, markerscale=3, fontsize=9.5)
    fig.suptitle("Each dataset forms its own region: the model sees 4 recording domains, none of them a home",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(figs / "embeddings_sources.png", dpi=150)
    plt.close(fig)

    # Figure 2: classes within labeled sources (aligned encoder)
    name = "BABYCRY-aligned AST"
    xy = layouts[name]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, keep, title in [(axes[0], ["infantcry_dbl"], "InfantCry-DBL (Dunstan categories): classes partly separate"),
                            (axes[1], ["donateacry", "kaggle_baby_cry"],
                             "Donate a Cry + Kaggle (parent labels): classes overlap")]:
        scatter(ax, xy, ~np.isin(src_all, keep) & (src_all != "house"), BG_POINT, size=3, alpha=0.5, z=1)
        for c, col in zip(CLASSES, SLOTS):
            scatter(ax, xy, lab & np.isin(src_all, keep) & (cls_all == c), col, size=9, alpha=0.85, label=c, z=3)
        style(ax, title)
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=5, frameon=False, markerscale=2.5, fontsize=10)
    fig.suptitle(f"{name}: labeled points coloured by class (grey = other datasets)", x=0.01, ha="left",
                 fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(figs / "embeddings_classes.png", dpi=150)
    plt.close(fig)

    # Figure 3: clean validation vs the same clips in a simulated house
    vidx = np.where(lab)[0][val]
    hidx = np.arange(n_lab + n_bc, n_lab + n_bc + int(val.sum()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, (name, xy) in zip(axes, layouts.items()):
        scatter(ax, xy, is_bc | (lab & ~np.isin(np.arange(len(xy)), vidx)), BG_POINT, size=3, alpha=0.4, z=1)
        for i, j in zip(vidx, hidx):
            ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color="#9c9c9c", lw=0.4, alpha=0.5, zorder=2)
        mk = np.zeros(len(xy), bool)
        scatter(ax, xy, np.isin(np.arange(len(xy)), vidx) | mk, SLOTS[0], size=10, alpha=0.85,
                label="validation clip, clean", z=3)
        scatter(ax, xy, np.isin(np.arange(len(xy)), hidx), SLOTS[1], size=10, alpha=0.85,
                label="same clip, simulated house (reverb, noise, mic)", z=4)
        m = out[name]
        style(ax, f"{name}\nclean vs house separable: AUC {m['clean_vs_house_auc']:.2f} · "
                  f"same clip found: {m['house_to_clean_same_clip_retrieval']:.0%}")
    h, lbl = axes[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="lower center", ncol=2, frameon=False, markerscale=2.5, fontsize=10)
    fig.suptitle("Domain shift: a room and microphone move a cry away from where it was learned; alignment keeps it closer",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(figs / "embeddings_house_shift.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
