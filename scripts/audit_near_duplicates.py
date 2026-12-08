"""Bounded full-recording near-duplicate search; not a subsequence-completeness claim."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from infant_cry.common import ROOT, jsonl, write_json
from infant_cry.preprocessing.audio import load_audio


def descriptor(row):
    y, sr = load_audio(row["path"], 4000)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (0, max(0, 256 - len(y)))), 256)[
        ::128
    ]
    power = np.abs(np.fft.rfft(frames * np.hanning(256), axis=1)) ** 2
    bands = np.array([v.mean() for v in np.array_split(power.mean(0), 32)])
    spectrum = np.log1p(bands / max(float(bands.mean()), 1e-12))
    env = np.array([np.sqrt(np.mean(v * v)) if len(v) else 0 for v in np.array_split(y, 32)])
    env = env / max(float(env.mean()), 1e-12)
    features = np.r_[spectrum, env]
    return features / max(float(np.linalg.norm(features)), 1e-12)


def safe_descriptor(row):
    try:
        return descriptor(row), None
    except (ValueError, RuntimeError) as error:
        return None, {
            "path": row["path"],
            "dataset": row["dataset"],
            "error": type(error).__name__,
            "message": str(error),
        }


def confirm(a, b):
    x, sr = load_audio(a, 8000)
    y, _ = load_audio(b, 8000)
    n = min(len(x), len(y))
    x = x[:n] - x[:n].mean()
    y = y[:n] - y[:n].mean()
    if np.sqrt(np.mean(x * x)) < 1e-5 or np.sqrt(np.mean(y * y)) < 1e-5:
        return None
    c = correlate(x, y, method="fft")
    lags = correlation_lags(n, n)
    mask = np.abs(lags) <= 800
    lag = int(lags[mask][np.argmax(np.abs(c[mask]))])
    if lag > 0:
        x, y = x[lag:], y[:-lag]
    elif lag < 0:
        x, y = x[:lag], y[-lag:]
    score = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
    return (
        {
            "absolute_correlation": abs(score),
            "signed_correlation": score,
            "offset_seconds": lag / sr,
        }
        if abs(score) >= 0.995
        else None
    )


def main():
    out = ROOT / "artifacts/data_centric/v1/provenance"
    rows = pd.DataFrame(jsonl(ROOT / "data/manifests/audio.jsonl"))
    rows = rows[rows.valid].drop_duplicates(["dataset", "pcm_sha256"]).reset_index(drop=True)
    path = out / "near_fingerprints.npy"
    if path.exists():
        raise RuntimeError("Refusing to overwrite near-duplicate audit")
    with ThreadPoolExecutor(max_workers=4) as pool:
        decoded = list(
            tqdm(
                pool.map(safe_descriptor, rows.to_dict("records")),
                total=len(rows),
                desc="Audit fingerprints",
            )
        )
    errors = [error for _, error in decoded if error is not None]
    write_json(out / "near_decode_failures.json", errors)
    keep = [i for i, (vector, _) in enumerate(decoded) if vector is not None]
    features = np.stack([decoded[i][0] for i in keep])
    rows = rows.iloc[keep].reset_index(drop=True)
    np.save(path, features)
    rows[["path", "dataset", "sha256", "pcm_sha256", "duration"]].to_parquet(
        out / "near_fingerprint_index.parquet", index=False
    )
    datasets = list(json.loads((ROOT / "configs/datasets.yaml").read_text())["datasets"])
    matrix = pd.DataFrame(np.nan, index=datasets, columns=datasets)
    scope = []
    matches = []
    with threadpool_limits(limits=2):
        for a, b in combinations(datasets, 2):
            ia = np.flatnonzero(rows.dataset.eq(a))
            ib = np.flatnonzero(rows.dataset.eq(b))
            if not len(ia) or not len(ib):
                continue
            proposed = set()
            for query, index in [(ia, ib), (ib, ia)]:
                nn = NearestNeighbors(
                    n_neighbors=min(3, len(index)), metric="cosine", n_jobs=2
                ).fit(features[index])
                distances, neighbors = nn.kneighbors(features[query])
                for i, ds, js in zip(query, distances, neighbors):
                    for d, j in zip(ds, index[js]):
                        x, y = rows.iloc[i], rows.iloc[j]
                        if (
                            d <= 0.05
                            and x.pcm_sha256 != y.pcm_sha256
                            and abs(x.duration - y.duration) <= 0.05 * max(x.duration, y.duration)
                        ):
                            proposed.add(tuple(sorted((int(i), int(j)))))
            selected = sorted(proposed)[:10000]
            found = 0
            for i, j in selected:
                try:
                    match = confirm(rows.iloc[i].path, rows.iloc[j].path)
                except (ValueError, RuntimeError):
                    match = None
                if match:
                    matches.append(
                        {"a": rows.iloc[i].to_dict(), "b": rows.iloc[j].to_dict(), **match}
                    )
                    found += 1
            matrix.loc[a, b] = matrix.loc[b, a] = found
            scope.append(
                {
                    "a": a,
                    "b": b,
                    "proposals": len(proposed),
                    "verified_candidates": len(selected),
                    "near_matches": found,
                    "truncated": len(proposed) > len(selected),
                }
            )
    matrix.to_csv(out / "near_overlap_candidates.csv")
    with (out / "near_matches.jsonl").open("x") as f:
        for r in matches:
            f.write(json.dumps(r, default=str) + "\n")
    write_json(
        out / "near_method.json",
        {
            "scope": scope,
            "inventory_entries": len(rows),
            "decoding_failures": len(errors),
            "neighbor_candidates_per_direction": 3,
            "fingerprint_cosine_distance_max": 0.05,
            "duration_relative_difference_max": 0.05,
            "confirmation_abs_correlation_min": 0.995,
            "max_shift_seconds": 0.1,
            "max_pairs_per_dataset_pair": 10000,
            "limitations": [
                "Full-recording duration-matched candidate search only; cropped/subsequence overlaps can be missed.",
                "No near match is not proof of independence.",
                "No labels or model predictions used to propose corrections.",
                "Raw test audio, if present, used solely for duplication audit; never benchmarked.",
            ],
        },
    )
    print(scope)


if __name__ == "__main__":
    main()
