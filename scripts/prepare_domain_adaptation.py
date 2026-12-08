"""Prepare additive manifests and reserve evaluation groups before adaptation.

Does not modify the original manifests, split or raw annotations. New source
labels remain separate tasks. OSF version/license verification is outstanding.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import pandas as pd
import numpy as np

from infant_cry.common import ROOT, checksum
from infant_cry.preprocessing.audio import load_audio


def pcm_hash(path):
    y, _ = load_audio(path)
    return hashlib.sha256(y.astype("<f4").tobytes()).hexdigest()


def strict_partitions(frame, seed=42):
    if frame.infant_id.isna().any():
        raise ValueError("Strict splitting requires source infant identifiers for every row")
    ids = sorted(frame.infant_id.unique())
    if len(ids) < 6:
        raise ValueError("Too few infants to reserve three partitions")
    np.random.default_rng(seed).shuffle(ids)
    n = max(1, round(len(ids) * 0.15))
    mapping = {x: "test" for x in ids[:n]}
    mapping.update({x: "validation" for x in ids[n : 2 * n]})
    mapping.update({x: "train" for x in ids[2 * n :]})
    out = frame.copy()
    out["partition"] = out.infant_id.map(mapping)
    # Reject exact copies spanning reserved partitions, without choosing a label.
    conflict = out.groupby("duplicate_group_id").partition.nunique()
    out = out[~out.duplicate_group_id.isin(conflict[conflict > 1].index)].copy()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "data/domain_adaptation/v1")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    old = pd.read_parquet(ROOT / "data/manifests/unified.parquet")
    pinned_path = ROOT / "data/splits/controlled_ast_20261203.parquet"
    pinned_hash = checksum(pinned_path)
    report = {
        "old_split_sha256": pinned_hash,
        "sources": {},
        "warnings": [
            "Context annotations and DBL vocalization labels are different targets.",
            "Enes archive version and OSF license remain unverified; supervised training gated.",
            "DBL clip IDs are not verified infant identities.",
            "Near-duplicate/trimmed overlap remains unverified; DBL evaluation is prohibited after CryCeleb adaptation.",
            "Enes infant grouping follows source baby metadata; no cross-dataset identity claims.",
        ],
    }
    frames = []
    for ds in ("enes_baby_cries", "infantcry_dbl"):
        frame = pd.read_json(ROOT / f"data/manifests/local_imports/{ds}.jsonl", lines=True)
        frame = frame[frame.header_valid].copy()
        if ds == "enes_baby_cries":
            meta = pd.read_csv(
                ROOT / "data/raw/enes_baby_cries/expanded/data/dataset_44605_short.csv"
            )
            frame = frame.merge(meta, left_on="filename", right_on="file", validate="one_to_one")
            frame["original_label"] = frame.cause_parents_engl
            frame["normalized_label"] = frame.cause_parents_engl.map(
                {
                    "hunger": "hungry",
                    "discomfort": "discomfort",
                    "loneliness": "isolation",
                    "pain": "pain",
                    "other": "other",
                    "DK": "unknown",
                }
            )
            frame["task_type"] = "context_cry_classification"
            frame["infant_id"] = "enes_baby_cries:" + frame.baby.astype(str)
            frame["recording_id"] = "enes_baby_cries:" + frame.file_seq_S.astype(str)
            frame["annotation_agreement"] = frame.cause_parents_engl.eq(frame.cause_stop_engl)
            frame["identity_evidence"] = (
                "Original CSV baby field; source-defined anonymous longitudinal identity"
            )
            frame["annotation_evidence"] = (
                "Separate parent context and stopping-action labels preserved"
            )
        else:
            frame["normalized_label"] = frame.original_label
            frame["task_type"] = "dbl_vocalization"
            frame["infant_id"] = None
            frame["recording_id"] = ds + ":" + frame.filename
            frame["annotation_agreement"] = False
            frame["identity_evidence"] = "No verified infant mapping; clip_id is insufficient"
            frame["annotation_evidence"] = "Folder DBL label; not a verified cause"
            frame["original_metadata_candidates"] = frame.original_metadata_candidates.map(
                json.dumps
            )
        frame["source_session_id"] = frame.recording_id
        frame["sample_id"] = [
            ds + ":" + hashlib.sha256(x.encode()).hexdigest()[:24] for x in frame.path
        ]
        print(f"{ds}: decoding {len(frame)} files for exact PCM checks", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            frame["duplicate_group_id"] = list(pool.map(pcm_hash, frame.audio_path))
        frame["official_split"] = None
        frame["training_eligible"] = False
        frame["dataset_version"] = json.loads(
            (ROOT / f"data/raw/{ds}/import_receipt.json").read_text()
        )["archive_sha256"]
        report["sources"][ds] = {
            "rows": len(frame),
            "classes_before_dedup": frame.normalized_label.value_counts().to_dict(),
            "classes_after_exact_dedup": frame.drop_duplicates("duplicate_group_id")
            .normalized_label.value_counts()
            .to_dict(),
            "source_infants": int(frame.infant_id.nunique()),
        }
        frames.append(frame)
    new = pd.concat(frames, ignore_index=True)
    new.to_parquet(a.output / "new_sources.parquet", index=False)
    # Additive unified manifest: existing task rows retained unchanged.
    pd.concat([old, new], ignore_index=True).to_parquet(
        a.output / "unified_expanded.parquet", index=False
    )
    # Reserve future Enes evaluation before any learning; no changes to existing test.
    enes = new[
        (new.dataset_name == "enes_baby_cries")
        & new.annotation_agreement
        & new.normalized_label.isin(["hungry", "discomfort", "isolation"])
        & (new.duration_seconds >= 0.5)
    ].copy()
    counts = enes.groupby("duplicate_group_id").normalized_label.nunique()
    enes = enes[~enes.duplicate_group_id.isin(counts[counts > 1].index)]
    enes = enes.drop_duplicates("duplicate_group_id")
    reserved = strict_partitions(enes)
    reserved.to_parquet(a.output / "enes_strict_reserved.parquet", index=False)
    adapter = reserved.copy()
    adapter["annotation_taxonomy"] = adapter.task_type
    adapter["task_type"] = "cry_reason_classification"
    adapter.to_parquet(a.output / "enes_context_training_adapter.parquet", index=False)
    report["enes_reserved"] = {
        k: {
            "n": len(g),
            "infants": int(g.infant_id.nunique()),
            "classes": g.normalized_label.value_counts().to_dict(),
        }
        for k, g in reserved.groupby("partition")
    }
    # Cross-source exact overlap (source file and standard 16 kHz decoded PCM).
    unique = pd.concat(
        [old.drop_duplicates(["dataset_name", "audio_path"]), new], ignore_index=True
    )
    overlap = []
    names = sorted(unique.dataset_name.unique())
    for i, ds in enumerate(names):
        for other in names[i + 1 :]:
            left, right = unique[unique.dataset_name == ds], unique[unique.dataset_name == other]
            overlap.append(
                {
                    "a": ds,
                    "b": other,
                    "file_hash_groups": len(set(left.sha256) & set(right.sha256)),
                    "pcm_hash_groups": len(
                        set(left.duplicate_group_id) & set(right.duplicate_group_id)
                    ),
                    "near_duplicate_groups": None,
                }
            )
    report["overlap"] = overlap
    cry = old[
        (old.dataset_name == "cryceleb2023") & (old.task_type == "representation_learning")
    ].copy()
    metadata_path = next((ROOT / "data/raw/cryceleb2023").rglob("metadata.csv"))
    metadata = pd.read_csv(metadata_path, dtype=str)
    cry["file_id"] = cry.audio_path.map(lambda value: Path(value).stem)
    linked = cry.merge(metadata[["file_id", "baby_id"]], on="file_id", validate="one_to_one")
    if len(linked) != len(cry) or not linked.infant_id.eq("cryceleb2023:" + linked.baby_id).all():
        raise ValueError("CryCeleb identity mapping differs from original metadata")
    report["cryceleb_identity_check"] = {
        "matched_rows": len(linked),
        "source_infants": int(metadata.baby_id.nunique()),
        "metadata_sha256": checksum(metadata_path),
    }
    official_eval = cry[cry.official_split.isin(["test", "validation"])]
    candidates = cry[(cry.official_split == "train") & cry.infant_id.notna()].copy()
    candidates = candidates[~candidates.infant_id.isin(official_eval.infant_id.dropna())]
    # Exclude all existing non-CryCeleb sources and all DBL copies conservatively.
    protect = pd.concat([old[old.dataset_name != "cryceleb2023"], new, official_eval])
    candidates = candidates[~candidates.duplicate_group_id.isin(protect.duplicate_group_id)]
    candidates = candidates[~candidates.sha256.isin(protect.sha256)]
    candidates = candidates.drop_duplicates("duplicate_group_id").sort_values("sample_id")
    candidates = candidates.sample(frac=1, random_state=42)
    candidates["partition"] = "adaptation_train"
    candidates.to_parquet(a.output / "cryceleb_eligible.parquet", index=False)
    for n in (1000, 5000):
        candidates.head(n).to_parquet(a.output / f"cryceleb_{n}.parquet", index=False)
    report["cryceleb"] = {
        "available": len(cry),
        "eligible": len(candidates),
        "eligible_infants": int(candidates.infant_id.nunique()),
        "excluded": len(cry) - len(candidates),
        "pilot": min(1000, len(candidates)),
        "scope": "Official train only, no heldout CryCeleb infants; exact overlap excluded. DBL evaluation disallowed.",
    }
    assert checksum(pinned_path) == pinned_hash
    report["manifest_hashes"] = {p.name: checksum(p) for p in a.output.glob("*.parquet")}
    (a.output / "report.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps({k: v for k, v in report.items() if k not in ("overlap", "warnings")}, indent=2)
    )


if __name__ == "__main__":
    main()
