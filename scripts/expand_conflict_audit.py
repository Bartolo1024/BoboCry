"""Expand the 345 target conflicts to all inventory members, including out-of-task labels."""

import json
import hashlib
from pathlib import Path
import pandas as pd
import soundfile as sf
import yaml
from infant_cry.common import ROOT, jsonl, checksum, write_json
from infant_cry.preprocessing.audio import load_audio


def main():
    out = ROOT / "artifacts/data_centric/v1/provenance"
    groups = [json.loads(line) for line in (out / "conflict_groups.jsonl").read_text().splitlines()]
    raw = jsonl(ROOT / "data/manifests/audio.jsonl")
    taxonomy = yaml.safe_load((ROOT / "configs/labels.yaml").read_text())
    annotations = yaml.safe_load((ROOT / "configs/annotation_mapping.yaml").read_text())
    unified = pd.read_parquet(ROOT / "data/manifests/unified.parquet")
    mapping = {
        r["audio_path"]: r
        for r in unified[unified.task_type == "cry_reason_classification"].to_dict("records")
    }
    added = 0
    for group in groups:
        known = {m["audio_path"] for m in group["members"]}
        for original in raw:
            if (
                original.get("pcm_sha256") != group["duplicate_group_id"]
                or original["path"] in known
            ):
                continue
            p = Path(original["path"])
            pcm, sr = sf.read(p, dtype="float32", always_2d=True)
            canonical, _ = load_audio(p)
            row = mapping.get(str(p), {})
            tag = p.stem.rsplit("-", 1)[-1].lower()
            filename = taxonomy["donateacry"].get(tag)
            folder = annotations.get(original["dataset"], {}).get("reasons", {}).get(p.parent.name)
            normalized = row.get("normalized_label", folder or original.get("reason") or "unknown")
            native = hashlib.sha256(
                str((sr, pcm.shape[1])).encode() + pcm.astype("<f4").tobytes()
            ).hexdigest()
            observed = hashlib.sha256(canonical.astype("<f4").tobytes()).hexdigest()
            assert observed == group["duplicate_group_id"] and checksum(p) == original["sha256"]
            group["members"].append(
                {
                    **row,
                    "audio_path": str(p),
                    "dataset_name": original["dataset"],
                    "original_label": original.get("original_label") or p.parent.name,
                    "normalized_label": normalized,
                    "original_metadata": original,
                    "file_sha256_recomputed": checksum(p),
                    "native_pcm_sha256": native,
                    "canonical_pcm_sha256_recomputed": observed,
                    "native_sample_rate": sr,
                    "native_channels": pcm.shape[1],
                    "folder_annotation": p.parent.name,
                    "filename_reason_tag": tag if filename else None,
                    "filename_normalized_reason": filename,
                    "annotation_provenance": original.get("label_evidence"),
                    "scope": "additional full-inventory member outside five-class conflict discovery filter",
                }
            )
            added += 1
        group["native_pcm_identical"] = len({m["native_pcm_sha256"] for m in group["members"]}) == 1
        group["potential_original_dataset"] = (
            "donateacry"
            if any(m["dataset_name"] == "donateacry" for m in group["members"])
            else "unresolved"
        )
        group["reason"] = (
            "Contradictory upstream folder/filename annotations on identical decoded recordings. Dataset-specific parsing preserves the configured source field; it does not establish which annotation is correct. Author intent and original cause remain unresolved."
        )
    with (out / "conflict_groups_full_inventory.jsonl").open("x") as f:
        for g in groups:
            f.write(json.dumps(g, default=str) + "\n")
    write_json(
        out / "full_inventory_conflict_summary.json",
        {
            "groups": len(groups),
            "member_rows": sum(len(g["members"]) for g in groups),
            "additional_out_of_task_members": added,
            "native_identical_groups": sum(g["native_pcm_identical"] for g in groups),
            "groups_with_donateacry_member": sum(
                g["potential_original_dataset"] == "donateacry" for g in groups
            ),
            "important_source_discrepancy": "Seven additional Donate a Cry files have ch (temperature discomfort) filename tags but reside in the discomfort folder. The original 345-group audit used only five everyday classes; this expanded audit preserves those out-of-task annotations too.",
            "corrections_applied": 0,
        },
    )


if __name__ == "__main__":
    main()
