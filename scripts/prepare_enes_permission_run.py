"""Versioned Enes pool using user-confirmed local research permission; raw data stays immutable."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import yaml
from tqdm import tqdm
from infant_cry.common import ROOT, checksum, write_json
from infant_cry.preprocessing.audio import load_audio


def decoded(row):
    try:
        if checksum(Path(row.audio_path)) != row.sha256:
            raise ValueError("source checksum changed")
        wave, _ = load_audio(row.audio_path)
        return hashlib.sha256(wave.astype("<f4").tobytes()).hexdigest(), None
    except Exception as error:
        return None, type(error).__name__


def main():
    out = ROOT / "data/domain_adaptation/enes_permission_v1"
    out.mkdir(parents=True, exist_ok=False)
    evidence = ROOT / "artifacts/expanded/eligibility"
    permission = {
        "source": "User confirmation in current conversation",
        "statement": "yes, i have permission",
        "responding_to": "Permission from Enes dataset owner covering local research/model training",
        "scope": "Local research/model training requested by user; no redistribution permission inferred",
        "verification": "User-attested permission; no owner document independently inspected",
    }
    write_json(evidence / "enes_user_permission_v1.json", permission)
    decisions_path = evidence / "decisions.json"
    decisions = json.loads(decisions_path.read_text())
    write_json(evidence / "decisions_before_enes_permission_v1.json", decisions)
    decisions["enes_baby_cries"].update(
        eligible=True,
        blocker=None,
        permission=permission,
        permission_evidence=str(evidence / "enes_user_permission_v1.json"),
    )
    write_json(decisions_path, decisions)
    reservation_path = ROOT / "data/domain_adaptation/v1/enes_strict_reserved.parquet"
    reserved = pd.read_parquet(reservation_path)
    inventory = pd.read_json(
        ROOT / "data/manifests/local_imports/enes_baby_cries.jsonl", lines=True
    )
    frame = inventory[~inventory.path.str.contains("bouts")].copy().reset_index(drop=True)
    frame["parent_filename"] = frame.filename.str.replace(r"_\d+-\d+\.wav$", ".wav", regex=True)
    metadata = pd.read_parquet(ROOT / "data/domain_adaptation/v1/new_sources.parquet")
    metadata = metadata[metadata.dataset_name.eq("enes_baby_cries")]
    assert metadata.groupby("file_seq_S").infant_id.nunique().max() == 1
    parents = metadata.groupby("file_seq_S").infant_id.first()
    frame["infant_id"] = frame.parent_filename.map(parents)
    frame["recording_id"] = "enes_baby_cries:" + frame.parent_filename
    frame["sample_id"] = "enes_full:" + frame.sha256.str[:24]
    frame["source_session_id"] = frame.recording_id
    frame["identity_evidence"] = "Exact original parent filename joined to source CSV baby field"
    frame["task_type"] = "representation_learning"
    frame["normalized_label"] = None
    with ThreadPoolExecutor(max_workers=8) as pool:
        values = list(
            tqdm(
                pool.map(decoded, frame.itertuples()),
                total=len(frame),
                desc="Verify native sources and canonical audio",
            )
        )
    frame["duplicate_group_id"] = [v[0] for v in values]
    frame["decode_error"] = [v[1] for v in values]
    held_infants = set(reserved[reserved.partition.ne("train")].infant_id)
    held_hashes = set(frame[frame.infant_id.isin(held_infants)].duplicate_group_id.dropna())
    old = pd.read_parquet(ROOT / "data/splits/controlled_ast_20261203.parquet")
    other = pd.read_parquet(ROOT / "data/manifests/unified.parquet")
    forbidden = held_hashes | set(old.duplicate_group_id) | set(other.duplicate_group_id)
    frame["exclusion_reason"] = ""
    frame.loc[frame.infant_id.isna(), "exclusion_reason"] = "Unverified parent identity"
    frame.loc[frame.infant_id.isin(held_infants), "exclusion_reason"] = (
        "Reserved validation/test source infant (all contexts and segments)"
    )
    frame.loc[frame.decode_error.notna(), "exclusion_reason"] = "Decode or checksum failure"
    frame.loc[
        frame.exclusion_reason.eq("") & frame.duplicate_group_id.isin(forbidden), "exclusion_reason"
    ] = "Equivalent reserved or previously acquired source recording"
    frame.loc[
        frame.exclusion_reason.eq("") & frame.duplicate_group_id.duplicated(), "exclusion_reason"
    ] = "Duplicate training audio"
    eligible = frame[frame.exclusion_reason.eq("")].copy()
    eligible["partition"] = "train"
    eligible["official_split"] = None
    eligible["training_eligible"] = True
    eligible.to_parquet(out / "enes_eligible.parquet", index=False)
    frame[frame.exclusion_reason.ne("")].to_parquet(out / "exclusions.parquet", index=False)
    frame.to_parquet(out / "all_segments_audited.parquet", index=False)
    # Preserve the exact supervised reservation and label semantics, changing eligibility only.
    supervised = pd.read_parquet(
        ROOT / "data/domain_adaptation/v1/enes_context_training_adapter.parquet"
    )
    supervised["training_eligible"] = True
    supervised["task_type"] = "context_cry_classification"
    supervised.to_parquet(out / "enes_supervised_reserved.parquet", index=False)
    report = {
        "permission": permission,
        "inventory_segments": len(frame),
        "eligible_segments": len(eligible),
        "source_infants": int(eligible.infant_id.nunique()),
        "parent_recordings": int(eligible.recording_id.nunique()),
        "excluded": frame[frame.exclusion_reason.ne("")].exclusion_reason.value_counts().to_dict(),
        "heldout_infants": len(held_infants),
        "reservation_path": str(reservation_path),
        "reservation_sha256": checksum(reservation_path),
        "old_split_sha256": checksum(ROOT / "data/splits/controlled_ast_20261203.parquet"),
        "manifest_hashes": {p.name: checksum(p) for p in out.glob("*.parquet")},
        "residual_uncertainty": "Unknown cross-dataset infant identity and undetected transformed reuse; all known Enes heldout infants and parent-derived segments excluded",
        "test_evaluated": False,
    }
    write_json(out / "report.json", report)
    for variant in ["ast_frozen", "ast_partial"]:
        c = yaml.safe_load(
            (ROOT / f"configs/experiments/expanded/enes_{variant}_v1.yaml").read_text()
        )
        tc = c["training_config"]
        tc["experiment"]["name"] = f"enes_{variant}_permission_v1"
        tc["data"]["task"] = "context_cry_classification"
        tc["data"]["manifest"] = str((out / "enes_supervised_reserved.parquet").relative_to(ROOT))
        tc["split"]["manifest_path"] = tc["data"]["manifest"]
        tc["split"]["manifest_sha256"] = checksum(out / "enes_supervised_reserved.parquet")
        tc["training"]["max_seconds"] = 1800
        (ROOT / f"configs/experiments/expanded/enes_{variant}_permission_v1.yaml").write_text(
            yaml.safe_dump(c)
        )
    c = yaml.safe_load((ROOT / "configs/domain_adaptation/cryceleb_ssl_full_v1.yaml").read_text())
    c.update(
        dataset="enes_baby_cries",
        manifest=str((out / "enes_eligible.parquet").relative_to(ROOT)),
        manifest_sha256=checksum(out / "enes_eligible.parquet"),
        audit_report=str((out / "report.json").relative_to(ROOT)),
        audit_sha256=checksum(out / "report.json"),
        output="artifacts/domain_adaptation/enes_ssl_full_permission_v1",
        checkpoint="artifacts/domain_adaptation/cryceleb_ssl_full_v1/encoder",
        max_steps=(len(eligible) + 1) // 2,
        max_seconds=3000,
        group_balanced_loss=True,
    )
    (ROOT / "configs/domain_adaptation/enes_ssl_full_permission_v1.yaml").write_text(
        yaml.safe_dump(c)
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ["permission", "manifest_hashes"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
