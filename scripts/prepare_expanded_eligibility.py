"""Versioned eligibility gate: source evidence, conservative source-infant exclusions."""

import json
import pandas as pd
import yaml
from infant_cry.common import ROOT, checksum, write_json


def main():
    out = ROOT / "data/domain_adaptation/expanded_v1"
    out.mkdir(parents=True, exist_ok=False)
    evidence = ROOT / "artifacts/expanded/eligibility"
    osf = json.loads((evidence / "enes_files.json").read_text())
    matches = []
    for item in osf["data"]:
        a = item["attributes"]
        p = ROOT / "data/raw/enes_baby_cries/original" / a["name"]
        matches.append(
            {
                "name": a["name"],
                "local_sha256": checksum(p),
                "official_sha256": a["extra"]["hashes"]["sha256"],
                "matches": checksum(p) == a["extra"]["hashes"]["sha256"],
                "official_file_version": a["current_version"],
            }
        )
    assert all(r["matches"] for r in matches)
    write_json(evidence / "enes_release_verified.json", matches)
    decisions = {
        "enes_baby_cries": {
            "eligible": False,
            "release": "Official ru7na EnesBabyCries1A/1B; all five archive SHA256 match OSF",
            "blocker": "Official OSF API node_license is null; no license or explicit training permission in bundled archives/wiki. Publication license alone does not establish a license for separately hosted recordings. Obtain owner permission or explicit dataset license.",
            "evidence": [
                "https://api.osf.io/v2/nodes/ru7na/",
                "https://api.osf.io/v2/nodes/ru7na/files/osfstorage/",
            ],
        },
        "infantcry_dbl": {
            "eligible": False,
            "blocker": "CC BY 4.0 declaration does not clarify rights for instructional-video/online-video extracts or CryCeleb CC BY-NC-ND derivatives; clip IDs are not infant IDs and per-file source lineage is incomplete.",
            "evidence": ["https://data.mendeley.com/datasets/x493z8nmwc/2"],
        },
        "cryceleb2023": {
            "eligible": True,
            "scope": "Local noncommercial representation-learning research only; no raw-data or checkpoint redistribution authorized by this decision. CC BY-NC-ND permits producing/reproducing adapted material for noncommercial purposes but not sharing adapted material. Whether weights are adapted material is not assumed; keep all model artifacts local.",
            "evidence": [
                "artifacts/expanded/eligibility/cryceleb_authenticated.md",
                "https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en",
            ],
        },
    }
    write_json(evidence / "decisions.json", decisions)
    old = pd.read_parquet(ROOT / "data/manifests/unified.parquet")
    pool = pd.read_parquet(ROOT / "data/domain_adaptation/v1/cryceleb_eligible.parquet")
    new = pd.read_parquet(ROOT / "data/domain_adaptation/v1/new_sources.parquet")
    dbl = new[new.dataset_name == "infantcry_dbl"]
    cry = old[old.dataset_name == "cryceleb2023"].drop_duplicates("sample_id")
    linked = set(cry[cry.duplicate_group_id.isin(dbl.duplicate_group_id)].infant_id.dropna())
    excluded = pool[pool.infant_id.isin(linked)].copy()
    excluded["exclusion_reason"] = (
        "Source infant has a known DBL-derived recording; exclude all infant recordings conservatively"
    )
    pool = (
        pool[~pool.infant_id.isin(linked)]
        .drop_duplicates("duplicate_group_id")
        .reset_index(drop=True)
    )
    # Existing official train reservation excludes all CryCeleb validation/test infants.
    held = cry[cry.official_split.isin(["test", "validation"])]
    assert not set(pool.infant_id) & set(held.infant_id.dropna())
    pin = ROOT / "data/splits/controlled_ast_20261203.parquet"
    prior = pd.read_parquet(pin)
    assert not set(pool.duplicate_group_id) & set(prior.duplicate_group_id)
    pool.to_parquet(out / "cryceleb_eligible.parquet", index=False)
    excluded.to_parquet(out / "exclusions.parquet", index=False)
    shuffled = pool.sample(frac=1, random_state=42)
    for n in [1000, 5000]:
        shuffled.iloc[:n].to_parquet(out / f"cryceleb_{n}.parquet", index=False)
    audit = {
        "old_split_sha256": checksum(pin),
        "manifest_hashes": {p.name: checksum(p) for p in out.glob("*.parquet")},
        "eligible": len(pool),
        "source_infants": int(pool.infant_id.nunique()),
        "excluded_additional_files": len(excluded),
        "excluded_linked_infants": len(linked),
        "residual_uncertainty": "Unknown cross-dataset infant identity and undetected crops cannot be ruled out. DBL evaluation remains disabled; no DBL evaluation subset is used.",
    }
    write_json(out / "report.json", audit)
    cfg = yaml.safe_load((ROOT / "configs/adaptation/pilot_1000.yaml").read_text())
    folder = ROOT / "configs/domain_adaptation"
    folder.mkdir(exist_ok=True)
    for n, sec in [(1000, 1800), (5000, 3600)]:
        c = dict(
            cfg,
            manifest=str((out / f"cryceleb_{n}.parquet").relative_to(ROOT)),
            manifest_sha256=checksum(out / f"cryceleb_{n}.parquet"),
            audit_report=str((out / "report.json").relative_to(ROOT)),
            audit_sha256=checksum(out / "report.json"),
            output=f"artifacts/domain_adaptation/cryceleb_ssl_{n // 1000}k_v1",
            max_steps=n // 2,
            max_seconds=sec,
            backbone_lr=5e-6,
            accumulation=8,
        )
        if n == 5000:
            c["checkpoint"] = "artifacts/domain_adaptation/cryceleb_ssl_1k_v1/encoder"
        (folder / f"cryceleb_ssl_{n // 1000}k_v1.yaml").write_text(yaml.safe_dump(c))
    write_json(
        ROOT / "configs/domain_adaptation/execution_budget.json",
        {
            "mode": "pilot",
            "total_gpu_seconds": 7200,
            "stage_1k_seconds": 1800,
            "stage_5k_seconds": 3600,
            "remaining_downstream_seconds": 1800,
            "full_stage_enabled": False,
            "test_enabled": False,
        },
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
