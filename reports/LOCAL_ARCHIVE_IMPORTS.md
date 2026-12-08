# User-supplied local archives

Both original ZIPs are preserved in `data/`. Extracted content, original tables and checksum receipts are stored separately under `data/raw/`. No supplied scripts were executed. Existing audio manifests, experiment splits, checkpoints and results were not changed.

| Dataset | Audio files | Distinct file SHA-256 | Aggregate hours | Invalid audio headers |
|---|---:|---:|---:|---:|
| infantcry_dbl | 1551 | 1351 | 0.91 | 0 |
| enes_baby_cries | 78771 | 78771 | 45.59 | 0 |

Duration includes copies and overlapping bouts/segments; it is not unique recording time. Validation covers ZIP paths, ZIP CRC, SHA-256 inventories and audio headers, not exhaustive waveform decoding or cross-corpus deduplication.

## InfantCry-DBL

Original categories: eairh 170, eh 280, heh 168, neh 217, owh 716. Original README, description and 1551 metadata rows remain unchanged. The README describes DBL meanings but these are not established physiological causes. Its CC BY 4.0 statement is explicitly provisional; derived-source restrictions need review. Some metadata marks CryCeleb provenance as likely rather than confirmed. Numeric IDs are not promoted to verified infant identities. A known folder/filename discrepancy is retained.

## EnesBabyCries

Both 1A bouts and 1B cries archives, data tables, figure sources and scripts are retained. The short CSV has 44605 rows and 24 distinct source `baby` values. Parent/stopping context fields contain DK, discomfort, hunger, loneliness, other and pain. Those fields are retained in the original CSVs, not mapped into training labels or assumed to identify confirmed causes. A validated file-to-table and infant identity mapping remains outstanding.

## Integration

Entries are in `configs/datasets.yaml` with provider `local`; downloader status checks do not attempt a remote download. Separate audio inventories and summaries are in `data/manifests/local_imports/`. Both sources are explicitly marked `training_eligible: false` and `independent_evaluation_eligible: false`. Existing experiment inclusion lists and pinned splits remain unchanged. Downstream use requires explicit curation; the metadata flags are not a replacement for dataset filtering in training configs.

Import commands (idempotent for a matching archive receipt):

```bash
.venv/bin/python scripts/import_supplied_archives.py --dataset infantcry_dbl
.venv/bin/python scripts/import_supplied_archives.py --dataset enes_baby_cries
```

Audio-header inventory commands refuse to overwrite existing inventories:

```bash
.venv/bin/python scripts/validate_supplied_archives.py --dataset infantcry_dbl
.venv/bin/python scripts/validate_supplied_archives.py --dataset enes_baby_cries
```
