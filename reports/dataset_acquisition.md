# Dataset acquisition

Generated from actual acquisition attempts; zero files is not a successful download.

| Dataset | Status | Local files | Bytes | Detail |
|---|---|---:|---:|---|
| donateacry | downloaded | 1590 | 168092063 | Verified existing files; skipped download. |
| chillanto | manual_access_required | 0 | 0 | Request INAOE permission; use scripts/import_manual.py after authorization. |
| kaggle_baby_cry | downloaded | 1316 | 577097604 | Verified existing files; skipped download. |
| donateacry_features | downloaded | 4 | 293284 | Verified existing files; skipped download. |
| axondata | partially_downloaded | 21 | 40030617 | Complete public snapshot; full commercial collection not acquired. |
| icsd | authentication_required | 91 | 4459466 | Use official authentication and accept/request access on the source page. |
| cryceleb2023 | downloaded | 26103 | 1329465501 | Remote snapshot and file inventory verified. |
| roboflow | authentication_required | 0 | 0 | Use official authentication and accept/request access on the source page. |

## Source evidence and access procedures

See [source research](source_research.md) for verified source pages, licenses, restrictions, category uncertainty and access procedures.

Run `python scripts/download_datasets.py --resume` after enabling shell DNS and HTTPS. No dataset credentials are included in this report.

Versions, remote estimates and checksums are recorded when obtainable. Unknown sizes/counts/labels remain unknown; declared source counts are not local measurements.

Local raw data, metadata and checksum manifests are ignored by Git. Run validation after acquisition to inspect audio and prepare labels.
