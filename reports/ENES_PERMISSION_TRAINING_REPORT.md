# Enes permission-confirmed training campaign

The user confirmed permission from the Enes dataset owner for local research/model training. This is recorded as **user-attested permission**, not an independently inspected license document; no redistribution rights are inferred. Evidence: `artifacts/expanded/eligibility/enes_user_permission_v1.json`. The earlier OSF licensing findings remain historical evidence, not the current reason to block this authorized local run.

## Full inventory, leakage and actual training scope

All **78,094 individual cry segments** were byte-checksummed and decoded. Exact resampled PCM hashes were computed and checked against reserved Enes recordings and previously acquired sources. No decode failures were found.

- **52,387 eligible training segments**, from **16 source infants and 428 original parent recordings**.
- **25,678 excluded segments** belong to the eight reserved validation/test source infants, across all contexts and durations—not just the three-class evaluation subset.
- **29 excluded segments** lack a verified parent-to-infant relationship.
- The 677 original bouts are not counted again as additional independent training samples.
- The original everyday-reason split and Enes 15,123 / 4,181 / 3,129 reservations remain unchanged.
- Unknown cross-dataset infant identity and undetected transformed reuse remain limitations. No final test predictions are generated.

It would require evaluation leakage or unverified identities to train on 70,000 unique Enes segments from these archives. The run instead includes every currently eligible training segment without inventing labels.

## Executing sequentially

1. `enes_ast_frozen_permission_v1`: frozen original AST features, then a group-balanced linear context head on **15,123 labelled training segments**. Validation contains **4,181 segments from four infants**. Two fixed regularization candidates are selected using training-only infant-group CV. Labels: hungry, discomfort, isolation.
2. `enes_ssl_full_permission_v1`: one full shuffled pass through **all 52,387 eligible segments**, starting from the previously CryCeleb-adapted encoder. Last two AST blocks train with a momentum queue; same-infant negatives are masked. Query loss is weighted inversely by segments per parent and parents per infant, using training counts only. Unlabelled segments receive no artificial cry-reason labels. Limit: 3,000 seconds.
3. `enes_ast_partial_permission_v1`: original AST last-two-block controlled context baseline on the unchanged supervised reservation, hierarchical sampling, best checkpoint selected by validation Macro F1. Limit: 1,800 seconds or remaining campaign budget.

Only one GPU-heavy job runs at a time. The campaign accounts for previous adaptation/downstream time against the original 7,200-second budget. The frozen baseline is already running; stages 2 and 3 are queued automatically. Completion and failures are recorded in `artifacts/expanded/enes_permission_campaign_v1/status.json`. Do not launch duplicate jobs.

## Monitoring

```bash
tail -f /tmp/enes-frozen.log
cat artifacts/expanded/enes_permission_campaign_v1/status.json
tail -f artifacts/expanded/enes_permission_campaign_v1/enes_ssl_full_permission_v1.log
```

The adaptation log appears when stage 2 starts. Aggregate W&B logging is enabled; the cached baseline opens its W&B run after fitting, while adaptation logs during training. Recordings, source infant IDs and checkpoints stay local.

## Results and checkpoints

This report was created while training was in progress; it does not claim completed experiments or performance improvements. Completed outputs will be written to:

- `artifacts/experiments/enes_ast_frozen_permission_v1/`: linear head, calibration, infant/group metrics and tracking URL.
- `artifacts/domain_adaptation/enes_ssl_full_permission_v1/`: adapted encoder, resumable `last.pt`, processed counts, duration, VRAM and W&B URL in `summary.json`.
- `artifacts/experiments/enes_ast_partial_permission_v1/split/`: best model, last checkpoint, training history and validation metrics.

Exact runtime configurations and stage logs are preserved under `artifacts/expanded/enes_permission_campaign_v1/`. If adaptation stops at its budget, use the same runtime configuration and `--resume` with its local `last.pt` only under an explicitly renewed budget. Do not overwrite any prior run.

Tests after enabling Enes and weighted contrastive loss: **75 passed**. Ruff checks passed. Permission-gate tests use isolated synthetic decisions and do not depend on the user's actual permission state.

## W&B tracking recovery

The original partial run `paegce7k` was reported as crashed by W&B while GPU training continued normally. Its local W&B stream had stopped progressing; the underlying cause is not established. Epoch histories and checkpoints remained intact. A separate metrics-only recovery run was created, without restarting training or overwriting the original run:

https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/7taryeky

`scripts/recover_training_tracking.py` reads only allowlisted aggregate epoch metrics, backfills completed epochs and polls for new ones for a bounded 20-minute window. It does not read recordings, identifiers or checkpoint weights. Remote API verification confirmed the recovery run is running and receiving validation metrics. The original run is preserved for diagnosis; this is a recovery stream, not another training experiment. Tests: 77 passed; Ruff passed.
