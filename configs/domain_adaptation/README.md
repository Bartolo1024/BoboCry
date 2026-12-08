# Versioned noncommercial CryCeleb adaptation

The expanded pool excludes all source infants linked by exact audio to DBL, not only the matching clips: 13,417 clips from 441 source infants remain. Official validation/test infant groups and the original test reservation remain excluded. Unknown cross-dataset identity/cropped reuse is residual uncertainty; DBL evaluation remains disabled.

The 1k → 5k → full stages each make one bounded pass. Each next stage initializes its encoder from the previous encoder; projection head, teacher and queue are reinitialized. This is staged adaptation, not exact continuation of the preceding optimizer. `--resume` restores the same run's local optimizer/scaler/queue and processed cursor; bitwise equivalence to an uninterrupted run is not claimed. A final short accumulation is flushed before saving.

The full stage launcher checks the 7,200-second training budget and writes runtime configuration/logs. On CUDA OOM it can retry once at batch size 1 with matching effective accumulation in a new `_bs1` directory; the failed attempt is retained. The successful run did not need this fallback.

```bash
.venv/bin/python scripts/run_expanded_stage.py --config configs/domain_adaptation/cryceleb_ssl_full_v1.yaml
```

Existing output directories are protected. To run a **new** experiment, copy its YAML, assign a new output directory/name, and set a new approved resource budget. The completed one-pass stages need no resume. To resume an interrupted same-run stage whose `last.pt` was saved:

```bash
.venv/bin/python -m infant_cry.adaptation.train --config PATH_TO_SAME_RUN_CONFIG.yaml --resume PATH_TO_SAME_OUTPUT/last.pt
```

Keep checkpoints local: the CryCeleb CC BY-NC-ND terms are not being interpreted as permission to redistribute learned artifacts. W&B receives aggregate metrics only.
