# Controlled AST development experiments

All six configs pin the exact same saved train/validation/test assignment by file SHA-256, use seed 42, preserve the original label order and architecture/head, and disable test evaluation. They start from the same pretrained AST, not the current fine-tuned checkpoint. W&B online logging is enabled; credentials are loaded from `.env` and never included in configs. No experiment was launched automatically.

The control is `02_partial_control.yaml`: last two blocks trainable, unweighted cross-entropy, no smoothing or augmentation. Each other config changes only one factor relative to it:

| Config | Change |
| --- | --- |
| 01_frozen | Frozen backbone; same head |
| 03_reduced_lr | Backbone 3e-6 and head 3e-4 (0.3 times control) |
| 04_weighted_ce | Train-only inverse-frequency class weights |
| 05_label_smoothing | Cross-entropy label smoothing 0.1 |
| 06_audio_augmentation | Gain, noise and time shift; SpecAugment remains off |

Run one at a time:

```bash
.venv/bin/python -m infant_cry.train --config configs/experiments/controlled/02_partial_control.yaml
```

Replace the filename for each treatment. Each config retains the prior run's 20-epoch ceiling, early stopping and 3600-second training budget. Six runs may consume up to six such budgets plus setup/evaluation overhead. These are starting settings, not selected optima. Repeated seeds are needed to measure variability before claiming improvement.

Do not change test membership or use test performance to choose among runs. Select the method on validation Macro F1 and calibration, then evaluate the selected method once on the held-out test through the separate evaluation CLI. Validation scores after repeatedly choosing experiments are development results, not independent generalization estimates.

The pinned manifest is local ignored data at `data/splits/controlled_ast_20261203.parquet`; preserve it with the original acquisition artifacts. If it is unavailable or changes, training fails rather than silently making a new split. Existing nonempty run directories are rejected unless explicitly resuming. Use a fresh `--set experiment.name=...` for reruns.

New runs log backbone and head learning rates (post-scheduler, for the next epoch), per-class validation metrics, unweighted recording-level validation NLL (`val_loss` and `val_nll`), window NLL (`val_window_nll`), ECE and Brier score to W&B. Validation logits are saved locally for each epoch, enabling future confidence trend audits without retaining every model checkpoint. No raw audio or sample/infant identifiers are uploaded.

Historical runs used a sample-count average of batch-weighted validation losses; these are not directly comparable to the new unweighted NLL. Historical training loss also averaged batch means by sample count; new reporting normalizes by summed target weights for weighted CE. These logging fixes do not alter gradient calculation. The per-batch weighted objective with accumulation is still not identical to computing weighted CE on one large effective batch.

All configs were parsed and prepared successfully with identical sample assignments. No medical or infant-independent claims: verified infant identifiers are missing in this reason dataset, and multiple datasets include copies from the same underlying corpus.
