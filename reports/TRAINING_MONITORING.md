# Frequent training diagnostics and prediction examples

The completed Enes run cannot retroactively provide validation losses between epochs. Its saved train losses were 0.975, 0.830, 0.726, while validation NLL rose from 1.227 to 1.325 to 1.413. Validation Macro F1 stayed near 0.33. This is consistent with worsening overconfidence/overfitting, not proof of an exact onset time.

## New monitoring

`configs/experiments/expanded/enes_ast_partial_monitored_v1.yaml` configures:

```yaml
training:
  monitoring:
    log_every_optimizer_steps: 25
    validation_every_optimizer_steps: 250
    probe_samples: 96
    prediction_examples: 12
```

With batch size 2 and accumulation 8, 25 optimizer updates cover about 400 sampled clips. Time between points depends on hardware. Training `train/loss_interval` is the weighted mean training objective over the interval, not an instantaneous raw batch or fabricated smoothed curve. Both learning rates and fractional epoch are logged.

Every 250 successful updates, fixed training and validation probes run with deterministic evaluation preprocessing and no augmentation. They report unweighted NLL, Macro F1, accuracy, ECE and the validation-minus-training NLL gap. Their sampling balances labels and rotates source infants/recordings; their metrics are **diagnostics, not prevalence-representative full-validation scores**. Neither probe changes early stopping or best-checkpoint selection, which continue to use full-epoch validation Macro F1. No final-test samples are probed. RNG and model training mode are restored after each probe.

Watch a sustained decrease in `probe/train_nll` accompanied by increasing `probe/validation_nll` and `probe/nll_gap`, alongside F1 and calibration. This bounds when divergence appeared at the probe cadence; it cannot identify an exact universal moment of overfitting. Noisy individual batch losses are insufficient evidence.

W&B uses explicit `optimizer_step` and `epoch` axes and commits each logging event, avoiding collisions between epoch counters and batch counters. Local append-only backups are `split/monitoring/events.jsonl` and `predictions.jsonl`, plus fixed probe manifests. TensorBoard receives scalar metrics too. Probe overhead counts against the configured training budget.

## Prediction examples

Examples are the fixed first rows per true class, selected independently of model correctness/confidence. Tables contain case numbers, annotation, prediction, correctness, confidence and all class probabilities. They contain no audio, source paths, sample IDs or infant IDs. Live diagnostic probabilities are **uncalibrated**. The completed-run report shows raw and temperature-scaled probabilities; temperature was fitted on this same validation set and its calibration assessment is apparent.

Completed-run examples and original epoch curves:

- [W&B examples](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/3or83n4r)
- `artifacts/expanded/enes_prediction_examples_v1/index.html`
- `artifacts/expanded/enes_prediction_examples_v1/examples.json`
- `local_audio_index.json` is private provenance mapping, not uploaded.

## Next full monitored run

```bash
.venv/bin/python -m infant_cry.train \
  --config configs/experiments/expanded/enes_ast_partial_monitored_v1.yaml
```

This creates a **new experiment** and does not overwrite the completed campaign. A new full training run has not been launched for this monitoring change. Only a bounded instrumentation smoke run is executed to validate the integration; its metrics are not evidence of research performance. Default monitoring outside this explicit configuration logs training every 25 updates and disables extra validation probes (set interval 0).

Tests cover fixed sampling, test exclusion, redaction, metric step handling, and RNG/mode preservation.

Verification completed: **82 tests passed; Ruff passed**. The real-audio AST instrumentation smoke run produced **6 training-loss points, 3 diagnostic validation checks and 3 prediction tables**, with no test evaluation. [Smoke logging demonstration](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/o31ej10w).
