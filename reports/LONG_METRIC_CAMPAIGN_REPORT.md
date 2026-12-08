# Twelve-hour metric learning campaign

Status: **completed**. Current job: `None`. Deadline: 2026-12-05T11:28:57.716561+01:00.

Seven predeclared task/objective combinations are queued sequentially. Every combination has an inner-only selection phase and a full-training refit. Selection rows come exclusively from original training: source-infant grouping for Enes, recording/duplicate grouping for the five-class task. Test evaluation and automatic deployment are disabled. The original source archives and prior checkpoints are preserved.

Enes: hungry / discomfort / isolation, with 15,123 reserved training and 4,181 outer-validation segments. Historical five-class task: hungry / belly_pain / burping / discomfort / tired, 810 training and 180 outer-validation rows. Do not compare Macro F1 across these different label spaces as equivalent tasks.

| Completed job | Phase | Macro F1 | Balanced accuracy | Discomfort recall | Tired recall | NLL | ECE | Peak GPU MiB | W&B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| enes_arcface_refit | reserved outer validation | 0.3411 | 0.3512 | 0.3038 | N/A | 2.6682 | 0.4519 | 711.9 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/u9ak7enb) |
| enes_arcface_select | training-only inner | 0.2814 | 0.2878 | 0.2574 | N/A | 3.0675 | 0.5450 | 710.9 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/lhwr5gkh) |
| enes_ce_refit | reserved outer validation | 0.3347 | 0.3495 | 0.3083 | N/A | 2.3630 | 0.4730 | 711.8 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/fqowtjuq) |
| enes_ce_select | training-only inner | 0.2894 | 0.2937 | 0.2461 | N/A | 2.5156 | 0.5298 | 711.8 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/u74n7eu2) |
| enes_supcon_refit | reserved outer validation | 0.3277 | 0.3391 | 0.3330 | N/A | 2.1238 | 0.4401 | 711.8 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/4yukswtq) |
| enes_supcon_select | training-only inner | 0.2966 | 0.3025 | 0.2454 | N/A | 2.1993 | 0.4694 | 711.8 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/6ovbz019) |
| enes_temporal_supcon_refit | reserved outer validation | 0.3400 | 0.3543 | 0.3307 | N/A | 1.6966 | 0.3907 | 739.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/zzsx5oix) |
| enes_temporal_supcon_select | training-only inner | 0.3074 | 0.3135 | 0.3100 | N/A | 1.7101 | 0.4071 | 738.3 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/d46uqz2d) |
| reason_ce_refit | reserved outer validation | 0.4319 | 0.4564 | 0.0000 | 0.0000 | 0.8027 | 0.1464 | 710.6 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/spc1jutv) |
| reason_ce_select | training-only inner | 0.4756 | 0.4561 | 0.0000 | 0.1818 | 0.8469 | 0.1832 | 710.6 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/zorygnz3) |
| reason_enes_adapted_supcon_refit | reserved outer validation | 0.4900 | 0.4621 | 0.0000 | 0.0000 | 0.7593 | 0.1445 | 710.6 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/xmioyh5l) |
| reason_enes_adapted_supcon_select | training-only inner | 0.4977 | 0.4423 | 0.0000 | 0.1818 | 0.8001 | 0.1922 | 710.6 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/cgrm35pe) |
| reason_supcon_refit | reserved outer validation | 0.4479 | 0.4607 | 0.0000 | 0.0000 | 0.7985 | 0.1128 | 710.6 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/akx7e3ql) |
| reason_supcon_select | training-only inner | 0.4862 | 0.4375 | 0.0000 | 0.1818 | 0.8243 | 0.1832 | 710.6 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/9hpwhesq) |

## Active run


## Files and continuation

Per-run folders contain YAML/config, provenance checksums, training_history/history.csv, checkpoints, metrics and plots. UMAP/PCA fit training rows only. Five-class infant independence remains unverified. Four Enes outer-validation infants give limited precision. Full validation results do not establish home-monitor performance.

Logs and live controller state: `artifacts/metric_learning/campaign_12h_v1/`. Resume an interrupted controller with:

```bash
.venv/bin/python scripts/run_metric_12h.py --resume
```

The controller retains its original wall-clock deadline on resume. It never silently extends the authorized budget. Completed results are not overwritten. Epoch checkpoints retain optimizer, scaler, sampler, queue and RNG states.

## BABYCRY

The 81.0 GB archive passed its official checksum and ZIP CRC checks. Audio remains in-ZIP. Full audio validation continues independently on CPU; progress is in `artifacts/metric_learning/babycry_intake_v1/validation_progress.json`. No BABYCRY data enter this campaign before leakage eligibility is resolved. Source code identifies 175 supplied numeric acoustic targets (163 named summaries plus 12 MFCC means), while the source description advertises 176. No missing target or reason label is invented.

## Failures or incomplete jobs

```json
[]
```

A completed campaign means its scheduled execution ended, not that generalization improved. Judge outer-validation minority recall, calibration and retrieval metrics, not training UMAP separation.
