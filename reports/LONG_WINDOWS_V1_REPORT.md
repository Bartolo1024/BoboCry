# Natural longer-window validation diagnostic

Executed on 2026-12-03. No training, checkpoint selection, threshold tuning, or test evaluation was performed.

Checkpoint: `artifacts/experiments/enes_ast_partial_permission_v1/split/best_model`. Existing completed partial AST model; the ongoing home-augmentation campaign was not changed.

Matched sample: **87 original bouts**, one deterministic middle annotated cry per bout, **4 source infants**. Excluded 16 of 103 validation bouts. Exclusion reasons: {'less_than_20_seconds_or_no_eligible_segment': 16}. Exact exclusion records and source checksums are saved alongside the results.

This is a recording-level comparison on the same eligible bouts, not directly comparable to the prior 4,181-segment validation score. All conditions have identical source annotations and class counts. It is development evidence, not an independent home benchmark.

Class counts: {'hungry': 37, 'isolation': 29, 'discomfort': 21}. Median short anchor: 0.883s. Short anchors exceeding five seconds use the existing center crop.

The 5-second condition uses natural parent audio. The 10- and 20-second aggregate conditions average logits from two/four nonoverlapping five-second windows. The direct 10-second condition fills more of the official 1024-frame AST input, without modifying positions or feature normalization; it introduces a training/inference duration mismatch.

The parent-short control extracts the exact aligned short interval from the original bout. It distinguishes duration effects from short-clip export processing. The native RMS audit found 43/87 exported clips differed by more than 1% in RMS; the median child/parent RMS ratio was 0.993, minimum 0.771. This ratio alone does not establish whether the difference came from gain or edge fading.

| Condition | Accuracy | Macro F1 | Balanced accuracy | Discomfort recall | NLL | ECE |
|---|---:|---:|---:|---:|---:|---:|
| short | 0.3333 | 0.2727 | 0.2962 | 0.1905 | 1.1861 | 0.1823 |
| parent_short_control | 0.3678 | 0.3219 | 0.3350 | 0.2381 | 1.1872 | 0.1262 |
| natural_5s | 0.4713 | 0.3650 | 0.4068 | 0.1905 | 1.1266 | 0.2030 |
| natural_10s_aggregate | 0.4138 | 0.2637 | 0.3405 | 0.0952 | 1.1670 | 0.1752 |
| natural_20s_aggregate | 0.4253 | 0.2489 | 0.3471 | 0.0952 | 1.1331 | 0.1397 |
| natural_10s_direct | 0.3448 | 0.3315 | 0.3357 | 0.3333 | 1.1351 | 0.1584 |

Always-hungry baseline: accuracy 0.4253, Macro F1 0.1989, balanced accuracy 0.3333.

## Uncertainty and interpretation

Only four validation infants are represented. Multiple bouts from an infant are correlated. Per-infant results are retained in local JSON; they are not sent to tracking services. The label is the source bout context, not a confirmed physiological cause. Longer windows may contain other vocalizations and background sounds. This test cannot establish performance on a baby monitor in the target house.

Previously fitted short-clip temperature is reused, not refitted. Its results are apparent development calibration on related validation data, not independent calibration evidence.

| Condition | NLL after existing temperature | ECE | Brier |
|---|---:|---:|---:|
| short | 1.0951 | 0.0186 | 0.6646 |
| parent_short_control | 1.0975 | 0.0182 | 0.6660 |
| natural_5s | 1.0889 | 0.1186 | 0.6603 |
| natural_10s_aggregate | 1.0923 | 0.0604 | 0.6625 |
| natural_20s_aggregate | 1.0910 | 0.0733 | 0.6616 |
| natural_10s_direct | 1.0958 | 0.0017 | 0.6648 |

Paired infant-bootstrap 95% percentile intervals for Macro F1 change versus the parent-short control (2,000 replicates, seed 42). With only four infants, these are exploratory and cannot establish population generalization.

- short: [-0.1242, 0.0272].
- natural_5s: [-0.0930, 0.1786].
- natural_10s_aggregate: [-0.2398, 0.1048].
- natural_20s_aggregate: [-0.2341, 0.0658].
- natural_10s_direct: [-0.1365, 0.1193].

## Annotated audio coverage

- 5s windows: mean eligible annotated-cry coverage 48.1%.
- 10s windows: mean eligible annotated-cry coverage 44.3%.
- 20s windows: mean eligible annotated-cry coverage 41.5%.

Coverage counts the union of eligible annotated intervals. It is a lower bound: the remainder is not necessarily silence or non-cry. No unannotated portion was assigned a new label.

## Reproduction

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python scripts/evaluate_long_windows.py --output artifacts/expanded/long_windows_v2
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python scripts/evaluate_parent_short_control.py --input artifacts/expanded/long_windows_v2
.venv/bin/python scripts/report_long_windows.py --input artifacts/expanded/long_windows_v2
```

Evaluation ran on CPU with two threads in 814.6 seconds. The GPU campaign continued separately.

Detailed metrics, per-infant results, all logits, verified source manifest, exclusions and protocol: `artifacts/expanded/long_windows_v1`. Playable local examples: `artifacts/expanded/long_windows_v1/listen.html`. Audio is neither uploaded nor played automatically.

## Observed outcome

Natural five-second windows scored numerically higher than matched parent-short inputs (Macro F1 0.3650 versus 0.3219). The paired infant-bootstrap interval for that difference includes zero, so this is not reliable evidence of improvement. Ten- and twenty-second logit aggregation scored lower (0.2637 and 0.2489); discomfort recall fell to 2/21. Direct ten-second input recognized 7/21 discomfort bouts, but overall Macro F1 was only 0.3315. No condition supports a claim of dependable home context recognition.

These findings motivate a separately controlled experiment trained on natural parent windows, rather than assuming a short-clip model improves merely by receiving longer audio. No such additional training was launched by this diagnostic, and no deployment was changed.

W&B aggregate metrics: https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/2pi7a349
