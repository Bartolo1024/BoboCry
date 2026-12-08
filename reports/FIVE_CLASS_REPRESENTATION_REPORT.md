# Five-class representation learning and UMAP report

Research date: 2026-12-04. Actual completed frozen-feature experiments; no new encoder fine-tuning or deployment. Primary labels remain hungry, belly_pain, burping, discomfort and tired.

## Protocol

Pinned historical development split: 810 training and 180 validation rows. The 181 test rows were excluded from prediction and visualization. Recording/duplicate groups were preserved. No verified infant identifiers exist for these five-class rows: these results do not establish infant-independent generalization. Contributor-provided reasons remain uncertain annotations.

Frozen features use deterministic center-cropped/padded five-second inputs. Representation and metric-head epoch selection use three-fold training-only grouped CV. Standardizers fit training data only. Separate objective ablations are reported without selecting a deployed model from validation. Cached heads use 256-dimensional normalized embeddings and recording-group-aware P-K batches; small head-training times exclude encoder extraction and inner CV.

## Dataset composition

| Class | Training | Validation |
|---|---:|---:|
| hungry | 634 | 140 |
| belly_pain | 47 | 12 |
| burping | 31 | 8 |
| discomfort | 43 | 8 |
| tired | 55 | 12 |

Original Donate a Cry/Kaggle provenance and conflicting-duplicate exclusions remain intact. Within-partition copies are retained for the pinned comparison; row counts are not independent recordings. Enes supervision uses a separate context head, never maps isolation to tired, and preserves reserved infants. DBL weak mapping is implemented but not executed: inherited source permissions/lineage remain unresolved. BABYCRY acquisition is pending checksum, metadata and overlap validation; no BABYCRY audio entered training.

## Frozen representation comparisons

| Representation | Training CV Macro F1 | Validation linear-probe Macro F1 | k-NN Macro F1 | mAP |
|---|---:|---:|---:|---:|
| original_ast | 0.4621 | 0.4958 | 0.4460 | 0.6583 |
| cryceleb_ast | 0.4649 | 0.4923 | 0.4578 | 0.6602 |
| enes_ast | 0.4541 | 0.4966 | 0.4593 | 0.6632 |
| wavlm_layer6_mean | 0.4019 | 0.4302 | 0.4112 | 0.6410 |
| wavlm_layer6_mean_std | 0.4576 | 0.4751 | 0.4174 | 0.6411 |
| wavlm_layer9_mean_std | 0.4733 | 0.4494 | 0.4031 | 0.6381 |
| wavlm_layer12_mean | 0.4333 | 0.4561 | 0.3629 | 0.6399 |
| wavlm_layer12_mean_std | 0.4603 | 0.3978 | 0.4087 | 0.6362 |
| emotion2vec_mean | 0.4065 | 0.3948 | 0.4398 | 0.6409 |
| emotion2vec_mean_std | 0.4390 | 0.4406 | 0.4092 | 0.6396 |

WavLM layer 9 mean/std had the strongest training-CV score among these candidates. Emotion2vec mean/std was selected within its separate predeclared ablation, not over WavLM. Complete retrieval Recall@K, per-class purity, distances, effective rank, source predictability, recording-group metrics and local neighbor references are in each `baselines.json` and metric run `results.json`. Retrieval excludes equivalent recording groups.

## Completed head experiments

| Campaign / objective | Macro F1 | Balanced accuracy | Discomfort recall | Tired recall | NLL | ECE | Brier | Head seconds | Peak GPU MiB | W&B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| campaign_v1 / ce | 0.4220 | 0.4845 | 0.0000 | 0.3333 | 1.0384 | 0.1543 | 0.5213 | 15.8 | 33.2 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/3g8lxalm) |
| campaign_v1 / ce_supcon | 0.5119 | 0.5021 | 0.0000 | 0.2500 | 0.8614 | 0.1292 | 0.3823 | 18.1 | 40.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/c3dq5y9v) |
| campaign_v1 / arcface | 0.2965 | 0.3543 | 0.0000 | 0.0000 | 2.3097 | 0.3088 | 0.6308 | 15.2 | 39.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/scw4bkcz) |
| campaign_v1 / proxy_anchor | 0.4311 | 0.4479 | 0.0000 | 0.0000 | 0.8807 | 0.1299 | 0.4002 | 18.1 | 40.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/or7n9i3h) |
| campaign_v1 / triplet | 0.3598 | 0.4179 | 0.0000 | 0.0833 | 1.1412 | 0.1015 | 0.5683 | 14.4 | 39.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/qkorh25r) |
| adapted_ablation_v1 / ce | 0.5219 | 0.5119 | 0.1250 | 0.1667 | 0.8187 | 0.0939 | 0.3818 | 13.9 | 26.1 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/op7blt1v) |
| adapted_ablation_v1 / ce_supcon | 0.4433 | 0.4771 | 0.1250 | 0.0000 | 0.8086 | 0.1014 | 0.3738 | 16.3 | 29.7 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/q0t6xcnq) |
| emotion_ablation_v1 / ce | 0.4848 | 0.4774 | 0.0000 | 0.0833 | 0.8117 | 0.1365 | 0.3482 | 17.4 | 33.2 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/rxroekoc) |
| emotion_ablation_v1 / ce_supcon | 0.4617 | 0.4607 | 0.0000 | 0.0833 | 0.8403 | 0.1318 | 0.3495 | 18.2 | 40.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/tpuk9j67) |
| emotion_ablation_v1 / arcface | 0.4459 | 0.4660 | 0.0000 | 0.0833 | 2.3709 | 0.2326 | 0.4564 | 15.8 | 39.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/63xm9c6n) |
| enes_auxiliary_v1 / primary_only | 0.4453 | 0.4576 | 0.1250 | 0.0000 | 0.9462 | 0.1729 | 0.4061 | 5.5 | 0.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/kvdatpfe) |
| enes_auxiliary_v1 / primary_plus_enes | 0.4470 | 0.4562 | 0.1250 | 0.0000 | 0.9724 | 0.1661 | 0.4146 | 5.8 | 0.0 | [run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/gfermk6v) |

The WavLM CE+SupCon head improves matched CE Macro F1 from 0.4220 to 0.5119, but still misses all eight discomfort rows. Its tired recall is 3/12 versus CE 4/12. Thus improved aggregate score does not mean every minority class improved. CryCeleb-adapted CE reaches 0.5219 in this experiment; adapted SupCon is worse. The Enes auxiliary pilot changes Macro F1 only from 0.4453 to 0.4470 and still recognizes no tired recordings. These validation observations do not establish home-monitor or infant-independent generalization. Historical 0.5398 results used a different pipeline and are not matched controls.

## UMAP and PCA

All 12 completed trained-head experiments have UMAP, per-class highlighted UMAP, PCA, high-dimensional centroid-distance heatmaps and intra/inter-class distance histograms. Plots were uploaded into their existing W&B runs under `embeddings/umap`, `embeddings/umap_highlights`, `embeddings/pca`, `embeddings/centroid_distances`, and `embeddings/distance_histogram`. Upload receipts are stored beside the figures. No raw audio, sample IDs or infant identifiers were uploaded.

UMAP uses cosine distance, 15 neighbors, min_dist=0.1, seed=42. It fits training embeddings without class labels; validation is transformed afterward. Training and validation panels share coordinates within an experiment. Different experiments have separately fitted layouts: their rotations and visual gaps are not comparable quantitative distances. These are final-checkpoint plots, not epoch-by-epoch animations.

Metric learning produces very clean training clusters, while held-out discomfort and tired points remain mixed with hungry. This is evidence of a generalization gap, not successful separation of unseen crying causes. PCA and high-dimensional metrics are included to avoid judging improvement from UMAP appearance alone.

- [campaign_v1 comparison](../artifacts/five_class_metric_learning/campaign_v1/umap_comparison.png)
- [adapted_ablation_v1 comparison](../artifacts/five_class_metric_learning/adapted_ablation_v1/umap_comparison.png)
- [emotion_ablation_v1 comparison](../artifacts/five_class_metric_learning/emotion_ablation_v1/umap_comparison.png)
- [enes_auxiliary_v1 comparison](../artifacts/five_class_metric_learning/enes_auxiliary_v1/umap_comparison.png)

## Artifacts and execution status

Each metric run stores `checkpoint.pt`, `scaler.npz`, `embeddings.npy`, `validation_logits.npz`, `inner_cv.json`, `history.csv`, `results.json`, `metadata.json` and `tracking.json`. Auxiliary runs use their separate saved protocol and shared-head checkpoint. Caches contain source/model/preprocessing fingerprints; original weights remain unchanged. The initial WavLM heads are opt-in Research Mode registry entries; the default deployed model was not changed. Actual audio-to-cached inference parity was verified for CE+SupCon (maximum embedding difference 2.02e-5).

Implemented and tested: masked statistics/attentive pooling, optional temporal modules, metric losses, group-aware sampler, task masks, bounded detached queue, permission-gated weighted DBL mapping. Not executed: joint encoder fine-tuning with queue, temporal ablations, DBL supervision, BABYCRY descriptor training, M2D/EAT/Wav2Vec2 comparison. The queue is a tested component, not yet integrated into an encoder training loop. No fitted calibration temperature was added to these new heads; reported probabilities are uncalibrated.

## Reproduction

Regenerate/upload existing completed plots (uploads are idempotent):

```bash
.venv/bin/python scripts/plot_metric_experiments.py --campaign artifacts/five_class_metric_learning/campaign_v1 --upload
.venv/bin/python scripts/plot_metric_experiments.py --campaign artifacts/five_class_metric_learning/adapted_ablation_v1 --upload
.venv/bin/python scripts/plot_metric_experiments.py --campaign artifacts/five_class_metric_learning/emotion_ablation_v1 --upload
.venv/bin/python scripts/plot_metric_experiments.py --campaign artifacts/five_class_metric_learning/enes_auxiliary_v1 --upload
```

Future `scripts/run_five_class_metric.py --config <new-config.yaml>` runs now generate and upload figures immediately after each completed objective by default. Set `visualize: false` to disable. Use a new output directory; existing experiments are intentionally not overwritten. Model-training configurations live in `configs/experiments/five_class_metric_learning/`. BABYCRY download is bounded and resumable using `.venv/bin/python scripts/download_babycry.py --seconds 3600`; check for an active downloader first. The archive is not used until all integrity and eligibility checks pass.

Automated verification: scoped Ruff passed; full pytest passed all 103 tests (5.15 seconds). Synthetic fixtures validate technical behavior only, never research performance.
