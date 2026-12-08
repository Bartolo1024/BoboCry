# Domain adaptation and dataset expansion — executed report

Existing supervised experiments and the pinned 181-recording test partition were preserved. No independent test audio was evaluated. No dataset was downloaded again.

## Verified data and provenance

The local Enes archive contains 78,771 audio files including overlapping bouts/segments. All 44,605 metadata rows join one-to-one to individual clips. These are source-provided contexts, not established physiological causes. The metadata has 24 anonymous baby values. Source IDs support within-source group reservation; cross-dataset identities are unknown.

The [original publication](https://www.nature.com/articles/s44271-023-00022-z) links the OSF repository and describes parent context and stopping-action annotations. The local archive names refer to EnesBabyCries1A/1B. Its identity as the requested EnesBabyCries2 release and its OSF license remain unverified because OSF/API access failed. No Enes supervised training was launched.

The [Mendeley v2 page](https://data.mendeley.com/datasets/x493z8nmwc/2) declares CC BY 4.0, 1,551 clips, and 620 CryCeleb-derived clips. It calls the metadata IDs clip IDs. The local archive contains 1,551 files and 1,351 unique decoded hashes. Exact correspondence to the remotely listed v2 files is unverified. Derived-source restrictions and infant mapping remain unresolved. DBL labels are kept in a separate vocalization task, never converted into cry reasons.

All 46,156 newly linked files were fully decoded to standardized 16 kHz mono float32 for exact audio hashes, beyond the earlier header checks. Raw annotations/files were not changed. The expanded manifest is additive at `data/domain_adaptation/v1/unified_expanded.parquet`; the main manifest remains unchanged.

## Class distributions

| Source | Label | Before deduplication | After exact deduplication |
|---|---|---:|---:|
| enes_baby_cries | discomfort | 12600 | 12600 |
| enes_baby_cries | unknown | 10372 | 10372 |
| enes_baby_cries | hungry | 10196 | 10196 |
| enes_baby_cries | isolation | 9958 | 9958 |
| enes_baby_cries | pain | 1141 | 1141 |
| enes_baby_cries | other | 338 | 338 |
| infantcry_dbl | owh | 716 | 654 |
| infantcry_dbl | eh | 280 | 230 |
| infantcry_dbl | neh | 217 | 185 |
| infantcry_dbl | eairh | 170 | 150 |
| infantcry_dbl | heh | 168 | 132 |

Enes strict reservations use only agreeing parent/stopping annotations, hunger/discomfort/isolation categories, and duration ≥0.5 seconds. Unknown and conflicting annotations remain preserved in the expanded manifest. Original training labels are not overwritten.

| Partition | Clips | Source infants | Hungry | Discomfort | Isolation |
|---|---:|---:|---:|---:|---:|
| train | 15123 | 16 | 5451 | 5638 | 4034 |
| validation | 4181 | 4 | 1416 | 892 | 1873 |
| test | 3129 | 4 | 821 | 798 | 1510 |

The strict configuration passed the existing split validator: no shared sample IDs, recording groups, duplicate groups or source infant IDs, and all three classes present in every partition. Enes adds potential discomfort supervision but no tired labels. No claim that these are independently verified causes or cross-dataset infant identities is made.

## Overlap

| Pair | Exact file groups | Exact PCM groups |
|---|---:|---:|
| cryceleb2023 / infantcry_dbl | 306 | 306 |
| donateacry / infantcry_dbl | 13 | 13 |
| donateacry / kaggle_baby_cry | 457 | 457 |
| infantcry_dbl / kaggle_baby_cry | 13 | 13 |

All remaining pairs have zero exact overlap in the inspected manifests. Full matrix is in `data/domain_adaptation/v1/report.json`. Near-duplicate overlap is unmeasured, not zero. The 457 Donate/Kaggle groups above are raw-source overlap, not the 112 remaining groups in the filtered prior experiment. No new Enes exact overlap was detected. Independence from cropped copies cannot yet be established.

## CryCeleb pilot

The original CSV joins all 26,093 manifest rows by file_id with matching baby_id values. It contains 946 source infant values, rather than assuming a published release count. The official training partition contains 18,190 clips. Removing exact source overlaps and enforcing exclusion of heldout infants leaves 17,912 clips from 586 source infants. The deterministic pilot contains 1,000 clips. Evaluation infant/sample exclusion is performed before pilot selection.

Implemented: two augmented waveform views, official AST feature extraction, normalized projections, momentum teacher, same-infant-masked memory queue, configurable temperature, mixed precision on CUDA, gradient accumulation, clipping, model/optimizer/queue checkpoints and aggregate W&B logging. Frozen projection-only and last-two-block partial modes are supported. Frozen mode is a control, not encoder adaptation.

Executed CPU technical smoke: 2 microbatches, 2 optimizer updates, 14.65 seconds including saving, 14,175,744 trainable encoder parameters. Losses were 0.1211 and 0.9009; these are technical checks, not recognition metrics. The checkpoint was reloaded and produced a 768-dimensional embedding for an actual recording.

Checkpoint: `artifacts/domain_adaptation/pilot_1000_smoke/encoder`; full state: adjacent `last.pt`. This is not a completed 1,000-recording adaptation experiment. CUDA was unavailable (`torch.cuda.is_available() == False`; nvidia-smi driver communication failed), so VRAM could not be measured. Online W&B was not exercised; smoke logging was local only. No minority-class improvement is established.

## Representation baselines

Fixed logistic regression C=1, with and without training-only class balancing, used existing cached features and the exact 810 training/180 validation split. Scaling was fitted on training only. No tuning against validation or independent test evaluation occurred.

| Representation | Balancing | Macro F1 | Balanced accuracy | Discomfort recall | Tired recall |
|---|---|---:|---:|---:|---:|
| original_ast | none | 0.4983 | 0.4717 | 0.0000 | 0.0833 |
| original_ast | balanced | 0.4919 | 0.4840 | 0.0000 | 0.0833 |
| mfcc_pitch | none | 0.4651 | 0.4469 | 0.0000 | 0.0000 |
| mfcc_pitch | balanced | 0.3484 | 0.4431 | 0.0000 | 0.4167 |
| original_ast_handcrafted | none | 0.4968 | 0.4760 | 0.0000 | 0.0833 |
| original_ast_handcrafted | balanced | 0.4646 | 0.4674 | 0.0000 | 0.0833 |

All probes missed the 8 discomfort recordings. Balanced handcrafted features recalled 5 of 12 tired examples but had worse overall Macro F1; this is exploratory validation evidence, not a selected improved model. Per-class precision/F1/support and timings are in `artifacts/domain_adaptation/representation_baselines/comparison.json`. Adapted-vs-original comparison is implemented but blocked pending a completed bounded pilot; smoke encoders are rejected.

## Verification and remaining work

- 8 focused adaptation, controlled-experiment and import tests passed. Repository-wide Ruff passed.
- Full pytest was attempted and then bounded to 60 seconds; it stalled in the existing FastAPI TestClient/AnyIO startup fixture after five tests. No full-suite pass is claimed and no unrelated frontend changes were made.
- Optional masked multi-task heads passed a test proving absent DBL labels contribute no head gradient. Multi-task training is not implemented/executed.
- Resolve OSF license/release and local-v2 correspondence before supervised Enes/DBL training; obtain reliable DBL source/infant mapping and audit cropped overlaps before any independent DBL evaluation.
- On a CUDA-accessible host run the bounded pilot, then the pinned representation comparison. GPU/AMP and online W&B remain untested here.
- No unrestricted training, no 81 GB dataset download, no existing checkpoint overwrite.

Commands, scope and limitations are documented in `configs/adaptation/README.md`.

## Expanded execution follow-up

The later GPU-accessible execution completed 1k, 5k and full 13,417-clip adaptation, with fixed downstream evaluation. The earlier CPU-smoke section above remains a historical record. See [expanded executed report](EXPANDED_DATASET_TRAINING_REPORT.md) for actual metrics, eligibility changes, checkpoint locations and limitations. Enes release checksums are now verified, but OSF licensing remains unset.


## Permission-confirmed follow-up

The user subsequently confirmed Enes local research/model-training permission. The historical Enes permission blocker above is superseded for this local use. See [Enes permission training campaign](ENES_PERMISSION_TRAINING_REPORT.md) for the audited 52,387-segment training pool and actual execution status. DBL rights remain unresolved.
