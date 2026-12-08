# BoboCry: generalization to the target home

## Engineering conclusion

Use **held-out infants for development, genuinely separate datasets for stress testing, and untouched target-home sessions for the deployment decision**. Cross-dataset transfer alone does not establish that the model works with the user's microphone, room, background sounds or infant. Separate two problems: recognizing crying in household audio, and inferring a crying context. Successful detection does not validate reason classification.

The recommended primary home feature is cry/non-cry detection with episode duration, onset/offset, confidence and abstention. Keep hunger/discomfort/isolation estimates in Research Mode until stronger evidence exists. No current result establishes reliable physiological-cause inference. Do not equate extended GPU training with improved real-world performance.

## Relevant primary evidence

The Enes source study examined approximately 40,000 short cries from 24 infants. Context classification remained about 35–36%, while acoustics better supported age/identity recognition. This makes our near-chance results plausible even without a software defect; it does not prove that every longer-context or multimodal approach must fail. [Source study](https://www.nature.com/articles/s44271-023-00022-z).

A newer naturalistic distress study reports that controlled-data classifiers transferred poorly to real-world audio, whereas models developed on real-world recordings generalized better. Its cry/fuss/non-distress task differs from hunger/discomfort/isolation. Published scores are not BoboCry results. [ISCA paper](https://www.isca-archive.org/interspeech_2026/galhotra26_interspeech.html).

Device impulse-response augmentation has supporting experiments in acoustic-scene classification, including AST models. This supports testing microphone response variation, but is not direct evidence of cry-context improvement. Our implemented synthetic echoes/noise are an initial diagnostic, not measured room/device responses. [Device robustness study](https://arxiv.org/abs/2305.07499).

## Executed training-data audit

The audit read every **15,123 supervised Enes training recording**, without inspecting final-test audio or changing the running manifests. Findings:

| Check | Result |
|---|---:|
| Corrupt, nonfinite or checksum-changed files | 0 |
| Digital silence | 0 |
| Very low RMS (< −80 dBFS), review only | 0 |
| Heavy clipping (≥1% samples at absolute amplitude ≥0.999), review only | 0 |
| Exact decoded duplicates inside this training set | 0 |
| Conflicting labels on identical decoded audio inside this training set | 0 |
| Disagreement between retained parent/stopping context fields | 0 |
| Original parent bouts | 327 |
| Source infants | 16 |
| Median segment duration | 0.903 seconds |
| 90th percentile duration | 1.751 seconds |

These are technical checks, not verification of true crying causes or proof that no background contamination exists. The original source disagreements/conflicting corpora were already excluded by prior protocols. No recordings should be deleted merely to improve validation scores. Quiet examples can be useful distant-microphone examples, so level/clipping flags are review signals rather than automatic exclusions.

Training composition: discomfort 5,638 segments / 104 parents; hungry 5,451 / 145; isolation 4,034 / 78. Each class covers 15 source infants. All retain original annotations and source IDs locally. The data consists of many short pieces of a much smaller number of episodes; those pieces cannot be treated as independent evidence.

Audit artifacts: `artifacts/expanded/home_quality_v1/`. `proposed_train_manifest.parquet` is an inactive, separately versioned view; **zero technical exclusions were justified**. Existing data, splits and experiments remain unchanged.

## Evaluation hierarchy

1. **Development generalization:** preserve current source-infant reservations, use training-only grouped CV where appropriate, and select models/thresholds on development data only. Report bout/infant metrics and uncertainty as well as segment metrics. Four validation infants give weak uncertainty estimates.
2. **Cross-dataset stress test:** require compatible task definitions, source permissions and exact/near/cropped overlap checks. Record all semantic mismatches. Do not call Donate a Cry → Kaggle independent testing: those corpora substantially overlap. Original Donate a Cry tags are contributor-supplied suspected reasons, and app installation identifiers are not infant IDs. [Official provenance](https://github.com/gveres/donateacry-corpus).
3. **Target-home final test:** use the intended microphone and natural recordings from later days/sessions that never enter training, adaptation, calibration or threshold selection. Separate complete episodes, sessions and their overlapping windows. If earlier home sessions are used for personalization, report performance as **same-home temporal generalization**, not unseen-infant generalization.

Enes and the original reason corpus share names such as hungry/discomfort, but not identical annotation procedures. A two-class cross-source experiment could be a deliberately limited semantic-shift diagnostic; it must not silently merge the taxonomies or be presented as a five-class deployment benchmark. Isolation is not tired. CryCeleb contributes representations, not verified everyday reasons. DBL remains a separate, rights-restricted vocalization task. Current near-duplicate evidence is incomplete for new sources, so zero detected exact overlap alone is insufficient to prove independence.

## More suitable detection data

HomeBank's official deBarbaro corpus offers roughly 44,000 naturalistic five-second clips with both crying/fussing and non-cry examples, and source participant information. Its overlapping cry windows require infant/recording grouping. The official page inconsistently lists 21 participants in its header and 22 in its description; verify downloaded metadata before claiming a count. Its binary positive label includes fussing, which must be preserved in the task definition. Access requires a notification form, and the owners request deletion after project completion and publication notification. No download or contact was initiated, and the user's Enes permission is not extended to this source. [Official corpus and access terms](https://talkbank.org/homebank/access/Password/deBarbaroCry.html).

## Data strategy for the home

- Retain real room noise during development; do not denoise everything into an unrealistically clean training set. Evaluate any enhancement as a separate matched ablation.
- Collect consented non-cry examples from the target environment: silence, adult speech, laughter, television/music, fans and appliances. Do not automatically start a microphone or upload household recordings.
- Annotate crying onset/offset separately from caregiver-suspected context, action taken and response. Permit unknown/multiple contexts. Never deliberately cause distress to obtain a class.
- Prefer multiple whole episodes across days, rooms, distances and device positions over thousands of adjacent fragments from one episode.
- Test longer bout/sequence representations as a separate protocol, with the same held-out infants and parent grouping. Do not shorten AST positional embeddings ad hoc or assign all background intervals in a bout a cry label. Longer contexts may contain caregiver speech or other shortcuts, which need auditing.
- Keep an untouched home holdout. Tune abstention on a separate development/calibration partition. Report how often the system refuses a prediction as well as its accuracy on accepted predictions.

For cry detection, emphasize **false alarms per hour, event recall, event precision and detection delay**. Clip accuracy alone hides practical false alarms in long household recordings. Report confidence intervals using episodes/sessions as the unit, not overlapping windows. A realistic threshold requires the user's tolerance for missed events versus false alarms; no clinical acceptance target is asserted here.

Protocol configuration: `configs/evaluation/home_generalization.yaml`. No target-home data has yet been collected or evaluated.

## Experiments actually executed

The new CPU-only regularized frozen-AST classifier used all 15,123 training samples and training-only infant-group CV over C = 0.001, 0.01, 0.1. It selected C = 0.1. Full validation Macro F1 was **0.3322**, versus **0.3325** for the prior frozen baseline: no material improvement. [W&B](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/i546uak4).

A fixed 96-recording class/group-balanced validation diagnostic produced:

| Model | Clean Macro F1 | 10 dB simulated noise | −12 dB gain | Simulated room + noise |
|---|---:|---:|---:|---:|
| Prior partial AST | 0.4246 | 0.2949 | 0.4318 | 0.3439 |
| Regularized frozen AST | 0.3935 | 0.3647 | 0.4047 | 0.3675 |

These are **subset diagnostics**, not full-validation or real-home scores. Noise sensitivity is evident; the regularized model has a smaller drop on these particular transformations but this does not establish deployment superiority. At the existing calibrated confidence threshold 0.6, both models abstained on all 96 examples in every tested condition. The temperature calibration was fitted on development validation data and remains apparent, not independently assessed. We must not lower the threshold simply to display more attractive predictions.

Artifacts: `artifacts/expanded/home_robustness_v1/`. No final test predictions were produced.

## Running longer controlled comparison

The user authorized longer convergence experiments. Two sequential configurations compare original AudioSet AST and the completed CryCeleb→Enes-adapted encoder with identical label space, splits, seed, batch size, augmentation and optimization settings:

- Last two transformer blocks; backbone LR 1e-6 and head LR 3e-5.
- Training-only synthetic white/colored noise at 10–30 dB SNR, mild echoes, gain variation and time shift; no pitch transformations.
- Smaller head, dropout 0.4, weight decay 0.05, label smoothing 0.05.
- Up to 20 epochs; early stopping patience 6, allowed only after eight complete epochs.
- Training losses every 25 optimizer updates, fixed diagnostic probes every 250 updates, full validation at each epoch, validation Macro F1 checkpoint selection.
- Three-hour stage ceilings and six hours total. No simultaneous GPU training and no automatic deployment.

The short prior pilot was explicitly interrupted and preserved when the user requested long curves; it has no completed research result. The current comparison isolates encoder initialization **within this combined robustness recipe**. It does not isolate every augmentation/regularization technique individually.

Status: `artifacts/expanded/home_campaign_v1/status.json`. [First live run](https://wandb.ai/bartlomiej-olechno-dokt-warsaw-university-of-technology/infant-cry-ai/runs/4ondt6od). The adapted run is queued. Results remain pending. A plateau near chance after these controlled runs should trigger a shift toward detection/context-assisted or bout-level research, not automatic extension to 12 hours.

Playable completed-run examples: http://localhost:8002/examples. Actual playback was verified in Chromium at desktop/mobile sizes; audio stays local. Tests and lint outcomes are recorded alongside the implementation.


## Target confirmed: baby-monitor audio

The user confirmed **baby-monitor audio** as the deployment input. The device model and feed path are still needed. Evaluate the signal actually delivered to BoboCry—monitor stream/export or acoustic recapture of the parent unit—not an unrelated phone recording. Firmware processing may include gain control, suppression, compression or voice activation; these are investigation items, not verified features of the user's device.

For this target, preserve native stream timing and mark missing/voice-gated intervals as unavailable audio, not silence. Measure end-to-end delay, including the monitor. Do not equate packet gaps with no crying. If using a microphone pointed at the parent-unit speaker, include both speaker coloration and the second room/microphone in the evaluation. Prefer authorized direct digital input where the device supports it, without bypassing access controls. Verify codec/sample rate and use the same decoding/resampling implementation during training and deployment.

Use a separate earlier-session development set through that exact device chain for threshold calibration and, if justified, adaptation. Keep later whole days/sessions untouched for final evaluation. A reference recording may help characterize channel distortion only if consented and aligned; it must not leak the held-out session into training. The current generic synthetic augmentation is not a measured model of this monitor.

Final verification for this investigation: **89 tests passed; Ruff passed**. No raw source, ongoing experiment split or test reservation was changed.
