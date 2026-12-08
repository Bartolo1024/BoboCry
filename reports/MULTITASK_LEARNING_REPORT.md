# Multi-task learning status

A shared AST encoder with independent task heads is implemented in `src/infant_cry/adaptation/multitask.py`; a bounded runnable pilot is in `multitask_train.py`. Configuration: `configs/multitask/multitask_ast_v1.yaml`.

The runner checks eligibility before loading models. It requires at least two eligible annotated tasks and never silently converts a single-task run into a claimed multi-task result. Current eligible-task filtering leaves only the original everyday reason task: Enes has no declared OSF license and DBL derived-source rights are unresolved. **No multi-task training or multi-task performance result is claimed.**

Each step samples a task according to configured task probabilities, then uses a training-only dataset → source infant (recording fallback) → parent recording → segment sampler. Loss is a mean over valid annotations; `-100` means no annotation and creates no absent-head gradient. A normalized weighted masked-loss helper supports batches containing multiple annotated tasks. Task sampling weights, rather than raw corpus size, govern optimization frequency. No Enes isolation → tired or DBL → reason mapping is enabled.

The implementation supports frozen or partially unfrozen AST, CUDA AMP, clipping, local model/optimizer/scaler snapshots, validation-only reports and aggregate W&B logging. This pilot runner currently uses step-bounded validation at completion; epoch-level best-checkpoint selection, exact multi-task resume, and a real eligible multi-task run remain unverified. These limits are explicit rather than presenting the implementation as a completed experiment.

The Research Model Registry supports a multi-task checkpoint with task-specific probability dictionaries, without replacing the deployed model or interpreting DBL as a physiological cause.

After resolving the dataset permissions and preparing an audited DBL split if that task is enabled:

```bash
.venv/bin/python -m infant_cry.adaptation.multitask_train --config configs/multitask/multitask_ast_v1.yaml
```

The command currently stops at the eligibility gate. Synthetic tests verify task masking and hierarchical sampling; they are not research results.


## Permission-confirmed follow-up

The user subsequently confirmed Enes local research/model-training permission. The historical Enes permission blocker above is superseded for this local use. See [Enes permission training campaign](ENES_PERMISSION_TRAINING_REPORT.md) for the audited 52,387-segment training pool and actual execution status. DBL rights remain unresolved.
