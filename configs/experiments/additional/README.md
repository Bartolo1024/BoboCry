# Additional, unexecuted controlled configurations

Each configuration changes one factor from `controlled/02_partial_control.yaml`. They use the same checksum-pinned split, seed, audio preprocessing and validation selection, with independent test evaluation disabled and W&B online logging enabled.

- `balanced_sampling.yaml`: inverse-frequency replacement sampling in training only; unweighted CE.
- `sqrt_weights.yaml`: square-root inverse-frequency training class weights, normalized to mean target weight one; ordinary sampling.
- `focal_loss.yaml`: unweighted focal loss, gamma 2; no smoothing or weighted sampling.
- `lower_head_lr.yaml`: head LR 3e-4; backbone stays 1e-5.
- `lora.yaml`: rank-8, alpha-16 adapters on inspected AST attention query/value linear layers, dropout 0.1; base weights frozen, head trainable. This uses PEFT with full local model state checkpoints, and supports loading back into the inference engine.

Install optional dependencies from `requirements-research.txt`. LoRA forward/backward and save/load have been tested with a small synthetic AST technical fixture; full pretrained LoRA training has not been run. These configurations retain their original one-hour per-run limit unless overridden. They are starting hypotheses, not selected hyperparameters.

Run explicitly, for example:

```bash
.venv/bin/python -m infant_cry.train --config configs/experiments/additional/focal_loss.yaml --set training.max_seconds=300
```

Do not combine imbalance techniques by default. The schema rejects focal loss combined with class balancing or label smoothing. Augmentation code is guarded by the dataset's training flag, so validation/inference inputs remain deterministic. Class weights use only the training partition.
