# Training progress and data loading

Training, validation and test loops display tqdm batch progress, elapsed time and ETA. Training includes current loss, epoch number and startup device. ETA covers the current phase only.

The W&B experiment now sets training.num_workers=2 and training.prefetch_factor=2. Workers decode audio and compute official AST inputs on CPU ahead of GPU work. CUDA loaders pin memory and transfers request non-blocking copies. Spawn avoids forking an initialized CUDA process. Worker augmentation generators are seeded independently; workers are recreated each epoch rather than retaining uncheckpointed RNG state. Set num_workers=0 to disable multiprocessing.

These changes affect newly started processes only. Do not start a second trainer alongside an existing run. GPU utilization can still fluctuate during validation, checkpointing and CPU work; speedup has not been measured on the RTX 3060.

Validation: 45 pytest tests passed; repository Ruff passed after removing an unused import. Actual-audio multiworker probe was blocked by sandbox IPC socket permissions, so multiworker execution and GPU throughput require verification in the normal host terminal.
