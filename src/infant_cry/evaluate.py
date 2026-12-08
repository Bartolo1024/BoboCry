"""Evaluate a saved checkpoint against its persisted held-out split."""

import argparse
from pathlib import Path
import pandas as pd
import torch
from infant_cry.settings import ExperimentConfig
from infant_cry.common import device, write_json
from infant_cry.training.checkpointing import load_model
from infant_cry.training.trainer import Trainer
from infant_cry.training.metrics import metrics
from infant_cry.data.preprocessing import AudioProcessor
from infant_cry.splits.base import SplitFold
from infant_cry.splits.validation import validate_fold


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--partition", choices=["validation", "test"], default="test")
    p.add_argument("--output", type=Path, default=Path("reports/checkpoint_evaluation.json"))
    a = p.parse_args()
    model, meta = load_model(a.checkpoint, device())
    cfg = ExperimentConfig.model_validate(meta["config"])
    torch.set_num_threads(cfg.training.cpu_threads)
    df = pd.read_parquet(a.split_manifest)
    parts = {k: df[df.partition == k] for k in ("train", "validation", "test")}
    fold = SplitFold("evaluation", parts, df.iloc[:0])
    validate_fold(fold, meta["labels"], cfg.split.model_dump())
    if parts[a.partition].empty:
        p.error("No independent samples in selected partition")
    # Bind evaluation to the training split, not merely a plausible new manifest.
    original = a.checkpoint.parent / "split_manifest.parquet"
    if original.exists():
        trained = pd.read_parquet(original).query('partition == "train"')
        for field in ("sample_id", "recording_id", "duplicate_group_id"):
            if set(trained[field]) & set(parts[a.partition][field]):
                p.error(f"Evaluation overlaps training {field}")
    trainer = Trainer(cfg, fold, a.output.parent)
    processor = AudioProcessor(cfg.audio.model_dump(), cfg.model.architecture, model.extractor)
    loader = trainer.loader(parts[a.partition], processor, False, True)
    _, y, z, _ = trainer.evaluate_loader(model, loader, torch.nn.CrossEntropyLoss())
    write_json(a.output, metrics(y, z, meta["labels"], meta["temperature"]))
    print(a.output)


if __name__ == "__main__":
    main()
