"""Strict experiment schemas and validated dotted CLI overrides."""

from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from infant_cry.common import ROOT


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Experiment(Strict):
    name: str = Field(default="experiment", pattern=r"^[A-Za-z0-9_-]+$")
    seed: int = 42


class Selection(Strict):
    include: list[str] = ["donateacry", "kaggle_baby_cry"]
    exclude: list[str] = []


class Data(Strict):
    task: Literal[
        "cry_reason_classification",
        "cry_detection",
        "medical_research",
        "representation_learning",
        "context_cry_classification",
        "dbl_vocalization",
    ] = "cry_reason_classification"
    manifest: str = "data/manifests/unified.parquet"
    datasets: Selection = Field(default_factory=Selection)
    labels: list[str] = ["hungry", "belly_pain", "burping", "discomfort", "tired"]
    min_duration_seconds: float = Field(default=0.5, ge=0)
    max_duration_seconds: float = Field(default=300, gt=0)
    deduplicate: bool = True


class Split(Strict):
    manifest_path: str | None = None
    manifest_sha256: str | None = None
    strategy: Literal[
        "random_stratified",
        "infant_group",
        "dataset_holdout",
        "leave_one_dataset_out",
        "stratified_group_kfold",
        "official",
    ] = "random_stratified"
    train_ratio: float = Field(default=0.7, gt=0, lt=1)
    val_ratio: float = Field(default=0.15, ge=0, lt=1)
    test_ratio: float = Field(default=0.15, ge=0, lt=1)
    seed: int = 42
    group_column: Literal["infant_id", "recording_id"] = "infant_id"
    missing_group_policy: Literal["exclude", "error", "recording_group_fallback"] = "exclude"
    train_datasets: list[str] | Literal["all_remaining"] = "all_remaining"
    val_datasets: list[str] = []
    test_datasets: list[str] = []
    inner_validation_ratio: float = Field(default=0.15, gt=0, lt=1)
    n_splits: int = Field(default=5, ge=2)
    missing_class_policy: Literal["warn", "error"] = "warn"
    min_samples: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def ratios(self):
        if abs(self.train_ratio + self.val_ratio + self.test_ratio - 1) > 1e-6:
            raise ValueError("split ratios must sum to 1")
        return self


class Audio(Strict):
    sample_rate: int = Field(default=16000, ge=8000, le=96000)
    duration_seconds: float = Field(default=5, gt=0, le=30)
    hop_seconds: float = Field(default=5, gt=0, le=30)
    mono: Literal[True] = True
    normalize: bool = False
    padding: Literal["zero"] = "zero"
    train_crop: Literal["random", "center"] = "random"
    evaluation_crop: Literal["center"] = "center"
    silence_rms: float = Field(default=0.0001, ge=0)
    n_mfcc: int = Field(default=20, ge=1, le=64)
    n_fft: int = 512
    hop_length: int = 160
    n_mels: int = 64

    @model_validator(mode="after")
    def hop(self):
        if self.hop_seconds > self.duration_seconds:
            raise ValueError("Audio hop exceeds window")
        return self


class Transfer(Strict):
    mode: Literal["frozen_backbone", "partial_finetune", "full_finetune", "lora"] = (
        "frozen_backbone"
    )
    unfreeze_last_n_blocks: int = Field(default=2, ge=1)
    lora_rank: int = Field(default=8, ge=1)
    lora_alpha: int = Field(default=16, ge=1)
    lora_dropout: float = Field(default=0.1, ge=0, lt=1)


class Head(Strict):
    hidden_dim: int = Field(default=0, ge=0)
    dropout: float = Field(default=0.2, ge=0, lt=1)


class Model(Strict):
    gradient_checkpointing: bool = False
    architecture: Literal["ast", "mfcc_mlp", "cnn", "wav2vec2"] = "ast"
    checkpoint: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    revision: str | None = None
    transfer_learning: Transfer = Field(default_factory=Transfer)
    head: Head = Field(default_factory=Head)


class LearningRate(Strict):
    backbone: float = Field(default=1e-5, gt=0)
    head: float = Field(default=0.001, gt=0)


class Balance(Strict):
    strategy: Literal["none", "weighted_loss", "sqrt_weighted_loss", "weighted_sampling"] = (
        "weighted_loss"
    )


class Monitoring(Strict):
    log_every_optimizer_steps: int = Field(default=25, ge=1)
    validation_every_optimizer_steps: int = Field(default=0, ge=0)
    probe_samples: int = Field(default=96, ge=1)
    prediction_examples: int = Field(default=12, ge=0, le=100)


class Training(Strict):
    monitoring: Monitoring = Field(default_factory=Monitoring)
    sampling: Literal["shuffle", "hierarchical"] = "shuffle"
    epochs: int = Field(default=20, ge=1)
    batch_size: int = Field(default=8, ge=1)
    gradient_accumulation_steps: int = Field(default=1, ge=1)
    optimizer: Literal["adamw"] = "adamw"
    learning_rate: LearningRate = Field(default_factory=LearningRate)
    weight_decay: float = Field(default=0.01, ge=0)
    scheduler: Literal["cosine", "none"] = "cosine"
    early_stopping_patience: int = Field(default=5, ge=1)
    early_stopping_min_epochs: int = Field(default=1, ge=1)
    monitor_metric: Literal["val_macro_f1"] = "val_macro_f1"
    mixed_precision: Literal["auto", "off"] = "auto"
    class_balance: Balance = Field(default_factory=Balance)
    gradient_clip: float = Field(default=1, gt=0)
    num_workers: int = Field(default=0, ge=0)
    prefetch_factor: int = Field(default=2, ge=1)
    max_seconds: float = Field(default=600, gt=0)
    cpu_threads: int = Field(default=4, ge=1)
    calibrate_min_samples: int = Field(default=50, ge=2)
    tensorboard: bool = True
    loss: Literal["cross_entropy", "focal"] = "cross_entropy"
    focal_gamma: float = Field(default=2, ge=0)
    label_smoothing: float = Field(default=0, ge=0, lt=1)
    evaluate_test: bool = True

    @model_validator(mode="after")
    def focal_exclusive(self):
        if self.early_stopping_min_epochs > self.epochs:
            raise ValueError("early_stopping_min_epochs cannot exceed epochs")
        if self.loss == "focal" and (self.label_smoothing or self.class_balance.strategy != "none"):
            raise ValueError("Focal experiment must use no class balancing and no label smoothing")
        return self


class Augmentation(Strict):
    home_enabled: bool = False
    home_noise_probability: float = Field(default=0.5, ge=0, le=1)
    snr_db_min: float = 10.0
    snr_db_max: float = 30.0
    reverb_probability: float = Field(default=0.3, ge=0, le=1)
    reverb_seconds_min: float = Field(default=0.05, gt=0)
    reverb_seconds_max: float = Field(default=0.25, gt=0)
    home_gain_db_min: float = -9.0
    home_gain_db_max: float = 3.0

    @model_validator(mode="after")
    def home_ranges(self):
        for lower, upper in [
            (self.snr_db_min, self.snr_db_max),
            (self.reverb_seconds_min, self.reverb_seconds_max),
            (self.home_gain_db_min, self.home_gain_db_max),
        ]:
            if lower > upper:
                raise ValueError("Augmentation minimum exceeds maximum")
        return self

    enabled: bool = False
    noise_probability: float = Field(default=0.3, ge=0, le=1)
    gain_probability: float = Field(default=0.3, ge=0, le=1)
    time_shift_probability: float = Field(default=0.2, ge=0, le=1)
    specaugment: bool = False


class Output(Strict):
    directory: str = "artifacts/experiments"


class Tracking(Strict):
    backend: Literal["local", "wandb"] = "local"
    project: str = "infant-cry-ai"
    entity: str | None = None
    mode: Literal["online", "offline", "disabled"] = "offline"
    run_id: str | None = None


class ExperimentConfig(Strict):
    experiment: Experiment = Field(default_factory=Experiment)
    data: Data = Field(default_factory=Data)
    split: Split = Field(default_factory=Split)
    audio: Audio = Field(default_factory=Audio)
    model: Model = Field(default_factory=Model)
    training: Training = Field(default_factory=Training)
    augmentation: Augmentation = Field(default_factory=Augmentation)
    output: Output = Field(default_factory=Output)
    tracking: Tracking = Field(default_factory=Tracking)

    @model_validator(mode="after")
    def compatible(self):
        if len(set(self.data.labels)) != len(self.data.labels) or len(self.data.labels) < 2:
            raise ValueError("Provide at least two unique labels")
        if self.model.architecture == "ast" and self.audio.sample_rate != 16000:
            raise ValueError("This AST checkpoint requires 16000 Hz")
        if self.data.task == "cry_detection" and set(self.data.labels) != {"cry", "non_cry"}:
            raise ValueError("Detector labels must be cry/non_cry")
        return self


def load_config(path, overrides=()):
    raw = yaml.safe_load(Path(path).read_text()) or {}
    merged = ExperimentConfig.model_validate(raw).model_dump()
    for item in overrides:
        if "=" not in item:
            raise ValueError("Overrides must be key.path=value")
        key, value = item.split("=", 1)
        node = merged
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise ValueError(f"Unknown override {key}")
            node = node[part]
        if parts[-1] not in node:
            raise ValueError(f"Unknown override {key}")
        node[parts[-1]] = yaml.safe_load(value)
    return ExperimentConfig.model_validate(merged)


def path_from_root(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
