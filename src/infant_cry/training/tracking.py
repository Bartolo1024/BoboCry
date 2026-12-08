"""Opt-in W&B metrics only. Never log datasets, paths, audio or per-infant metrics."""

import os

from dotenv import dotenv_values

from infant_cry.common import ROOT, write_json


def configure_credentials(env_path=None):
    """Read only W&B credentials; explicit process credentials take precedence."""
    values = dotenv_values(env_path or ROOT / ".env", interpolate=False)
    key = (
        os.environ.get("WANDB_API_KEY")
        or os.environ.get("WB_TOKEN")
        or values.get("WANDB_API_KEY")
        or values.get("WB_TOKEN")
    )
    if key:
        os.environ["WANDB_API_KEY"] = key


class MetricTracker:
    def __init__(self, config, output, fold):
        self.run = None
        tracking = config.get("tracking", {"backend": "local"})
        if tracking["backend"] != "wandb":
            return
        configure_credentials()
        import wandb

        safe_config = {
            k: config[k] for k in ("experiment", "split", "audio", "training", "augmentation")
        }
        safe_config["split"] = {
            key: value for key, value in config["split"].items() if key != "manifest_path"
        }
        safe_config["data"] = {k: config["data"][k] for k in ("task", "labels", "datasets")}
        safe_config["model"] = {
            k: config["model"][k] for k in ("architecture", "revision", "transfer_learning", "head")
        }
        self.run = wandb.init(
            project=tracking["project"],
            entity=tracking["entity"],
            name=config["experiment"]["name"] + "/" + fold,
            group=config["experiment"]["name"],
            id=tracking["run_id"],
            resume="allow" if tracking["run_id"] else None,
            mode=tracking["mode"],
            dir=str(output),
            config=safe_config,
            settings=wandb.Settings(
                console="off",
                disable_git=True,
                disable_code=True,
                save_code=False,
                x_disable_meta=True,
                x_disable_stats=True,
                x_disable_machine_info=True,
            ),
        )
        self.run.define_metric("optimizer_step")
        self.run.define_metric("epoch")
        for pattern in ("train/*", "probe/*", "learning_rate/*", "epoch_fraction"):
            self.run.define_metric(pattern, step_metric="optimizer_step")
        for pattern in ("val_*", "train_loss", "head_lr", "backbone_lr", "validation/*"):
            self.run.define_metric(pattern, step_metric="epoch")
        url = self.run.url if tracking["mode"] == "online" else None
        write_json(
            output / "tracking.json",
            {
                "backend": "wandb",
                "mode": tracking["mode"],
                "run_id": self.run.id,
                "url": url,
            },
        )
        if url:
            print(f"W&B run: {url}", flush=True)
        elif tracking["mode"] == "offline":
            print(
                "W&B offline: metrics stay local. Select tracking.mode=online for dashboard logging.",
                flush=True,
            )

    def log(self, metrics, step=None):
        if self.run:
            # W&B's internal step is independent of epoch/optimizer-step axes.
            self.run.log(metrics, commit=True)

    def examples(self, examples, step):
        if self.run and examples:
            import wandb

            columns = [
                "case",
                "true_label",
                "predicted_label",
                "correct",
                "confidence",
                "probabilities",
            ]
            import json

            rows = [
                [e[k] if k != "probabilities" else json.dumps(e[k]) for k in columns]
                for e in examples
            ]
            self.run.log(
                {
                    "optimizer_step": step,
                    "validation_examples": wandb.Table(columns=columns, data=rows),
                },
                commit=True,
            )

    def finish(self):
        if self.run:
            self.run.finish()
