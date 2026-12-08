from pathlib import Path
import torch
from infant_cry.common import write_json, read_json
from infant_cry.models.transfer import create_model


def save_model(model, path, config, labels, temperature=1, calibrated=False):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    meta = {
        "config": config,
        "labels": labels,
        "temperature": temperature,
        "calibrated": calibrated,
        "counts": model.counts(),
    }
    if config["model"]["architecture"] == "ast":
        model.backbone.config.save_pretrained(path / "backbone_config")
        model.extractor.save_pretrained(path / "processor")
    torch.save(model.state_dict(), path / "weights.pt")
    write_json(path / "metadata.json", meta)


def load_model(path, device="cpu"):
    path = Path(path)
    meta = read_json(path / "metadata.json")
    cfg = meta["config"]
    kwargs = {}
    if cfg["model"]["architecture"] == "ast":
        from transformers import ASTConfig, ASTModel, ASTFeatureExtractor

        kwargs = {
            "backbone": ASTModel(
                ASTConfig.from_pretrained(path / "backbone_config", local_files_only=True)
            ),
            "extractor": ASTFeatureExtractor.from_pretrained(
                path / "processor", local_files_only=True
            ),
        }
    model = create_model(cfg["model"], len(meta["labels"]), cfg["audio"], **kwargs)
    model.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), meta
