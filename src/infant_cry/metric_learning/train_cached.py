"""Training-only epoch selection, bounded cached-feature metric learning."""

import copy
import time
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from infant_cry.metric_learning import LABELS
from infant_cry.metric_learning.model import MetricHead
from infant_cry.metric_learning.losses import (
    supervised_contrastive,
    arcface_loss,
    triplet_loss,
    ProxyAnchor,
)
from infant_cry.metric_learning.sampling import PKSampler
from infant_cry.splits.strategies import components


def fit(x, frame, cfg, epochs, validation=None, device="cpu"):
    if not frame.partition.eq("train").all():
        raise ValueError("Only training data may fit the head/scaler")
    label_names = cfg.get("labels", LABELS)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    scaler = StandardScaler().fit(x)
    inputs = torch.tensor(scaler.transform(x), dtype=torch.float32, device=device)
    labels = torch.tensor([label_names.index(k) for k in frame.normalized_label], device=device)
    sampler = PKSampler(frame, p=len(label_names), k=cfg["sampling"]["k"], seed=cfg["seed"])
    groups = torch.tensor(sampler.groups, device=device)
    model = MetricHead(
        x.shape[1],
        cfg["embedding_dim"],
        cfg["hidden_dim"],
        cfg["dropout"],
        cfg["objective"],
        classes=len(label_names),
    ).to(device)
    proxy = ProxyAnchor(cfg["embedding_dim"], classes=len(label_names)).to(device)
    parameters = list(model.parameters()) + (
        list(proxy.parameters()) if cfg["objective"] == "proxy_anchor" else []
    )
    opt = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    history = []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0
        for _ in range(cfg["steps_per_epoch"]):
            ids = sampler.batch()
            logits, z = model(inputs[ids])
            y, g = labels[ids], groups[ids]
            loss = F.cross_entropy(logits, y)
            if cfg["objective"] == "ce_supcon":
                loss = loss + cfg["metric_weight"] * supervised_contrastive(
                    z, y, g, cfg["temperature"]
                )
            elif cfg["objective"] == "arcface":
                loss = arcface_loss(z, y, model.classifier.weight, cfg["margin"])
            elif cfg["objective"] == "proxy_anchor":
                loss = loss + cfg["metric_weight"] * proxy(z, y)
            elif cfg["objective"] == "triplet":
                loss = loss + cfg["metric_weight"] * triplet_loss(z, y, g, cfg["margin"])
            elif cfg["objective"] != "ce":
                raise ValueError("Unknown objective")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            opt.step()
            loss_total += float(loss.detach())
        row = {"epoch": epoch, "train_loss": loss_total / cfg["steps_per_epoch"]}
        if validation is not None and epoch in cfg["epoch_candidates"]:
            vx, vy = validation
            model.eval()
            with torch.inference_mode():
                pred = (
                    model(torch.tensor(scaler.transform(vx), dtype=torch.float32, device=device))[0]
                    .argmax(1)
                    .cpu()
                    .numpy()
                )
            row["inner_macro_f1"] = f1_score(
                vy, pred, labels=range(len(label_names)), average="macro", zero_division=0
            )
        history.append(row)
        if time.monotonic() - started > cfg["max_fit_seconds"]:
            break
    return model.eval(), scaler, history, opt.state_dict(), copy.deepcopy(proxy.state_dict())


def select_epoch(x, frame, cfg, device):
    label_names = cfg.get("labels", LABELS)
    y = np.array([label_names.index(k) for k in frame.normalized_label])
    folds = StratifiedGroupKFold(3, shuffle=True, random_state=cfg["seed"]).split(
        x, y, components(frame, infant=cfg.get("strict_infant", False))
    )
    histories = []
    for tr, va in folds:
        _, _, history, _, _ = fit(
            x[tr],
            frame.iloc[tr].reset_index(drop=True),
            cfg,
            max(cfg["epoch_candidates"]),
            (x[va], y[va]),
            device,
        )
        histories.append(history)
    scores = {}
    for epoch in cfg["epoch_candidates"]:
        values = [
            next(
                (r["inner_macro_f1"] for r in h if r["epoch"] == epoch and "inner_macro_f1" in r),
                None,
            )
            for h in histories
        ]
        if all(v is not None for v in values):
            scores[epoch] = float(np.mean(values))
    if not scores:
        raise RuntimeError("No common completed CV epoch; increase explicit resource budget")
    best = max(scores, key=lambda epoch: (scores[epoch], -epoch))
    return best, {
        "epoch_scores": scores,
        "fold_histories": histories,
        "selection": "training-only stratified recording-group CV",
    }
