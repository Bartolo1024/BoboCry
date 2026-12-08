import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    log_loss,
)


def metrics(y, logits, labels, temperature=1):
    probs = softmax(np.asarray(logits) / temperature, axis=1)
    pred = probs.argmax(axis=1)
    y = np.asarray(y)
    result = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(
            y, pred, labels=list(range(len(labels))), average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
        "per_class": classification_report(
            y,
            pred,
            labels=list(range(len(labels))),
            target_names=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(len(labels)))).tolist(),
        "nll": log_loss(y, probs, labels=list(range(len(labels)))),
        "samples": len(y),
    }
    conf = probs.max(axis=1)
    correct = pred == y
    ece = 0
    for lo in np.linspace(0, 0.9, 10):
        mask = (conf >= lo) & (conf < lo + 0.1 if lo < 0.9 else conf <= 1)
        if mask.any():
            ece += mask.mean() * abs(conf[mask].mean() - correct[mask].mean())
    result["ece_10_bins"] = float(ece)
    result["brier"] = float(np.mean(np.sum((probs - np.eye(len(labels))[y]) ** 2, axis=1)))
    result["auroc"] = {}
    result["auprc"] = {}
    for i, label in enumerate(labels):
        target = y == i
        result["auroc"][label] = (
            float(roc_auc_score(target, probs[:, i])) if len(set(target)) == 2 else None
        )
        result["auprc"][label] = (
            float(average_precision_score(target, probs[:, i])) if len(set(target)) == 2 else None
        )
    return result


def calibrate(y, logits, min_samples, classes):
    if len(y) < min_samples or len(set(y)) < classes:
        return 1.0, False
    result = minimize_scalar(
        lambda t: log_loss(y, softmax(logits / t, axis=1), labels=list(range(classes))),
        bounds=(0.1, 10),
        method="bounded",
    )
    return float(result.x), True
