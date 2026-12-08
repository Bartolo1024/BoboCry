"""Train-only scaling; safe numerical model export for portable inference."""

import numpy as np
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score


def fit(X, labels, output, task, feature_version, sample_rate=16000, window_seconds=5.0):
    if len(set(labels)) < 2:
        raise ValueError("Training requires at least two observed classes")
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite features")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42),
    )
    model.fit(X, labels)
    scaler, classifier = model.steps[0][1], model.steps[1][1]
    np.savez_compressed(
        output,
        mean=scaler.mean_,
        scale=scaler.scale_,
        coef=classifier.coef_,
        intercept=classifier.intercept_,
        classes=classifier.classes_.astype(str),
        task=task,
        feature_version=feature_version,
        sample_rate=sample_rate,
        window_seconds=window_seconds,
    )
    return model


def probabilities(model_path, X):
    with np.load(model_path, allow_pickle=False) as m:
        classes = m["classes"]
        scores = ((X - m["mean"]) / m["scale"]) @ m["coef"].T + m["intercept"]
    if len(classes) == 2:
        positive = expit(scores[:, 0])
        return classes, np.column_stack([1 - positive, positive])
    return classes, softmax(scores, axis=1)


def evaluate(model_path, X, y):
    classes, probs = probabilities(model_path, X)
    if not set(y) <= set(classes):
        raise ValueError("Evaluation contains a class unseen in training")
    predictions = classes[probs.argmax(axis=1)]
    return {
        "classification_report": classification_report(
            y, predictions, labels=classes, output_dict=True, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "classes": classes.tolist(),
        "confusion_matrix": confusion_matrix(y, predictions, labels=classes).tolist(),
        "samples": len(y),
        "probabilities_calibrated": False,
    }
