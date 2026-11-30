"""Metrics from the plan: accuracy, macro-F1, confusion matrix, under/over-routing, calibration."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .config import LOW_CONFIDENCE, TIERS


def routing_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(TIERS), zero_division=0)),
        "under_routing": float(np.mean(y_pred < y_true)),   # too weak: the task fails
        "over_routing": float(np.mean(y_pred > y_true)),    # too strong: wasted money
        "under_by_2plus": float(np.mean(y_true - y_pred >= 2)),
        "mean_abs_tier_error": float(np.mean(np.abs(y_true - y_pred))),
        "confusion": confusion_matrix(y_true, y_pred, labels=list(TIERS)).tolist(),
    }


def calibration(y_true, proba: np.ndarray, classes, bins: int = 10) -> dict:
    """Expected calibration error on the top-probability prediction, plus the reliability table."""
    y_true = np.asarray(y_true)
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    correct = pred == y_true
    edges = np.linspace(0, 1, bins + 1)
    table, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if not mask.any():
            continue
        acc, avg_conf = correct[mask].mean(), conf[mask].mean()
        ece += mask.mean() * abs(acc - avg_conf)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(mask.sum()),
                      "avg_confidence": float(avg_conf), "accuracy": float(acc)})
    return {"ece": float(ece), "reliability": table}


def with_low_confidence_rule(proba: np.ndarray, classes, threshold: float = LOW_CONFIDENCE) -> np.ndarray:
    """What the router actually returns: below the threshold, the higher of the top two tiers."""
    classes = np.asarray(classes)
    order = np.argsort(-proba, axis=1)
    top, second = classes[order[:, 0]], classes[order[:, 1]]
    low = proba.max(axis=1) < threshold
    return np.where(low, np.maximum(top, second), top)


def evaluate_model(clf, X, y) -> dict:
    proba = clf.predict_proba(X)
    raw_pred = clf.classes_[proba.argmax(axis=1)]
    out = {"raw": routing_metrics(y, raw_pred),
           "with_rule": routing_metrics(y, with_low_confidence_rule(proba, clf.classes_))}
    out["calibration"] = calibration(y, proba, clf.classes_)
    out["low_confidence_share"] = float(np.mean(proba.max(axis=1) < LOW_CONFIDENCE))
    return out


METRIC_COLS = ["accuracy", "macro_f1", "under_routing", "over_routing", "under_by_2plus"]


def table(rows: dict[str, dict]) -> str:
    """Markdown table: one row per model, columns = METRIC_COLS."""
    head = "| Model | " + " | ".join(METRIC_COLS) + " |"
    sep = "|---|" + "---|" * len(METRIC_COLS)
    lines = [head, sep]
    for name, m in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{m[c]:.3f}" for c in METRIC_COLS) + " |")
    return "\n".join(lines)


def confusion_md(conf: list[list[int]]) -> str:
    lines = ["| true \\ pred | " + " | ".join(f"T{t}" for t in TIERS) + " |",
             "|---|" + "---|" * len(TIERS)]
    for t, row in zip(TIERS, conf):
        lines.append(f"| T{t} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)
