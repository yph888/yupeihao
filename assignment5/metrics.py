#!/usr/bin/env python3
"""Shared metric definitions for training, inference and analysis.

Note: the course's reference ``baselines.py`` stores per-class F1 under the key
``per_class_recall`` (line 214 of the supplied file).  The 2026-12-27 errata
confirms that the handout's old table was per-class F1 as well.  This project
reports true per-class recall and keeps per-class F1 separately.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from data import CLASSES


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with 15 equal-width confidence bins."""
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def metrics_from_probs(probs: np.ndarray, y: np.ndarray) -> dict:
    """All required metrics; AUC is computed from continuous probabilities."""
    pred = probs.argmax(1)
    labels = list(range(len(CLASSES)))
    recalls = recall_score(y, pred, average=None, labels=labels, zero_division=0).tolist()
    f1s = f1_score(y, pred, average=None, labels=labels, zero_division=0).tolist()
    one_hot = np.eye(len(CLASSES))[y]
    return {
        "acc": float((pred == y).mean()),
        "bacc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "per_class_recall": [float(v) for v in recalls],
        "per_class_f1": [float(v) for v in f1s],
        "auc_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro")),
        "auc_mel": float(roc_auc_score((y == 4).astype(int), probs[:, 4])),
        "ece": ece(probs, y),
        "brier": float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))),
        "mean_confidence": float(probs.max(1).mean()),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }
