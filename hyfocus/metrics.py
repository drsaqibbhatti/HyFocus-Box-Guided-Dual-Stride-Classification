"""Image-level metrics.

Class 0 is the defect-free class. A method gives every image a defect score in [0, 1] and a defect class;
the image is called defective when score >= threshold, and then it takes that class.

    escape    share of defective images that are called defect-free          (a missed defect)
    overkill  share of defect-free images that are called defective          (a false reject)
    accuracy  share of images whose predicted class (including defect-free) is right
"""
from __future__ import annotations

import numpy as np


def predict_labels(score, cls, thr):
    return np.where(np.asarray(score) >= thr, np.asarray(cls), 0)


def confusion(y, pred, k):
    m = np.zeros((k, k), np.int64)
    np.add.at(m, (np.asarray(y), np.asarray(pred)), 1)
    return m


def summary(y, score, cls, thr, classes):
    y, score, cls = np.asarray(y), np.asarray(score), np.asarray(cls)
    k = len(classes)
    pred = predict_labels(score, cls, thr)
    cm = confusion(y, pred, k)
    tp = np.diag(cm).astype(float)
    recall = tp / np.maximum(cm.sum(1), 1)
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    ng, ok = y > 0, y == 0
    return {
        "threshold": float(thr),
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1.mean()),
        "escape": float((pred[ng] == 0).mean()) if ng.any() else float("nan"),
        "overkill": float((pred[ok] > 0).mean()) if ok.any() else float("nan"),
        "defect_class_accuracy": float((cls[ng] == y[ng]).mean()) if ng.any() else float("nan"),
        "auroc": auroc(score[ng], score[ok]),
        "recall": {c: float(r) for c, r in zip(classes, recall)},
        "precision": {c: float(p) for c, p in zip(classes, precision)},
        "confusion": cm.tolist(),
    }


def auroc(pos, neg):
    """Probability that a defective image scores higher than a defect-free one (ties count half)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    vals = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(vals)); i = 0
    while i < len(vals):                                         # average ranks for ties
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(vals)); r[order] = ranks
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def sweep(y, score, cls, thresholds=None):
    y, score, cls = np.asarray(y), np.asarray(score), np.asarray(cls)
    thresholds = np.linspace(0, 1, 201) if thresholds is None else np.asarray(thresholds)
    ng, ok = y > 0, y == 0
    acc, esc, ovk = [], [], []
    for t in thresholds:
        pred = predict_labels(score, cls, t)
        acc.append((pred == y).mean())
        esc.append((pred[ng] == 0).mean() if ng.any() else np.nan)
        ovk.append((pred[ok] > 0).mean() if ok.any() else np.nan)
    return {"threshold": thresholds, "accuracy": np.array(acc), "escape": np.array(esc), "overkill": np.array(ovk)}


def best_threshold(y, score, cls):
    """Threshold with the highest accuracy; the middle of the best range when several are equal."""
    s = sweep(y, score, cls)
    best = np.flatnonzero(s["accuracy"] >= s["accuracy"].max() - 1e-12)
    return float(s["threshold"][best[len(best) // 2]])


def threshold_for_overkill(y, score, limit):
    """Smallest threshold whose overkill on these images is at most `limit` (lowest escape under that limit)."""
    ok = np.asarray(score)[np.asarray(y) == 0]
    if len(ok) == 0:
        return 0.5
    for t in np.linspace(0, 1, 201):
        if (ok >= t).mean() <= limit:
            return float(t)
    return 1.0
