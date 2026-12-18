"""Run the model over a split, choose the threshold on validation, report on test."""
from __future__ import annotations

import time

import numpy as np

from . import metrics
from .boxes import overlap
from .infer import analyse, decide

EXITS = ("fused", "ctx", "det")          # both paths (the model's answer), strided path only, low-stride path only


def collect(model, data, topk=3, label_boxes=False, log=None):
    """Scores of every image of a split.

    label_boxes  False: the model proposes its own boxes (normal use).
                 True:  defective images are classified at their labelled boxes (what the model could do if the
                        box were known at inference); defect-free images still use the model's own boxes.
    """
    n = len(data)
    res = {"y": data.labels.copy(), "hit1": np.full(n, np.nan), "hitk": np.full(n, np.nan), "hit_decision": np.full(n, np.nan)}
    for e in EXITS:
        res["score_" + e], res["cls_" + e] = np.zeros(n), np.zeros(n, np.int64)
    t0 = time.perf_counter()
    for i in range(n):
        gt = data.boxes[i]
        r = analyse(model, data.image(i), topk, boxes=gt if (label_boxes and len(gt)) else None)
        for e in EXITS:
            res["score_" + e][i], res["cls_" + e][i], j = decide(r["probs"][e])
            if e == "fused" and len(gt):
                res["hit_decision"][i] = float(any(overlap(r["boxes"][j], g) > 0 for g in gt))
        if len(gt):
            hits = [any(overlap(b, g) > 0 for g in gt) for b in r["boxes"]]
            res["hit1"][i], res["hitk"][i] = float(hits[0]), float(any(hits))
        if log and (i + 1) % 200 == 0:
            log(f"  {data.split}: {i + 1}/{n}")
    res["ms_per_image"] = (time.perf_counter() - t0) / max(n, 1) * 1000
    return res


def choose_thresholds(val, overkill_limit=0.02):
    """Thresholds from the validation scores: best accuracy, and lowest escape with overkill <= limit, per exit."""
    out = {}
    for e in EXITS:
        y, s, c = val["y"], val["score_" + e], val["cls_" + e]
        out[e] = {"accuracy": metrics.best_threshold(y, s, c), "low_escape": metrics.threshold_for_overkill(y, s, overkill_limit)}
    return out


def report(res, thresholds, classes):
    """Metrics of every exit at the chosen thresholds, plus how often the proposed boxes found the labelled defect."""
    out = {"ms_per_image": float(res["ms_per_image"]),
           "proposal_hit_top1": float(np.nanmean(res["hit1"])) if np.isfinite(res["hit1"]).any() else float("nan"),
           "proposal_hit_topk": float(np.nanmean(res["hitk"])) if np.isfinite(res["hitk"]).any() else float("nan"),
           "decision_box_on_defect": float(np.nanmean(res["hit_decision"])) if np.isfinite(res["hit_decision"]).any() else float("nan")}
    for e in EXITS:
        y, s, c = res["y"], res["score_" + e], res["cls_" + e]
        out[e] = metrics.summary(y, s, c, thresholds[e]["accuracy"], classes)
        out[e]["at_low_escape"] = {k: v for k, v in metrics.summary(y, s, c, thresholds[e]["low_escape"], classes).items()
                                     if k in ("threshold", "accuracy", "escape", "overkill")}
    return out


def one_line(rep, exit_name="fused"):
    m = rep[exit_name]
    return (f"accuracy {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}  escape {m['escape']:.3f}  overkill {m['overkill']:.3f}  "
            f"box found (top-1 / top-k) {rep['proposal_hit_top1']:.3f} / {rep['proposal_hit_topk']:.3f}  {rep['ms_per_image']:.0f} ms/image")
