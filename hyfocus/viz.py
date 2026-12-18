"""Drawings: the image with the deciding box, an enlarged view of the box, and the attention map."""
from __future__ import annotations

import cv2
import numpy as np

GREEN, RED, YELLOW, WHITE = (90, 220, 90), (80, 80, 255), (60, 215, 250), (255, 255, 255)


def _text(img, text, org, color=WHITE, scale=0.5):
    """Text on a dark plate, so it stays readable on any image."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x0, y0, x1, y1 = max(org[0] - 4, 0), max(org[1] - h - 4, 0), min(org[0] + w + 4, img.shape[1]), min(org[1] + base + 2, img.shape[0])
    img[y0:y1, x0:x1] = (0.35 * img[y0:y1, x0:x1]).astype(np.uint8)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def zoom(image, box, size=96, out=256):
    """Enlarged square view of the image around a box."""
    h, w = image.shape[:2]
    cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
    x0, y0 = int(np.clip(cx - size // 2, 0, max(w - size, 0))), int(np.clip(cy - size // 2, 0, max(h - size, 0)))
    view = image[y0:y0 + size, x0:x0 + size]
    view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR) if view.ndim == 2 else view.copy()
    view = cv2.resize(view, (out, out), interpolation=cv2.INTER_NEAREST)
    f = out / size
    return view, (x0, y0, f)


def heat(attention, size):
    """Attention map as a colour image of the given (width, height)."""
    a = np.clip(attention, 0, 1) ** 0.5
    return cv2.resize(cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), size, interpolation=cv2.INTER_NEAREST)


def draw(image, pred, truth=None, truth_label=None, height=512):
    """One panel: whole image with the deciding box | enlarged box | attention map.

    pred   a hyfocus.api.Prediction;  truth  optional labelled box, drawn in green.
    """
    h, w = image.shape[:2]
    f = height / h
    full = cv2.resize(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), (int(round(w * f)), height), interpolation=cv2.INTER_AREA)
    color = RED if pred.is_defect else YELLOW
    if truth is not None:
        cv2.rectangle(full, (int(truth[0] * f) - 8, int(truth[1] * f) - 8), (int(truth[2] * f) + 8, int(truth[3] * f) + 8), GREEN, 1)
    b = pred.box
    cv2.rectangle(full, (int(b[0] * f) - 4, int(b[1] * f) - 4), (int(b[2] * f) + 4, int(b[3] * f) + 4), color, 2)
    _text(full, f"{pred.label}  score {pred.score:.2f}", (8, 22), color, 0.6)
    if truth_label is not None:
        _text(full, f"label: {truth_label}", (8, 46), GREEN, 0.5)
    half = height // 2
    view, (x0, y0, zf) = zoom(image, b, 96, half)
    cv2.rectangle(view, (int((b[0] - x0) * zf), int((b[1] - y0) * zf)), (int((b[2] - x0) * zf), int((b[3] - y0) * zf)), color, 1)
    _text(view, "box, enlarged", (6, 16), WHITE, 0.45)
    hm = heat(pred.attention, (half, half))
    _text(hm, "attention", (6, 16), WHITE, 0.45)
    return np.concatenate([full, np.concatenate([view, hm], 0)], 1)
