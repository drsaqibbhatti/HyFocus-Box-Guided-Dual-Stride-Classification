"""Python interface.

    from hyfocus import HyFocus
    clf = HyFocus.load("pretrained/hyfocus.pt")
    r = clf.predict("image.png")              # or a grey / BGR numpy array
    r.label, r.score, r.box                   # class name, defect score in [0, 1], box the model looked at

No box is needed at inference. If you already know where to look (a box from another detector, from a
reference comparison, from an operator), pass it and the model classifies that region:

    r = clf.predict(image, boxes=[(x0, y0, x1, y1)])
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .infer import analyse
from .model import load_model


@dataclass
class Prediction:
    label: str                      # predicted class name; the defect-free class when the score is under the threshold
    is_defect: bool
    score: float                    # defect score of the image in [0, 1]
    defect_class: str               # most likely defect class of the deciding box, whatever the threshold says
    box: tuple                      # the box that decided (x0, y0, x1, y1), end-exclusive
    probs: dict                     # class name -> probability, for the deciding box
    candidates: list = field(default_factory=list)       # every box that was looked at
    attention: np.ndarray = None    # attention map, one value per 4 x 4 pixels


def to_grey(image):
    if isinstance(image, str):
        img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(image)
        return img
    img = np.asarray(image)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


class HyFocus:
    def __init__(self, model, classes, threshold=0.5, topk=3, exit_name="fused"):
        self.model, self.classes, self.threshold, self.topk, self.exit = model.eval(), list(classes), float(threshold), int(topk), exit_name

    @classmethod
    def load(cls, path, threshold=None, mode="accuracy"):
        """mode: which stored threshold to use, "accuracy" (best validation accuracy) or "low_escape"."""
        model, extra = load_model(path)
        if threshold is None:
            threshold = extra.get("thresholds", {}).get("fused", {}).get(mode, 0.5)
        return cls(model, extra["classes"], threshold, extra.get("topk", 3))

    def predict(self, image, boxes=None):
        img = to_grey(image)
        r = analyse(self.model, img, self.topk, boxes)
        p = r["probs"][self.exit]
        ng = 1.0 - p[:, 0]
        j = int(ng.argmax())
        k = 1 + int(p[j, 1:].argmax())
        is_defect = bool(ng[j] >= self.threshold)
        cands = [{"box": tuple(r["boxes"][i]), "defect_score": float(ng[i]), "defect_class": self.classes[1 + int(p[i, 1:].argmax())],
                  "attention": float(r["att_scores"][i])} for i in range(len(r["boxes"]))]
        return Prediction(label=self.classes[k] if is_defect else self.classes[0], is_defect=is_defect, score=float(ng[j]),
                          defect_class=self.classes[k], box=tuple(r["boxes"][j]),
                          probs={c: float(v) for c, v in zip(self.classes, p[j])}, candidates=cands, attention=r["attention"])
