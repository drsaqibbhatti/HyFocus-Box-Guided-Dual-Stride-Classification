"""Data: the label file, the image set, and the training windows.

Folder layout of one split (the same for the synthetic set and for your own images):

    <root>/<split>/images/xxxx.png
    <root>/<split>/labels.csv        header: file,label,x0,y0,x1,y1

One row per image. The box is in pixels, end-exclusive, and is left empty for a defect-free image.
An image with several defects of the same class takes several rows (same file, same label, one box per row).
"""
from __future__ import annotations

import csv
import os

import cv2
import numpy as np


def read_labels(root, split):
    """-> list of {"file", "label", "boxes": [(x0, y0, x1, y1), ...]} in file order."""
    path = os.path.join(root, split, "labels.csv")
    records, index = [], {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            name, label = row["file"].strip(), row["label"].strip()
            if name not in index:
                index[name] = len(records)
                records.append({"file": name, "label": label, "boxes": []})
            rec = records[index[name]]
            if rec["label"] != label:
                raise ValueError(f"{path}: {name} has two different labels ({rec['label']}, {label}); one class per image")
            vals = [row.get(k, "") for k in ("x0", "y0", "x1", "y1")]
            if all(v not in ("", None) for v in vals):
                x0, y0, x1, y1 = (float(v) for v in vals)
                if x1 <= x0 or y1 <= y0:
                    raise ValueError(f"{path}: {name} has an empty box {vals}")
                rec["boxes"].append((x0, y0, x1, y1))
    return records


def class_list(records, ok="ok"):
    """Class names with the defect-free class first, the others in alphabetical order."""
    names = sorted({r["label"] for r in records} - {ok})
    return [ok] + names


class ImageSet:
    """Grey images of one split with their class and boxes. Images are kept in memory by default."""

    def __init__(self, root, split, classes=None, ok="ok", cache=True, min_side=0, log=None):
        self.root, self.split, self.ok = root, split, ok
        records = read_labels(root, split)
        self.classes = list(classes) if classes else class_list(records, ok)
        if self.classes[0] != ok:
            raise ValueError(f"the first class must be the defect-free class '{ok}'")
        unknown = sorted({r["label"] for r in records} - set(self.classes))
        if unknown:
            raise ValueError(f"{split}: labels {unknown} are not in the class list {self.classes}")
        self.records = records
        self.labels = np.array([self.classes.index(r["label"]) for r in records], np.int64)
        self.boxes = [np.array(r["boxes"], np.float32).reshape(-1, 4) for r in records]
        self.min_side = min_side
        self._cache = [None] * len(records) if cache else None
        if cache:
            for i in range(len(records)):
                self._cache[i] = self._read(i)
        if log:
            n_ok = int((self.labels == 0).sum())
            log(f"{split}: {len(records)} images ({n_ok} {ok}, {len(records) - n_ok} defective), classes {self.classes}")

    def _read(self, i):
        path = os.path.join(self.root, self.split, "images", self.records[i]["file"])
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        h, w = img.shape
        if min(h, w) < self.min_side:                            # small images are padded at the bottom and right
            img = cv2.copyMakeBorder(img, 0, max(self.min_side - h, 0), 0, max(self.min_side - w, 0), cv2.BORDER_REFLECT_101)
        return img

    def __len__(self):
        return len(self.records)

    def image(self, i):
        return self._cache[i] if self._cache is not None else self._read(i)


def _dihedral(win, boxes, rng):
    """Random flip / transpose of a square window and its boxes."""
    s = win.shape[0]
    b = boxes.copy()
    if rng.random() < 0.5:
        win, b = win.T, b[:, [1, 0, 3, 2]]
    if rng.random() < 0.5:
        win = win[:, ::-1]; b = np.stack([s - b[:, 2], b[:, 1], s - b[:, 0], b[:, 3]], 1)
    if rng.random() < 0.5:
        win = win[::-1]; b = np.stack([b[:, 0], s - b[:, 3], b[:, 2], s - b[:, 1]], 1)
    return np.ascontiguousarray(win), b.astype(np.float32)


class WindowSampler:
    """Training windows cut from the images.

    A defect window holds a labelled defect at a random place in the window (never always in the middle: a network
    learns that shortcut at once). A clean window comes from a defect-free image or from the defect-free part of a
    defective image, so "this image has a defect somewhere" is never enough to answer.
    """

    def __init__(self, data, window=256, p_defect=0.6, augment=True, seed=0):
        self.data, self.window, self.p_defect, self.augment = data, window, p_defect, augment
        self.rng = np.random.default_rng(seed)
        usable = [i for i in range(len(data)) if data.labels[i] > 0 and len(data.boxes[i]) > 0]
        self.skipped = int((data.labels > 0).sum()) - len(usable)       # defective images without a box cannot teach the box
        self.by_class = {}
        for i in usable:
            self.by_class.setdefault(int(data.labels[i]), []).append(i)
        self.ok_images = [i for i in range(len(data)) if data.labels[i] == 0]
        self.defect_images = usable
        if not usable:
            raise ValueError("no defective training image has a box")

    def _cut(self, img, ox, oy):
        s = self.window
        return img[oy:oy + s, ox:ox + s]

    def _defect_window(self):
        rng, s = self.rng, self.window
        cls = list(self.by_class)[rng.integers(len(self.by_class))]
        i = self.by_class[cls][rng.integers(len(self.by_class[cls]))]
        img, boxes = self.data.image(i), self.data.boxes[i]
        h, w = img.shape
        k = rng.integers(len(boxes)); x0, y0, x1, y1 = boxes[k]

        def place(lo, hi, size):                                 # window start so that [lo, hi) lies inside it
            for m in (2, 0):
                a, b = max(int(np.ceil(hi + m - s)), 0), min(int(np.floor(lo - m)), size - s)
                if a <= b:
                    return int(rng.integers(a, b + 1))
            return int(np.clip((lo + hi) / 2 - s / 2, 0, size - s))    # box larger than the window: centre it

        ox, oy = place(x0, x1, w), place(y0, y1, h)
        inside = []
        for j, bx in enumerate(boxes):                           # every box that reaches into the window, clipped to it
            c = (max(bx[0] - ox, 0), max(bx[1] - oy, 0), min(bx[2] - ox, s), min(bx[3] - oy, s))
            if c[2] - c[0] >= 1 and c[3] - c[1] >= 1:
                inside.append((j == k, c))
        inside.sort(key=lambda t: not t[0])                      # the chosen box first
        return self._cut(img, ox, oy), np.array([c for _, c in inside], np.float32).reshape(-1, 4), cls

    def _clean_window(self):
        rng, s = self.rng, self.window
        for _ in range(20):
            from_ok = self.ok_images and (rng.random() < 0.5 or not self.defect_images)
            pool = self.ok_images if from_ok else self.defect_images
            i = pool[rng.integers(len(pool))]
            img, boxes = self.data.image(i), self.data.boxes[i]
            h, w = img.shape
            ox, oy = int(rng.integers(0, w - s + 1)), int(rng.integers(0, h - s + 1))
            if all(min(b[2], ox + s) <= max(b[0], ox) or min(b[3], oy + s) <= max(b[1], oy) for b in boxes):
                return self._cut(img, ox, oy), np.zeros((0, 4), np.float32), 0
        raise RuntimeError("could not find a defect-free window; add defect-free images or use a smaller window")

    def sample(self, batch):
        """-> windows uint8 [B, S, S], list of box arrays in window pixels (the labelled defect first), labels [B]."""
        wins, boxes, labels = [], [], []
        for _ in range(batch):
            win, bx, cls = self._defect_window() if self.rng.random() < self.p_defect else self._clean_window()
            if self.augment:
                win, bx = _dihedral(win, bx, self.rng)
            wins.append(win); boxes.append(bx); labels.append(cls)
        return np.stack(wins), boxes, np.array(labels, np.int64)


def photometric(x, rng, gain=0.10, offset=0.05):
    """Brightness and contrast change on a float batch [B, 1, H, W] that holds values in [0, 255]."""
    b = x.shape[0]
    g = 1.0 + rng.uniform(-gain, gain, (b, 1, 1, 1)).astype(np.float32)
    o = 255.0 * rng.uniform(-offset, offset, (b, 1, 1, 1)).astype(np.float32)
    return np.clip(x * g + o, 0, 255)
