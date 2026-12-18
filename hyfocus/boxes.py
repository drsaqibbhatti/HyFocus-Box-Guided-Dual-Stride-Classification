"""Boxes: how a box becomes weights on a feature map, where a crop goes, and how the model proposes its own boxes.

A box is (x0, y0, x1, y1) in pixels, end-exclusive, like a slice.
"""
from __future__ import annotations

import cv2
import numpy as np


def cell_share(box, origin, shape, stride):
    """Share of every cell that a box covers.

    The region starts at pixel `origin` = (x, y), has `shape` = (rows, cols) cells and each cell is `stride` x `stride`
    pixels. Returns float32 [rows, cols] in [0, 1]: 1 = the cell lies fully inside the box, 0 = no overlap.
    """
    x0, y0, x1, y1 = box
    xs = origin[0] + np.arange(shape[1]) * stride
    ys = origin[1] + np.arange(shape[0]) * stride
    cx = np.clip(np.minimum(xs + stride, x1) - np.maximum(xs, x0), 0, stride) / stride
    cy = np.clip(np.minimum(ys + stride, y1) - np.maximum(ys, y0), 0, stride) / stride
    return (cy[:, None] * cx[None, :]).astype(np.float32)


def box_target(boxes, shape, stride):
    """Target of the attention head: 1 for every cell that touches a box, 0 elsewhere."""
    t = np.zeros(shape, np.float32)
    for b in boxes:
        t = np.maximum(t, (cell_share(b, (0, 0), shape, stride) > 0).astype(np.float32))
    return t


def crop_origin(center, crop, width, height, align=4):
    """Top-left corner of a crop x crop window centred on `center` = (x, y), aligned to the grid and kept inside the image."""
    x = int(round((center[0] - crop / 2) / align)) * align
    y = int(round((center[1] - crop / 2) / align)) * align
    lim_x, lim_y = (width - crop) // align * align, (height - crop) // align * align
    return min(max(x, 0), max(lim_x, 0)), min(max(y, 0), max(lim_y, 0))


def overlap(a, b):
    """Overlap area of two boxes in pixels."""
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    inter = overlap(a, b)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def contains(outer, inner):
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def propose(att, k=3, stride=4, rel=0.5, reach=6, min_side=8, suppress=6):
    """The model's own boxes: the k strongest separate regions of an attention map.

    att       float [rows, cols] in [0, 1], one value per stride x stride cell
    rel       a region is the connected set of cells around a peak with attention >= rel * peak
    reach     a region may extend at most this many cells from its peak
    min_side  smallest box side in pixels
    suppress  after a region is taken, cells within this distance of it cannot start another one

    Returns [(score, (x0, y0, x1, y1)), ...] with the strongest region first.
    """
    a = np.array(att, np.float32, copy=True)
    rows, cols = a.shape
    out = []
    for _ in range(k):
        i = int(a.argmax())
        iy, ix = divmod(i, cols)
        v = float(a[iy, ix])
        if v < 0:
            break
        y0, y1, x0, x1 = max(iy - reach, 0), min(iy + reach + 1, rows), max(ix - reach, 0), min(ix + reach + 1, cols)
        patch = (att[y0:y1, x0:x1] >= rel * v).astype(np.uint8)
        patch[iy - y0, ix - x0] = 1
        _, lab = cv2.connectedComponents(patch, connectivity=8)
        ys, xs = np.where(lab == lab[iy - y0, ix - x0])
        cy0, cy1, cx0, cx1 = y0 + ys.min(), y0 + ys.max() + 1, x0 + xs.min(), x0 + xs.max() + 1
        box = [cx0 * stride, cy0 * stride, cx1 * stride, cy1 * stride]
        for d in (0, 1):                                        # keep the centre, enforce the smallest side
            short = min_side - (box[d + 2] - box[d])
            if short > 0:
                box[d] -= short // 2; box[d + 2] += short - short // 2
        box = (max(box[0], 0), max(box[1], 0), min(box[2], cols * stride), min(box[3], rows * stride))
        out.append((v, tuple(int(c) for c in box)))
        a[max(cy0 - suppress, 0):cy1 + suppress, max(cx0 - suppress, 0):cx1 + suppress] = -1.0
    return out


def jitter_box(box, rng, shift=2.0, scale=(0.8, 1.3), min_side=6):
    """A labelled box moved and resized a little, the way a proposed box differs from a labelled one."""
    cx, cy = (box[0] + box[2]) / 2 + rng.uniform(-shift, shift), (box[1] + box[3]) / 2 + rng.uniform(-shift, shift)
    w = max((box[2] - box[0]) * rng.uniform(*scale), min_side)
    h = max((box[3] - box[1]) * rng.uniform(*scale), min_side)
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
