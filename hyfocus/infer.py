"""Inference on one image.

1. The strided path scans the whole image once and gives the attention map and the context features.
2. The strongest regions of the attention map are the model's own boxes (or you pass the boxes yourself).
3. Each box is classified from a full-resolution crop (low-stride path) fused with the context features.
4. The image score is the largest "this is a defect" probability over the boxes; the class comes from that box.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .boxes import cell_share, crop_origin, propose


def pad_image(img, multiple=16, min_side=64):
    """Reflect-pad at the bottom and right so that both sides are multiples of `multiple` and at least `min_side`."""
    h, w = img.shape
    hp, wp = max(-(-h // multiple) * multiple, min_side), max(-(-w // multiple) * multiple, min_side)
    if (hp, wp) == (h, w):
        return img
    return cv2.copyMakeBorder(img, 0, hp - h, 0, wp - w, cv2.BORDER_REFLECT_101)


def box_inputs(box, x, ctx_shape, crop, det_stride, ctx_stride=16):
    """Crop and the two weight maps for one box. x is the padded network input [1, 1, H, W]."""
    hp, wp = x.shape[-2:]
    ox, oy = crop_origin(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), crop, wp, hp)
    n = crop // det_stride
    return (x[0, :, oy:oy + crop, ox:ox + crop], cell_share(box, (ox, oy), (n, n), det_stride),
            cell_share(box, (0, 0), ctx_shape, ctx_stride), (ox, oy))


@torch.no_grad()
def analyse(model, image, topk=3, boxes=None):
    """Everything the model computes for one grey uint8 image [H, W]; no threshold is applied here.

    boxes   None: the model proposes its own boxes. Otherwise a list of boxes to classify (for example labelled
            boxes, or regions from another detector).
    Returns dict(attention [H/4, W/4], boxes, att_scores, probs {exit: [n_boxes, n_classes]}).
    """
    model.eval()
    h, w = image.shape
    x = model.normalise(torch.from_numpy(pad_image(image, 16, model.crop))[None, None])
    out = model.scan(x)
    att = torch.sigmoid(out["att"])[0, 0].numpy()[:-(-h // 4), :-(-w // 4)]        # drop the padded cells
    if boxes is None:
        cands = propose(att, topk, model.att_stride)
    else:
        cands = [(float("nan"), tuple(float(c) for c in b)) for b in boxes]
    ctx = out["ctx"]
    crops, det, cs = [], [], []
    for _, b in cands:
        c, d, s, _ = box_inputs(b, x, ctx.shape[-2:], model.crop, model.detail.stride, model.ctx_stride)
        crops.append(c); det.append(d); cs.append(s)
    n = len(cands)
    logits = model.classify(torch.stack(crops), ctx.expand(n, -1, -1, -1),
                            torch.from_numpy(np.stack(cs))[:, None], torch.from_numpy(np.stack(det))[:, None])
    return {"attention": att, "boxes": [b for _, b in cands], "att_scores": [s for s, _ in cands],
            "probs": {k: torch.softmax(v, 1).numpy() for k, v in logits.items()}}


def decide(probs):
    """probs [n_boxes, n_classes] with class 0 = defect-free -> (image score, defect class index, index of the deciding box)."""
    ng = 1.0 - probs[:, 0]
    j = int(ng.argmax())
    return float(ng[j]), 1 + int(probs[j, 1:].argmax()), j
