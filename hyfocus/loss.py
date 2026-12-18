"""Losses.

Attention loss  the attention head must reproduce the labelled box. A box covers a handful of cells out of
                thousands, so the focal term is divided by the number of box cells (not by the number of all
                cells) and a Dice term is added. This is the part of the training that uses the box label.
Class loss      cross-entropy on the three exits (both paths, strided path only, low-stride path only).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss(logits, target, gamma=2.0, alpha=0.75, min_pos=8.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    w = (alpha * target + (1 - alpha) * (1 - target)) * (1 - pt) ** gamma
    return (w * ce).sum() / target.sum().clamp_min(min_pos)


def dice_loss(logits, target, eps=1.0):
    """Dice over the images that contain a box; images without a box add nothing here."""
    p = torch.sigmoid(logits)
    inter, tot = (p * target).sum((1, 2, 3)), p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    has = (target.sum((1, 2, 3)) > 0).float()
    return ((1 - (2 * inter + eps) / (tot + eps)) * has).sum() / has.sum().clamp_min(1.0)


def attention_loss(logits, target):
    return focal_loss(logits, target) + dice_loss(logits, target)


def class_loss(out, labels, aux=0.5, smoothing=0.0):
    ce = lambda z: F.cross_entropy(z, labels, label_smoothing=smoothing)
    return ce(out["fused"]) + aux * (ce(out["ctx"]) + ce(out["det"]))


def hyfocus_loss(att_logits, att_target, out, labels, lam_att=1.0, aux=0.5):
    l_att, l_cls = attention_loss(att_logits, att_target), class_loss(out, labels, aux)
    return lam_att * l_att + l_cls, {"att": float(l_att.detach()), "cls": float(l_cls.detach())}
