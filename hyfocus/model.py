"""HyFocus-Net: a box-guided, dual-stride classifier for images with one very small defect.

    image ──► strided path (stride 16 over the whole image) ──► attention map (stride 4): "where is the defect?"
                         │                                              │
                         │                                              ▼  strongest regions = the model's own boxes
                         │                                    64 x 64 crop at full resolution around a box
                         │                                              │
                         ▼                                              ▼
              context features, stride 16                  low-stride path (stride 4 on the crop only)
                         │                                              │
                 box-weighted pooling                           box-weighted pooling
                         └──────────────────► fusion ◄─────────────────┘
                                                │
                                          class scores (ok + defect classes)

Box-weighted pooling: the cells inside the box share (1 - rest_weight) of the weight and all other cells share
rest_weight, whatever the size of the box. With rest_weight = 0.2 the box decides 80 % of the pooled vector.

During training the box comes from the label (the attention head learns to reproduce it). At inference no box is
needed: the attention head proposes the regions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k=3, stride=1, dilation=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, stride, dilation * (k // 2), dilation=dilation, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, ch, dilation=1):
        super().__init__()
        self.a = conv_bn(ch, ch, 3, 1, dilation)
        self.b = conv_bn(ch, ch, 3, 1, 1, act=False)

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)), inplace=True)


class StridedPath(nn.Module):
    """Looks at the whole image with a lot of stride. Output maps at stride 4, 8 and 16."""

    def __init__(self, widths=(32, 64, 96)):
        super().__init__()
        w4, w8, w16 = widths
        self.stem = nn.Sequential(conv_bn(1, 16, 3, 2), conv_bn(16, 16), conv_bn(16, w4, 3, 2))        # stride 4
        self.b4 = ResBlock(w4)
        self.b8 = nn.Sequential(conv_bn(w4, w8, 3, 2), ResBlock(w8))
        self.b16 = nn.Sequential(conv_bn(w8, w16, 3, 2), ResBlock(w16), ResBlock(w16, dilation=2))
        self.out_channels = w16

    def forward(self, x):
        c4 = self.b4(self.stem(x))
        c8 = self.b8(c4)
        return c4, c8, self.b16(c8)


class AttentionHead(nn.Module):
    """Top-down merge of the strided maps and one logit per stride-4 cell. Trained to reproduce the labelled box."""

    def __init__(self, widths=(32, 64, 96), ch=32):
        super().__init__()
        w4, w8, w16 = widths
        self.l16, self.l8, self.l4 = nn.Conv2d(w16, 2 * ch, 1), nn.Conv2d(w8, 2 * ch, 1), nn.Conv2d(w4, ch, 1)
        self.m8, self.r8 = conv_bn(2 * ch, 2 * ch), nn.Conv2d(2 * ch, ch, 1)
        self.m4 = conv_bn(ch, ch)
        self.out = nn.Sequential(conv_bn(ch, ch), nn.Conv2d(ch, 1, 1))
        nn.init.constant_(self.out[-1].bias, -4.0)             # start by saying "no defect" everywhere

    def forward(self, c4, c8, c16):
        p8 = self.m8(self.l8(c8) + F.interpolate(self.l16(c16), scale_factor=2.0, mode="nearest"))
        p4 = self.m4(self.l4(c4) + F.interpolate(self.r8(p8), scale_factor=2.0, mode="nearest"))
        return self.out(p4)


class LowStridePath(nn.Module):
    """Looks only at the crop around the box, with little stride (stride 4 in total by default)."""

    def __init__(self, widths=(16, 32, 64), strides=(1, 2, 2)):
        super().__init__()
        layers, cin = [], 1
        for w, s in zip(widths, strides):
            layers += [conv_bn(cin, w, 3, s), ResBlock(w)]
            cin = w
        self.body = nn.Sequential(*layers)
        self.out_channels = cin
        self.stride = 1
        for s in strides:
            self.stride *= s

    def forward(self, crops):
        return self.body(crops)


def box_weighted_pool(feat, share, rest_weight):
    """Pool a feature map to one vector, giving the box most of the weight.

    feat    [N, C, h, w]
    share   [N, 1, h, w] in [0, 1]: share of every cell covered by the box
    Returns (1 - rest_weight) * (average over the box) + rest_weight * (average over everything else).
    A map with no box cell falls back to the plain average, and a map that is all box to the box average.
    rest_weight = None switches the weighting off (plain average over all cells), for comparison.
    """
    if rest_weight is None:                                     # no box weighting at all: the plain average
        return feat.mean((2, 3))
    eps = 1e-6
    w_in, w_out = share, 1.0 - share
    s_in, s_out = w_in.sum((2, 3)), w_out.sum((2, 3))
    inside = (feat * w_in).sum((2, 3)) / s_in.clamp_min(eps)
    outside = (feat * w_out).sum((2, 3)) / s_out.clamp_min(eps)
    has_in, has_out = (s_in > eps).float(), (s_out > eps).float()
    a = has_in * (1.0 - rest_weight * has_out)                 # weight of the box average
    return a * inside + (1.0 - a) * outside


class HyFocusNet(nn.Module):
    def __init__(self, num_classes, widths=(32, 64, 96), detail_widths=(16, 32, 64), detail_strides=(1, 2, 2),
                 crop=64, rest_weight=0.2, hidden=128, dropout=0.1):
        super().__init__()
        self.cfg = dict(num_classes=num_classes, widths=list(widths), detail_widths=list(detail_widths),
                        detail_strides=list(detail_strides), crop=crop, rest_weight=rest_weight, hidden=hidden, dropout=dropout)
        self.num_classes, self.crop, self.rest_weight = num_classes, crop, rest_weight
        self.strided = StridedPath(widths)
        self.attention = AttentionHead(widths)
        self.detail = LowStridePath(detail_widths, detail_strides)
        c_ctx, c_det = self.strided.out_channels, self.detail.out_channels
        self.head_ctx = nn.Linear(c_ctx, num_classes)            # exit 1: strided path only
        self.head_det = nn.Linear(c_det, num_classes)            # exit 2: low-stride path only
        self.head_fuse = nn.Sequential(nn.Linear(c_ctx + c_det, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                       nn.Linear(hidden, num_classes))        # exit 3: both paths (the model's answer)

    att_stride, ctx_stride = 4, 16

    @staticmethod
    def normalise(x):
        """uint8 or [0, 255] float image tensor -> network input."""
        return (x.float() / 255.0 - 0.5) / 0.25

    def scan(self, x):
        """Strided path over whole images. x [B, 1, H, W], H and W multiples of 16.
        Returns attention logits [B, 1, H/4, W/4] and context features [B, C, H/16, W/16]."""
        c4, c8, c16 = self.strided(x)
        return {"att": self.attention(c4, c8, c16), "ctx": c16}

    def classify(self, crops, ctx, ctx_share, det_share):
        """Classify N boxes.

        crops      [N, 1, crop, crop]   full-resolution crops around the boxes
        ctx        [N, C, h, w]         context features of the image each box belongs to
        ctx_share  [N, 1, h, w]         share of each stride-16 cell covered by the box
        det_share  [N, 1, crop/s, crop/s]  share of each low-stride cell of the crop covered by the box
        Returns logits of the three exits.
        """
        z_ctx = box_weighted_pool(ctx, ctx_share, self.rest_weight)
        z_det = box_weighted_pool(self.detail(crops), det_share, self.rest_weight)
        return {"fused": self.head_fuse(torch.cat([z_ctx, z_det], 1)), "ctx": self.head_ctx(z_ctx), "det": self.head_det(z_det)}


def count_parameters(m):
    return sum(p.numel() for p in m.parameters())


def save_model(model, path, extra=None):
    torch.save({"arch": "hyfocus", "cfg": model.cfg, "state": model.state_dict(), "extra": extra or {}}, path)


def load_model(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=True)
    model = HyFocusNet(**ck["cfg"])
    model.load_state_dict(ck["state"])
    return model.eval(), ck.get("extra", {})
