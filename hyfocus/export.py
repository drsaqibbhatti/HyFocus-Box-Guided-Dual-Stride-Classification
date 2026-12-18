"""ONNX export and a reference runtime that uses only numpy + onnxruntime (no PyTorch).

Two graphs, because the number of boxes is decided between them:

    scan.onnx       image [1, 1, H, W] (grey values 0..255, H and W multiples of 16)
                    -> attention [1, 1, H/4, W/4] (0..1), context [1, C, H/16, W/16]
    classify.onnx   crops [N, 1, 64, 64] (grey values 0..255), det_share [N, 1, 16, 16], z_ctx [N, C]
                    -> probs [N, n_classes]

Between the two, plain array code picks the boxes from the attention map (hyfocus.boxes.propose), cuts the
crops, and pools the context features with the box weights (pool_context below). That code is short on purpose,
so it can be rewritten in C++ next to an existing inspection pipeline.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import torch
import torch.nn as nn

from .boxes import cell_share, crop_origin, propose
from .infer import analyse, pad_image
from .model import box_weighted_pool, load_model


class _Scan(nn.Module):
    def __init__(self, model):
        super().__init__(); self.m = model

    def forward(self, image):
        out = self.m.scan(self.m.normalise(image))
        return torch.sigmoid(out["att"]), out["ctx"]


class _Classify(nn.Module):
    def __init__(self, model):
        super().__init__(); self.m = model

    def forward(self, crops, det_share, z_ctx):
        z_det = box_weighted_pool(self.m.detail(self.m.normalise(crops)), det_share, self.m.rest_weight)
        return torch.softmax(self.m.head_fuse(torch.cat([z_ctx, z_det], 1)), 1)


def pool_context(ctx, share, rest_weight):
    """numpy version of box-weighted pooling for one box. ctx [C, h, w], share [h, w] -> [C]."""
    if rest_weight is None:
        return ctx.mean((1, 2))
    s_in, s_out = share.sum(), (1 - share).sum()
    inside = (ctx * share).sum((1, 2)) / max(s_in, 1e-6)
    outside = (ctx * (1 - share)).sum((1, 2)) / max(s_out, 1e-6)
    a = (1.0 - rest_weight * float(s_out > 1e-6)) if s_in > 1e-6 else 0.0
    return a * inside + (1 - a) * outside


class OnnxHyFocus:
    """Same result as hyfocus.api.HyFocus, computed with onnxruntime."""

    def __init__(self, folder):
        import onnxruntime as ort
        with open(os.path.join(folder, "hyfocus.json")) as f:
            self.meta = json.load(f)
        opt = ort.SessionOptions(); opt.log_severity_level = 3
        self.scan = ort.InferenceSession(os.path.join(folder, "scan.onnx"), opt, providers=["CPUExecutionProvider"])
        self.classify = ort.InferenceSession(os.path.join(folder, "classify.onnx"), opt, providers=["CPUExecutionProvider"])

    def analyse(self, image, boxes=None):
        m = self.meta
        h, w = image.shape
        x = pad_image(image, 16, m["crop"]).astype(np.float32)[None, None]
        att, ctx = self.scan.run(None, {"image": x})
        att = att[0, 0, :-(-h // 4), :-(-w // 4)]
        boxes = [b for _, b in propose(att, m["topk"], 4)] if boxes is None else list(boxes)
        n = m["crop"] // m["detail_stride"]
        crops, det, z = [], [], []
        for b in boxes:
            ox, oy = crop_origin(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), m["crop"], x.shape[3], x.shape[2])
            crops.append(x[0, :, oy:oy + m["crop"], ox:ox + m["crop"]])
            det.append(cell_share(b, (ox, oy), (n, n), m["detail_stride"])[None])
            z.append(pool_context(ctx[0], cell_share(b, (0, 0), ctx.shape[2:], 16), m["rest_weight"]))
        feed = {"crops": np.stack(crops), "det_share": np.stack(det), "z_ctx": np.stack(z).astype(np.float32)}
        wanted = {i.name for i in self.classify.get_inputs()}       # an input the graph does not use is dropped by the exporter
        probs = self.classify.run(None, {k: v for k, v in feed.items() if k in wanted})[0]
        return {"attention": att, "boxes": boxes, "probs": probs}

    def predict(self, image, boxes=None):
        r = self.analyse(image, boxes)
        ng = 1.0 - r["probs"][:, 0]
        j = int(ng.argmax()); k = 1 + int(r["probs"][j, 1:].argmax())
        is_defect = bool(ng[j] >= self.meta["threshold"])
        return {"label": self.meta["classes"][k] if is_defect else self.meta["classes"][0], "is_defect": is_defect,
                "score": float(ng[j]), "box": tuple(r["boxes"][j])}


def export_onnx(weights, out_dir, opset=17, check=True):
    """Write scan.onnx, classify.onnx and hyfocus.json; then compare the ONNX result with PyTorch on a test image."""
    model, extra = load_model(weights)
    os.makedirs(out_dir, exist_ok=True)
    c, n, cc = model.crop, model.crop // model.detail.stride, model.strided.out_channels

    def export(module, args, name, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:                                                 # newer PyTorch: ask for the TorchScript-based exporter
                torch.onnx.export(module, args, os.path.join(out_dir, name), opset_version=opset, dynamo=False, **kw)
            except TypeError:                                    # older PyTorch has no `dynamo` argument
                torch.onnx.export(module, args, os.path.join(out_dir, name), opset_version=opset, **kw)

    export(_Scan(model).eval(), (torch.zeros(1, 1, 256, 256),), "scan.onnx", input_names=["image"],
           output_names=["attention", "context"], dynamic_axes={"image": {2: "height", 3: "width"}})
    export(_Classify(model).eval(), (torch.zeros(2, 1, c, c), torch.ones(2, 1, n, n) * 0.5, torch.zeros(2, cc)), "classify.onnx",
           input_names=["crops", "det_share", "z_ctx"], output_names=["probs"],
           dynamic_axes={"crops": {0: "boxes"}, "det_share": {0: "boxes"}, "z_ctx": {0: "boxes"}})
    meta = {"classes": extra["classes"], "threshold": extra.get("thresholds", {}).get("fused", {}).get("accuracy", 0.5),
            "thresholds": extra.get("thresholds", {}).get("fused", {}), "topk": extra.get("topk", 3), "crop": c,
            "detail_stride": model.detail.stride, "rest_weight": model.rest_weight,
            "input": "grey image, values 0..255, float32, shape [1, 1, H, W] with H and W multiples of 16 (reflect-pad bottom and right)"}
    with open(os.path.join(out_dir, "hyfocus.json"), "w") as f:
        json.dump(meta, f, indent=1)
    msg = f"wrote {out_dir}/scan.onnx, classify.onnx, hyfocus.json"
    if check:
        from .synth import make_image
        worst = 0.0
        for seed, size in ((1, 512), (2, 400)):                 # the second size is not a multiple of 16 and needs padding
            img = make_image(np.random.default_rng(seed), size, "particle")["image"]
            ref = analyse(model, img, meta["topk"])
            got = OnnxHyFocus(out_dir).analyse(img)
            same_boxes = [tuple(b) for b in ref["boxes"]] == [tuple(b) for b in got["boxes"]]
            if not same_boxes:
                raise RuntimeError("ONNX check failed: different boxes")
            worst = max(worst, float(np.abs(ref["probs"]["fused"] - got["probs"]).max()), float(np.abs(ref["attention"] - got["attention"]).max()))
        if worst > 1e-3:
            raise RuntimeError(f"ONNX check failed: largest difference {worst:.2e}")
        msg += f"; ONNX and PyTorch agree (largest difference {worst:.1e})"
    return msg
