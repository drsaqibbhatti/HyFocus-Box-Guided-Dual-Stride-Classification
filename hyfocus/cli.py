"""Command line.

    hyfocus gen-data --out data/sdc                                   make the synthetic dataset
    hyfocus train    --data data/sdc --out runs/hyfocus               train, choose thresholds on validation, save hyfocus.pt
    hyfocus eval     --data data/sdc --weights runs/hyfocus/hyfocus.pt [--split test] [--label-boxes]
    hyfocus predict  --weights runs/hyfocus/hyfocus.pt --input image_or_folder --out out
    hyfocus demo     --weights pretrained/hyfocus.pt --out demo       fresh synthetic images, classified and drawn
    hyfocus export   --weights pretrained/hyfocus.pt --out onnx       two ONNX graphs + a check against PyTorch
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
import torch
import yaml

from . import viz
from .api import HyFocus, to_grey
from .data import ImageSet
from .evaluate import EXITS, choose_thresholds, collect, one_line, report
from .model import HyFocusNet, count_parameters, load_model, save_model
from .synth import CLASSES, FAMILIES, build_dataset, make_image
from .train import fit

DEFAULTS = dict(iters=3000, batch=8, window=256, crop=64, lr=2e-3, weight_decay=1e-4, p_defect=0.6, p_own_box=0.5,
                rest_weight=0.2, widths=[32, 64, 96], detail_widths=[16, 32, 64], detail_strides=[1, 2, 2], topk=3,
                eval_every=500, overkill_limit=0.02, ok_class="ok", cache=True, seed=0, threads=0)
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _config(args):
    cfg = dict(DEFAULTS)
    if getattr(args, "config", None):
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f) or {})
    for k in DEFAULTS:
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    return cfg


def cmd_gen(a):
    print(build_dataset(a.out, a.train, a.val, a.test, a.ok_train, a.ok_val, a.ok_test, a.size, a.seed, log=print))


def cmd_train(a):
    cfg = _config(a)
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    os.makedirs(a.out, exist_ok=True)
    train = ImageSet(a.data, "train", ok=cfg["ok_class"], cache=cfg["cache"], min_side=cfg["window"], log=print)
    val = ImageSet(a.data, "val", classes=train.classes, ok=cfg["ok_class"], cache=cfg["cache"], log=print)
    model = HyFocusNet(len(train.classes), cfg["widths"], cfg["detail_widths"], cfg["detail_strides"], cfg["crop"], cfg["rest_weight"])
    weight = "no box weighting (plain average)" if cfg["rest_weight"] is None else f"the box gets {100 * (1 - cfg['rest_weight']):.0f} % of the pooling weight"
    print(f"HyFocus-Net: {count_parameters(model) / 1e6:.2f} M parameters; strided path stride {model.ctx_stride}, "
          f"low-stride path stride {model.detail.stride} on a {cfg['crop']} x {cfg['crop']} crop; {weight}")
    hist = fit(model, train, val, iters=cfg["iters"], batch=cfg["batch"], window=cfg["window"], lr=cfg["lr"], weight_decay=cfg["weight_decay"],
               p_defect=cfg["p_defect"], p_own_box=cfg["p_own_box"], topk=cfg["topk"], eval_every=cfg["eval_every"], seed=cfg["seed"])
    res = collect(model, val, cfg["topk"])
    th = choose_thresholds(res, cfg["overkill_limit"])
    rep = report(res, th, train.classes)
    extra = {"classes": train.classes, "thresholds": th, "topk": cfg["topk"], "config": cfg,
             "val": {k: rep["fused"][k] for k in ("accuracy", "macro_f1", "escape", "overkill")}}
    save_model(model, os.path.join(a.out, "hyfocus.pt"), extra)
    with open(os.path.join(a.out, "history.json"), "w") as f:
        json.dump({"history": hist, "thresholds": th, "val": rep, "config": cfg}, f, indent=1)
    print(f"saved {a.out}/hyfocus.pt   threshold {th['fused']['accuracy']:.3f}   validation: {one_line(rep)}")


def cmd_eval(a):
    if a.threads:
        torch.set_num_threads(a.threads)
    model, extra = load_model(a.weights)
    data = ImageSet(a.data, a.split, classes=extra["classes"], ok=extra["classes"][0], log=print)
    res = collect(model, data, extra.get("topk", 3), label_boxes=a.label_boxes, log=print)
    rep = report(res, extra["thresholds"], extra["classes"])
    for e, name in zip(EXITS, ("both paths (the model)", "strided path only", "low-stride path only")):
        print(f"{name:24s} {one_line(rep, e)}")
    m = rep["fused"]
    print("recall per class: " + "  ".join(f"{c} {m['recall'][c]:.3f}" for c in extra["classes"]))
    print(f"at the low-escape threshold {m['at_low_escape']['threshold']:.3f}: escape {m['at_low_escape']['escape']:.3f}  overkill {m['at_low_escape']['overkill']:.3f}")
    print("confusion matrix (rows = label, columns = prediction):")
    print("          " + " ".join(f"{c[:8]:>8s}" for c in extra["classes"]))
    for c, row in zip(extra["classes"], m["confusion"]):
        print(f"{c[:8]:>8s}  " + " ".join(f"{v:8d}" for v in row))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=1)


def _images(path):
    if os.path.isdir(path):
        return sorted(p for p in glob.glob(os.path.join(path, "*")) if p.lower().endswith(IMAGE_EXT))
    return [path]


def cmd_predict(a):
    if a.threads:
        torch.set_num_threads(a.threads)
    clf = HyFocus.load(a.weights, a.threshold, a.mode)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in _images(a.input):
        img = to_grey(p)
        r = clf.predict(img)
        stem = os.path.splitext(os.path.basename(p))[0]
        rows.append([os.path.basename(p), r.label, f"{r.score:.4f}"] + ([int(v) for v in r.box] if r.is_defect else ["", "", "", ""]))
        if not a.no_images:
            cv2.imwrite(os.path.join(a.out, stem + "_hyfocus.png"), viz.draw(img, r))
        print(f"{os.path.basename(p)}: {r.label}  score {r.score:.3f}" + (f"  box {tuple(int(v) for v in r.box)}" if r.is_defect else ""))
    with open(os.path.join(a.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "label", "score", "x0", "y0", "x1", "y1"]); w.writerows(rows)
    print(f"wrote {os.path.join(a.out, 'predictions.csv')} (threshold {clf.threshold:.3f})")


def cmd_demo(a):
    clf = HyFocus.load(a.weights)
    os.makedirs(a.out, exist_ok=True)
    rng, panels = np.random.default_rng(a.seed), []
    for i, c in enumerate(CLASSES):
        t = make_image(rng, a.size, c, FAMILIES[i % len(FAMILIES)])
        r = clf.predict(t["image"])
        panels.append(viz.draw(t["image"], r, t["box"], c, 384))
        print(f"label {c:9s} -> predicted {r.label:9s} score {r.score:.3f}   labelled box {t['box']}   model box {tuple(int(v) for v in r.box)}")
    rows = [np.concatenate(panels[i:i + 2], 1) for i in range(0, len(panels), 2)]
    cv2.imwrite(os.path.join(a.out, "demo.png"), np.concatenate(rows, 0))
    print("wrote", os.path.join(a.out, "demo.png"), "(SYNTHETIC images; green = labelled box, red = defect called at the model's box, yellow = called defect-free)")


def cmd_export(a):
    from .export import export_onnx
    print(export_onnx(a.weights, a.out))


def main(argv=None):
    p = argparse.ArgumentParser(prog="hyfocus", description="HyFocus: box-guided, dual-stride classification of images with a very small defect")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-data"); g.add_argument("--out", required=True)
    for k, v in (("train", 300), ("val", 50), ("test", 120), ("ok-train", 400), ("ok-val", 150), ("ok-test", 300), ("size", 512), ("seed", 2026)):
        g.add_argument("--" + k, type=int, default=v)                # train / val / test: images per defect class
    g.set_defaults(fn=cmd_gen)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True); t.add_argument("--config")
    for k, v in DEFAULTS.items():
        if isinstance(v, (int, float, str)) and not isinstance(v, bool):
            t.add_argument("--" + k.replace("_", "-"), dest=k, type=type(v), default=None)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval"); e.add_argument("--data", required=True); e.add_argument("--weights", required=True); e.add_argument("--split", default="test")
    e.add_argument("--label-boxes", action="store_true", help="classify defective images at their labelled boxes instead of the model's own boxes")
    e.add_argument("--out"); e.add_argument("--threads", type=int, default=0); e.set_defaults(fn=cmd_eval)
    r = sub.add_parser("predict"); r.add_argument("--weights", required=True); r.add_argument("--input", required=True); r.add_argument("--out", required=True)
    r.add_argument("--threshold", type=float); r.add_argument("--mode", default="accuracy", choices=["accuracy", "low_escape"])
    r.add_argument("--no-images", action="store_true"); r.add_argument("--threads", type=int, default=0); r.set_defaults(fn=cmd_predict)
    d = sub.add_parser("demo"); d.add_argument("--weights", required=True); d.add_argument("--out", default="demo")
    d.add_argument("--seed", type=int, default=11); d.add_argument("--size", type=int, default=512); d.set_defaults(fn=cmd_demo)
    x = sub.add_parser("export"); x.add_argument("--weights", required=True); x.add_argument("--out", default="onnx"); x.set_defaults(fn=cmd_export)
    a = p.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
