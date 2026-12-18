"""Synthetic inspection images for small-defect classification.

Every image made here is SYNTHETIC. The images imitate the look of patterned-surface inspection (line/space,
hole arrays, pad arrays), but they are drawn by this file and are not real product or customer images.

One image = one periodic pattern, ordinary process variation (edge roughness, slow width change, uneven
illumination, faint stains, grain, noise) and, for a defective image, exactly ONE small defect.

Classes
    ok        no defect
    bridge    extra pattern material that joins two neighbouring features
    open      pattern material missing: a broken line, a missing hole, a missing or half-missing pad
    particle  bright foreign blob with a shadow, anywhere on the image
    pit       dark round spot with a thin bright rim, anywhere on the image
    scratch   thin, slightly curved mark, bright or dark, crossing the pattern

The label of an image is its class plus one box (x0, y0, x1, y1), end-exclusive, around the pixels the defect
changed. The box is measured from the difference between the noise-free image with and without the defect.
"""
from __future__ import annotations

import csv
import json
import os

import cv2
import numpy as np

CLASSES = ["ok", "bridge", "open", "particle", "pit", "scratch"]
FAMILIES = ["lines", "holes", "pads"]
SOFT = 0.6          # edge softness of the material map, pixels


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _field(rng, size, cell, amp):
    """Smooth random field, zero mean, standard deviation `amp`; `cell` is the correlation length in pixels."""
    n = int(np.ceil(size / cell)) + 3
    f = cv2.resize(rng.standard_normal((n, n)).astype(np.float32), (n * cell, n * cell), interpolation=cv2.INTER_CUBIC)
    oy, ox = rng.integers(0, cell, 2)
    f = f[oy:oy + size, ox:ox + size]
    return (amp * (f - f.mean()) / (f.std() + 1e-6)).astype(np.float32)


def _capsule(u, v, a, b, r):
    """Signed distance to the segment a-b thickened by r (negative inside)."""
    pu, pv, bu, bv = u - a[0], v - a[1], b[0] - a[0], b[1] - a[1]
    h = np.clip((pu * bu + pv * bv) / (bu * bu + bv * bv + 1e-6), 0.0, 1.0)
    return np.hypot(pu - bu * h, pv - bv * h) - r


def _rbox(du, dv, half, rc):
    """Signed distance to a rounded square of half-size `half` and corner radius `rc`."""
    qx, qy = np.abs(du) - half + rc, np.abs(dv) - half + rc
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rc


class Layout:
    """One periodic pattern in rotated coordinates (u, v). `sdf` is negative inside the pattern material."""

    def __init__(self, family, rng, size):
        self.family, self.size, self.rng = family, size, rng
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        self.x, self.y = x, y
        if family == "lines":
            self.p = rng.uniform(10, 22); self.w = self.p * rng.uniform(0.40, 0.60)
            theta = rng.choice([0.0, np.pi / 2]) + np.deg2rad(rng.uniform(-3, 3))
            self.levels = (rng.uniform(0.58, 0.75), rng.uniform(0.22, 0.38), rng.uniform(0.08, 0.20))     # feature, background, edge
        elif family == "holes":
            self.p = rng.uniform(14, 26); self.r = self.p * rng.uniform(0.22, 0.32); self.hex = bool(rng.random() < 0.5)
            theta = np.deg2rad(rng.uniform(-8, 8))
            self.levels = (rng.uniform(0.12, 0.28), rng.uniform(0.50, 0.66), rng.uniform(0.10, 0.22))
        elif family == "pads":
            self.p = rng.uniform(20, 32); self.half = self.p * rng.uniform(0.26, 0.34); self.rc = self.half * rng.uniform(0.20, 0.45)
            theta = np.deg2rad(rng.uniform(-4, 4))
            self.levels = (rng.uniform(0.62, 0.80), rng.uniform(0.20, 0.36), rng.uniform(0.03, 0.12))
        else:
            raise ValueError(family)
        self.theta = theta; self.c, self.s = float(np.cos(theta)), float(np.sin(theta))
        self.off = rng.uniform(0, 64, 2)
        self.u = (x - size / 2) * self.c + (y - size / 2) * self.s + self.off[0]
        self.v = -(x - size / 2) * self.s + (y - size / 2) * self.c + self.off[1]
        # ordinary process variation: edge roughness (short range) and slow width change (long range), in pixels
        self.rough = _field(rng, size, 6, rng.uniform(0.20, 0.50)) + _field(rng, size, 96, rng.uniform(0.10, 0.35))
        self.material = _sig(-(self.sdf() + self.rough) / SOFT).astype(np.float32)

    def uv(self, x, y):
        return ((x - self.size / 2) * self.c + (y - self.size / 2) * self.s + self.off[0],
                -(x - self.size / 2) * self.s + (y - self.size / 2) * self.c + self.off[1])

    def sdf(self):
        u, v, p = self.u, self.v, self.p
        if self.family == "lines":
            return np.abs(np.mod(u, p) - p / 2) - self.w / 2
        if self.family == "holes":
            if not self.hex:
                return np.hypot(np.mod(u, p) - p / 2, np.mod(v, p) - p / 2) - self.r
            py = p * np.sqrt(3.0)
            da = np.hypot(np.mod(u, p) - p / 2, np.mod(v, py) - py / 2)
            db = np.hypot(np.mod(u + p / 2, p) - p / 2, np.mod(v + py / 2, py) - py / 2)
            return np.minimum(da, db) - self.r
        return _rbox(np.mod(u, p) - p / 2, np.mod(v, p) - p / 2, self.half, self.rc)

    def site(self, u0, v0):
        """Centre of the feature nearest to (u0, v0). For lines only the u coordinate is snapped."""
        p = self.p
        if self.family == "lines":
            return (np.floor(u0 / p) + 0.5) * p, v0
        if self.family == "holes" and self.hex:
            py = p * np.sqrt(3.0)
            a = ((np.floor(u0 / p) + 0.5) * p, (np.floor(v0 / py) + 0.5) * py)
            b = (np.round(u0 / p) * p, np.round(v0 / py) * py)
            return a if np.hypot(a[0] - u0, a[1] - v0) <= np.hypot(b[0] - u0, b[1] - v0) else b
        return (np.floor(u0 / p) + 0.5) * p, (np.floor(v0 / p) + 0.5) * p


# ---------------------------------------------------------------------------------------------------------- defects
def _bridge(lay, m, x0, y0):
    rng, u, v, p = lay.rng, lay.u, lay.v, lay.p
    su, sv = lay.site(*lay.uv(x0, y0))
    if lay.family == "lines":
        a, b = (su + lay.w / 2 - 1.0, sv), (su + p - lay.w / 2 + 1.0, sv + rng.uniform(-2, 2))
        r = rng.uniform(1.3, min(3.2, 0.30 * p))
    elif lay.family == "holes":
        phi = np.deg2rad(rng.choice([0, 60, 120, 180, 240, 300] if lay.hex else [0, 90, 180, 270]))
        a, b = (su, sv), (su + p * np.cos(phi), sv + p * np.sin(phi))
        r = float(np.clip(lay.r * rng.uniform(0.40, 0.75), 1.3, 3.2))
    else:
        du, dv = [(1, 0), (-1, 0), (0, 1), (0, -1)][rng.integers(4)]
        t = rng.uniform(-0.5, 0.5) * lay.half
        a = (su + du * (lay.half - 1.0) - dv * t, sv + dv * (lay.half - 1.0) + du * t)
        b = (su + du * (p - lay.half + 1.0) - dv * t, sv + dv * (p - lay.half + 1.0) + du * t)
        r = rng.uniform(1.3, 3.2)
    return np.maximum(m, _sig(-(_capsule(u, v, a, b, r) + 0.5 * lay.rough) / SOFT))


def _open(lay, m, x0, y0):
    rng, u, v = lay.rng, lay.u, lay.v
    su, sv = lay.site(*lay.uv(x0, y0))
    if lay.family == "lines":
        a, b = (su - lay.w / 2 - 1.5, sv), (su + lay.w / 2 + 1.5, sv + rng.uniform(-1.5, 1.5))
        cut = _sig(-(_capsule(u, v, a, b, rng.uniform(1.8, 3.5)) + 0.5 * lay.rough) / SOFT)
    elif lay.family == "holes":
        cut = _sig(-(np.hypot(u - su, v - sv) - (lay.r + 2.0)) / SOFT)
    else:
        cut = _sig(-(_rbox(u - su, v - sv, lay.half, lay.rc) - 2.0) / SOFT)
        if rng.random() < 0.5:                                   # only part of the pad is missing
            ang = rng.uniform(0, 2 * np.pi)
            cut = cut * _sig(((u - su) * np.cos(ang) + (v - sv) * np.sin(ang) - rng.uniform(-0.25, 0.15) * lay.half) / SOFT)
    return m * (1.0 - cut)


def _particle(lay, refl, x0, y0):
    rng, dx, dy = lay.rng, lay.x - x0, lay.y - y0
    rp, ang = rng.uniform(2.0, 5.0), np.arctan2(dy, dx)
    rad = rp * (1 + 0.22 * np.cos(2 * ang + rng.uniform(0, 6.28)) + 0.14 * np.cos(3 * ang + rng.uniform(0, 6.28)))
    blob = _sig((rad - np.hypot(dx, dy)) / SOFT)
    sx, sy = rng.uniform(1.0, 2.0, 2) * rng.choice([-1, 1], 2)
    shadow = np.clip(_sig((rad * 1.05 - np.hypot(dx - sx, dy - sy)) / SOFT) - blob, 0, 1)
    out = refl * (1 - blob) + rng.uniform(0.90, 1.0) * blob
    return out - 0.15 * shadow


def _pit(lay, refl, x0, y0):
    rng, dist = lay.rng, np.hypot(lay.x - x0, lay.y - y0)
    rq = rng.uniform(1.8, 4.0)
    core = _sig((rq - dist) / SOFT)
    rim = np.exp(-((dist - rq - 0.8) ** 2) / (2 * 0.7 ** 2))
    return refl * (1 - core) + rng.uniform(0.02, 0.10) * core + 0.14 * rim


def _scratch(lay, refl, x0, y0):
    rng = lay.rng
    while True:
        alpha = rng.uniform(0, np.pi)
        if lay.family != "lines":
            break
        d = abs(((alpha - (lay.theta + np.pi / 2)) + np.pi / 2) % np.pi - np.pi / 2)        # angle to the line direction
        if d > np.deg2rad(20):
            break
    length, sig, kappa = rng.uniform(14, 32), rng.uniform(0.8, 1.3), rng.uniform(-0.006, 0.006)
    a = (lay.x - x0) * np.cos(alpha) + (lay.y - y0) * np.sin(alpha)
    b = -(lay.x - x0) * np.sin(alpha) + (lay.y - y0) * np.cos(alpha)
    mark = np.exp(-((b - kappa * a * a) ** 2) / (2 * sig * sig)) * _sig((length / 2 - np.abs(a)) / 1.0)
    return refl + rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.42) * mark


GEOMETRIC = {"bridge": _bridge, "open": _open}
PHOTOMETRIC = {"particle": _particle, "pit": _pit, "scratch": _scratch}


# ---------------------------------------------------------------------------------------------------------- imaging
def _image(lay, material, photo=None, at=None, psf=0.9, illum=1.0):
    """Noise-free image of a material map. `photo` is an optional photometric defect applied before the blur."""
    feat, back, edge = lay.levels
    refl = back + (feat - back) * material
    if photo is not None:
        refl = photo(lay, refl, *at)
    img = cv2.GaussianBlur(refl.astype(np.float32), (0, 0), psf)
    ms = cv2.GaussianBlur(material, (0, 0), psf)
    grad = np.hypot(cv2.Sobel(ms, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ms, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    return (img + edge * np.minimum(grad * psf * 2.5, 1.0)) * illum


def make_image(rng, size=512, label=None, family=None, margin=24, max_box=48):
    """One synthetic image. Returns dict(image uint8 [size, size], label, box or None, meta)."""
    label = label or CLASSES[rng.integers(len(CLASSES))]
    family = family or FAMILIES[rng.integers(len(FAMILIES))]
    lay = Layout(family, rng, size)
    psf = rng.uniform(0.7, 1.1)
    yy, xx = (lay.y - size / 2) / size, (lay.x - size / 2) / size
    gx, gy = rng.uniform(-0.06, 0.06, 2)
    illum = (1.0 + gx * xx + gy * yy + _field(rng, size, 128, rng.uniform(0.01, 0.03))).astype(np.float32)
    stain = np.zeros((size, size), np.float32)
    if rng.random() < 0.3:                                       # faint, large, smooth stains: allowed, not a defect
        for _ in range(rng.integers(1, 3)):
            cx, cy, rs = rng.uniform(0, size), rng.uniform(0, size), rng.uniform(18, 45)
            stain += rng.choice([-1, 1]) * rng.uniform(0.03, 0.06) * np.exp(-((lay.x - cx) ** 2 + (lay.y - cy) ** 2) / (2 * rs * rs))
    clean = _image(lay, lay.material, psf=psf, illum=illum) + stain
    box, noise_free, tries = None, clean, 0
    while label != "ok":
        tries += 1
        if tries > 60:
            raise RuntimeError("could not place a visible defect")
        x0, y0 = rng.uniform(margin, size - margin, 2)
        if label in GEOMETRIC:
            cand = _image(lay, GEOMETRIC[label](lay, lay.material, x0, y0).astype(np.float32), psf=psf, illum=illum) + stain
        else:
            cand = _image(lay, lay.material, PHOTOMETRIC[label], (x0, y0), psf=psf, illum=illum) + stain
        diff = np.abs(cand - clean)
        peak = float(diff.max())
        if peak < 0.15 or int((diff > 0.08).sum()) < 8:          # the defect must be clearly visible
            continue
        ys, xs = np.where(diff > max(0.25 * peak, 0.03))
        bx = [int(xs.min()) - 1, int(ys.min()) - 1, int(xs.max()) + 2, int(ys.max()) + 2]
        for k in (0, 1):                                         # at least 6 pixels on each side
            short = 6 - (bx[k + 2] - bx[k])
            if short > 0:
                bx[k] -= short // 2; bx[k + 2] += short - short // 2
        if bx[0] < 4 or bx[1] < 4 or bx[2] > size - 4 or bx[3] > size - 4 or max(bx[2] - bx[0], bx[3] - bx[1]) > max_box:
            continue
        box, noise_free = tuple(bx), cand
        break
    grain = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), 1.0)
    grain *= rng.uniform(0.008, 0.018) / (grain.std() + 1e-6)
    sigma = rng.uniform(0.015, 0.035)
    noisy = noise_free + grain + sigma * np.sqrt(0.5 + np.clip(noise_free, 0, 1)) * rng.standard_normal((size, size)).astype(np.float32)
    gain, offset = rng.uniform(0.92, 1.06), rng.uniform(-0.02, 0.03)
    img = np.clip((noisy * gain + offset) * 255.0, 0, 255).astype(np.uint8)
    meta = {"family": family, "pitch": round(float(lay.p), 2), "noise": round(float(sigma), 4)}
    if box:
        meta["box_w"], meta["box_h"] = box[2] - box[0], box[3] - box[1]
    return {"image": img, "label": label, "box": box, "meta": meta}


# ---------------------------------------------------------------------------------------------------------- dataset
def build_split(root, split, n_defect, n_ok, size=512, seed=0, log=None):
    """Write <root>/<split>/images/*.png and <root>/<split>/labels.csv (file,label,x0,y0,x1,y1; box empty for ok)."""
    out = os.path.join(root, split)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    plan = [("ok", FAMILIES[i % len(FAMILIES)]) for i in range(n_ok)]
    for c in CLASSES[1:]:
        plan += [(c, FAMILIES[i % len(FAMILIES)]) for i in range(n_defect)]
    order = np.random.default_rng(seed).permutation(len(plan))
    rows, meta = [], {}
    for k, j in enumerate(order):
        label, family = plan[j]
        t = make_image(np.random.default_rng([seed, k]), size, label, family)
        name = f"{k:05d}.png"
        cv2.imwrite(os.path.join(out, "images", name), t["image"])
        rows.append([name, label] + (list(t["box"]) if t["box"] else ["", "", "", ""]))
        meta[name] = t["meta"]
        if log and (k + 1) % 200 == 0:
            log(f"  {split}: {k + 1}/{len(plan)}")
    with open(os.path.join(out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "label", "x0", "y0", "x1", "y1"]); w.writerows(rows)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f)
    return len(rows)


def build_dataset(root, train=300, val=50, test=120, ok_train=400, ok_val=150, ok_test=300, size=512, seed=2026, log=None):
    """Counts are images per defect class (train, val, test) and defect-free images (ok_*)."""
    counts = {"train": build_split(root, "train", train, ok_train, size, seed + 1, log),
              "val": build_split(root, "val", val, ok_val, size, seed + 2, log),
              "test": build_split(root, "test", test, ok_test, size, seed + 3, log)}
    with open(os.path.join(root, "README.txt"), "w") as f:
        f.write("SYNTHETIC inspection images made by hyfocus.synth. Not real product images.\n"
                "labels.csv: file,label,x0,y0,x1,y1 (box end-exclusive, empty for ok).\n" + json.dumps(counts) + "\n")
    return counts
