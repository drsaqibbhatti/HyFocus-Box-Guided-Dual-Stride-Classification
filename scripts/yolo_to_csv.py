#!/usr/bin/env python3
"""Convert YOLO box labels to the labels.csv that HyFocus reads.

    python scripts/yolo_to_csv.py --images data/mine/train/images --labels yolo/labels/train \
                                  --classes yolo/classes.txt --out data/mine/train/labels.csv

YOLO format: one .txt per image, one line per box: `class_id cx cy w h`, all relative to the image size (0..1).
classes.txt: one class name per line, in the order of the class ids.
An image without a .txt file, or with an empty one, becomes a defect-free image (label `ok`).
HyFocus expects one class per image: an image whose boxes have different classes is listed and left out.
"""
import argparse
import csv
import os

import cv2

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def convert(images, labels, classes, out, ok="ok"):
    with open(classes) as f:
        names = [line.strip() for line in f if line.strip()]
    rows, mixed = [], []
    for name in sorted(os.listdir(images)):
        if not name.lower().endswith(IMAGE_EXT):
            continue
        img = cv2.imread(os.path.join(images, name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        txt = os.path.join(labels, os.path.splitext(name)[0] + ".txt")
        boxes = []
        if os.path.exists(txt):
            with open(txt) as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 5:
                        c, cx, cy, bw, bh = int(p[0]), *(float(v) for v in p[1:5])
                        x0, y0 = max(int(round((cx - bw / 2) * w)), 0), max(int(round((cy - bh / 2) * h)), 0)
                        x1, y1 = min(int(round((cx + bw / 2) * w)), w), min(int(round((cy + bh / 2) * h)), h)
                        boxes.append((names[c], x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)))
        if not boxes:
            rows.append([name, ok, "", "", "", ""])
        elif len({b[0] for b in boxes}) > 1:
            mixed.append(name)
        else:
            rows += [[name, b[0], b[1], b[2], b[3], b[4]] for b in boxes]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="") as f:
        w_ = csv.writer(f); w_.writerow(["file", "label", "x0", "y0", "x1", "y1"]); w_.writerows(rows)
    return len({r[0] for r in rows}), mixed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--classes", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--ok", default="ok", help="name of the defect-free class")
    a = ap.parse_args()
    n, mixed = convert(a.images, a.labels, a.classes, a.out, a.ok)
    print(f"wrote {a.out}: {n} images")
    if mixed:
        print(f"left out {len(mixed)} images with boxes of different classes: " + ", ".join(mixed[:10]) + (" ..." if len(mixed) > 10 else ""))
