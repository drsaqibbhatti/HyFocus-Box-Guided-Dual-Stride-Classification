"""Tests. Run with:  pytest -q"""
import csv
import os

import cv2
import numpy as np
import pytest
import torch

from hyfocus import metrics
from hyfocus.boxes import box_target, cell_share, contains, crop_origin, iou, jitter_box, overlap, propose
from hyfocus.data import ImageSet, WindowSampler, _dihedral, class_list, read_labels
from hyfocus.infer import analyse, decide, pad_image
from hyfocus.loss import attention_loss, hyfocus_loss
from hyfocus.model import HyFocusNet, box_weighted_pool, load_model, save_model
from hyfocus.synth import CLASSES, FAMILIES, build_dataset, make_image
from hyfocus.train import make_crops

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------------ synthetic images
def test_synthetic_image_is_reproducible():
    a = make_image(np.random.default_rng(3), 256, "bridge", "lines")
    b = make_image(np.random.default_rng(3), 256, "bridge", "lines")
    assert np.array_equal(a["image"], b["image"]) and a["box"] == b["box"]


@pytest.mark.parametrize("family", FAMILIES)
def test_every_class_has_a_small_box_inside_the_image(family):
    for k, label in enumerate(CLASSES):
        t = make_image(np.random.default_rng([5, k]), 256, label, family)
        assert t["image"].shape == (256, 256) and t["image"].dtype == np.uint8
        if label == "ok":
            assert t["box"] is None
        else:
            x0, y0, x1, y1 = t["box"]
            assert 0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256
            assert 6 <= x1 - x0 <= 48 and 6 <= y1 - y0 <= 48


def test_defect_is_small_compared_with_the_image():
    areas = []
    for k in range(20):
        t = make_image(np.random.default_rng([9, k]), 512, CLASSES[1 + k % 5])
        areas.append((t["box"][2] - t["box"][0]) * (t["box"][3] - t["box"][1]) / 512 ** 2)
    assert max(areas) < 0.01                                   # every box is under 1 % of the image area


# ------------------------------------------------------------------------------------------------ boxes
def test_cell_share_is_the_covered_fraction():
    s = cell_share((4, 4, 12, 8), (0, 0), (4, 4), 4)
    assert s[1, 1] == 1 and s[1, 2] == 1 and s.sum() == 2
    s = cell_share((2, 0, 6, 4), (0, 0), (2, 2), 4)            # half of two cells
    assert np.allclose(s, [[0.5, 0.5], [0, 0]])
    s = cell_share((13, 21, 40, 30), (0, 0), (16, 16), 4)
    assert np.isclose(s.sum() * 16, 27 * 9)                    # the shares add up to the box area
    s = cell_share((20, 20, 30, 30), (16, 16), (4, 4), 4)      # region with an origin
    assert np.isclose(s.sum() * 16, 100) and s[0, 0] == 0


def test_box_target_marks_every_touched_cell():
    t = box_target([(5, 5, 9, 9)], (4, 4), 4)
    assert t.sum() == 4 and t[1:3, 1:3].all()
    assert box_target([], (4, 4), 4).sum() == 0


def test_crop_origin_is_aligned_and_inside():
    for c in [(0, 0), (500, 3), (250.3, 249.9), (511, 511)]:
        x, y = crop_origin(c, 64, 512, 512)
        assert x % 4 == 0 and y % 4 == 0 and 0 <= x <= 448 and 0 <= y <= 448
    assert crop_origin((256, 256), 64, 512, 512) == (224, 224)


def test_propose_returns_the_strongest_separate_regions():
    a = np.zeros((64, 64), np.float32)
    a[10:12, 20:23] = 0.9; a[40:42, 50:52] = 0.6; a[11, 21] = 0.95
    props = propose(a, 3, 4)
    assert len(props) == 3 and props[0][0] > props[1][0] > props[2][0]
    assert props[0][1] == (80, 40, 92, 48) and props[1][1] == (200, 160, 208, 168)
    assert overlap(props[0][1], props[1][1]) == 0 and overlap(props[2][1], props[0][1]) == 0
    one = propose(np.pad(np.ones((1, 1), np.float32), 8), 1, 4)[0][1]      # a single cell still gives an 8-pixel box
    assert one[2] - one[0] == 8 and one[3] - one[1] == 8


def test_jittered_box_stays_close():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert iou(jitter_box((100, 100, 112, 110), rng), (100, 100, 112, 110)) > 0.3


# ------------------------------------------------------------------------------------------------ box-weighted pooling
def test_box_gets_its_share_of_the_weight_whatever_its_size():
    feat = torch.zeros(2, 1, 16, 16)
    share = torch.zeros(2, 1, 16, 16)
    share[0, 0, 3:5, 3:5] = 1                                  # small box
    share[1, 0, 2:12, 2:12] = 1                                # large box
    feat[share > 0] = 1.0                                      # feature = 1 inside the box, 0 outside
    out = box_weighted_pool(feat, share, 0.2)
    assert torch.allclose(out, torch.full((2, 1), 0.8))


def test_pooling_edge_cases():
    feat = torch.rand(1, 4, 8, 8)
    none, full = torch.zeros(1, 1, 8, 8), torch.ones(1, 1, 8, 8)
    plain = feat.mean((2, 3))
    assert torch.allclose(box_weighted_pool(feat, none, 0.2), plain, atol=1e-5)       # no box: plain average
    assert torch.allclose(box_weighted_pool(feat, full, 0.2), plain, atol=1e-5)       # everything is box
    half = torch.zeros(1, 1, 8, 8); half[..., :4] = 1
    assert torch.allclose(box_weighted_pool(feat, half, None), plain, atol=1e-5)      # weighting switched off
    assert torch.allclose(box_weighted_pool(feat, half, 0.0), feat[..., :4].mean((2, 3)), atol=1e-5)   # box only


# ------------------------------------------------------------------------------------------------ data
def _tiny_dataset(root, size=256):
    return build_dataset(str(root), train=3, val=2, test=2, ok_train=5, ok_val=3, ok_test=3, size=size, seed=1)


def test_dataset_files_and_label_format(tmp_path):
    counts = _tiny_dataset(tmp_path)
    assert counts == {"train": 20, "val": 13, "test": 13}
    recs = read_labels(str(tmp_path), "train")
    assert len(recs) == 20 and class_list(recs) == CLASSES
    for r in recs:
        assert os.path.exists(tmp_path / "train" / "images" / r["file"])
        assert (len(r["boxes"]) == 0) == (r["label"] == "ok")


def test_several_boxes_per_image_and_conflicting_labels(tmp_path):
    os.makedirs(tmp_path / "train" / "images")
    for name in ("a.png", "b.png"):
        cv2.imwrite(str(tmp_path / "train" / "images" / name), np.full((300, 280), 128, np.uint8))
    rows = [["a.png", "pit", 10, 10, 20, 20], ["a.png", "pit", 100, 50, 110, 62], ["b.png", "ok", "", "", "", ""]]
    with open(tmp_path / "train" / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([["file", "label", "x0", "y0", "x1", "y1"]] + rows)
    d = ImageSet(str(tmp_path), "train")
    assert d.classes == ["ok", "pit"] and d.boxes[0].shape == (2, 4) and d.boxes[1].shape == (0, 4)
    with open(tmp_path / "train" / "labels.csv", "a", newline="") as f:
        csv.writer(f).writerow(["a.png", "scratch", 1, 1, 9, 9])
    with pytest.raises(ValueError):
        ImageSet(str(tmp_path), "train")


def test_flips_move_the_box_with_the_defect():
    rng = np.random.default_rng(0)
    win = np.zeros((64, 64), np.uint8); win[10:20, 30:50] = 255
    for _ in range(30):
        w, b = _dihedral(win, np.array([[30, 10, 50, 20]], np.float32), rng)
        x0, y0, x1, y1 = b[0].astype(int)
        assert w[y0:y1, x0:x1].min() == 255 and w.sum() == 255 * 200


def test_windows_hold_the_defect_at_changing_places(tmp_path):
    build_dataset(str(tmp_path), train=4, val=1, test=1, ok_train=4, ok_val=1, ok_test=1, size=384, seed=2)
    data = ImageSet(str(tmp_path), "train", min_side=256)
    sampler = WindowSampler(data, 256, p_defect=0.7, augment=True, seed=0)
    wins, boxes, labels = sampler.sample(60)
    assert wins.shape == (60, 256, 256)
    centres = []
    for b, y in zip(boxes, labels):
        assert (len(b) > 0) == (y > 0)
        if len(b):
            assert contains((0, 0, 256, 256), b[0])
            centres.append(((b[0][0] + b[0][2]) / 2, (b[0][1] + b[0][3]) / 2))
    assert np.std(np.array(centres), 0).min() > 30             # not always in the middle of the window


# ------------------------------------------------------------------------------------------------ model
def test_model_shapes_for_any_image_size():
    m = HyFocusNet(6).eval()
    with torch.no_grad():
        for h, w in ((256, 256), (320, 448)):
            out = m.scan(torch.zeros(1, 1, h, w))
            assert out["att"].shape == (1, 1, h // 4, w // 4) and out["ctx"].shape == (1, 96, h // 16, w // 16)
        logits = m.classify(torch.zeros(3, 1, 64, 64), out["ctx"].expand(3, -1, -1, -1), torch.rand(3, 1, 20, 28), torch.rand(3, 1, 16, 16))
    assert all(logits[k].shape == (3, 6) for k in ("fused", "ctx", "det"))
    assert m.ctx_stride == 16 and m.detail.stride == 4          # a lot of stride on the image, little on the box


def test_training_crops_have_the_right_class_and_place():
    m, rng = HyFocusNet(6), np.random.default_rng(0)
    x = torch.zeros(2, 1, 256, 256)
    gt = np.array([[100, 120, 112, 130]], np.float32)
    att = np.zeros((2, 64, 64), np.float32)
    att[0, 50, 50] = 0.9                                       # a false peak far from the defect
    att[1, 10, 10] = 0.8
    crops, index, ctx_share, det_share, cls, stats = make_crops(x, [gt, np.zeros((0, 4), np.float32)], [3, 0], att, m, rng, p_own_box=0.0)
    assert crops.shape == (4, 1, 64, 64) and index.tolist() == [0, 0, 1, 1] and cls.tolist() == [3, 0, 0, 0]
    assert ctx_share.shape == (4, 1, 16, 16) and det_share.shape == (4, 1, 16, 16)
    assert float(det_share[0].sum()) > 0 and float(ctx_share[0].sum()) > 0
    assert stats["hard_negatives"] == 2 and stats["defect_windows"] == 1 and stats["found"] == 0
    att[0, 31, 26] = 1.0                                       # now the attention finds the defect
    *_, cls, stats = make_crops(x, [gt, np.zeros((0, 4), np.float32)], [3, 0], att, m, rng, p_own_box=1.0)
    assert stats["found"] == 1 and stats["own_box"] == 1 and cls.tolist() == [3, 0, 0, 0]


def test_a_few_steps_reduce_the_loss():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = HyFocusNet(3, widths=(16, 32, 32), detail_widths=(16, 16, 32))
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    x = torch.randn(4, 1, 128, 128) * 0.3
    boxes = [np.array([[40, 40, 52, 50]], np.float32), np.zeros((0, 4), np.float32)] * 2
    for b in (0, 2):
        x[b, :, 40:50, 40:52] += 3.0
    labels = [1, 0, 1, 0]
    target = torch.from_numpy(np.stack([box_target(b, (32, 32), 4) for b in boxes]))[:, None]
    losses = []
    for _ in range(25):
        m.train()
        out = m.scan(x)
        att = torch.sigmoid(out["att"]).detach().numpy()[:, 0]
        crops, index, cs, ds, cls, _ = make_crops(x, boxes, labels, att, m, rng)
        loss, _ = hyfocus_loss(out["att"], target, m.classify(crops, out["ctx"][index], cs, ds), cls)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
    assert np.mean(losses[-5:]) < 0.6 * np.mean(losses[:5])


def test_attention_loss_prefers_the_right_map():
    target = torch.zeros(1, 1, 16, 16); target[..., 4:6, 4:6] = 1
    good = (target * 2 - 1) * 6.0
    assert attention_loss(good, target) < 0.1 < 1.0 < attention_loss(-good, target)
    assert attention_loss(torch.full_like(target, -6.0), torch.zeros_like(target)) < 0.01     # an image without a box


def test_save_and_load_give_the_same_answer(tmp_path):
    torch.manual_seed(1)
    m = HyFocusNet(4).eval()
    path = str(tmp_path / "m.pt")
    save_model(m, path, {"classes": ["ok", "a", "b", "c"], "thresholds": {"fused": {"accuracy": 0.4, "low_escape": 0.6}}, "topk": 2})
    m2, extra = load_model(path)
    img = make_image(np.random.default_rng(0), 256, "pit")["image"]
    a, b = analyse(m, img, 2), analyse(m2, img, 2)
    assert a["boxes"] == b["boxes"] and np.allclose(a["probs"]["fused"], b["probs"]["fused"], atol=1e-6)
    assert extra["classes"][0] == "ok" and extra["thresholds"]["fused"]["low_escape"] == 0.6


def test_inference_on_an_odd_size_and_with_given_boxes():
    m = HyFocusNet(6).eval()
    img = make_image(np.random.default_rng(4), 384, "scratch")["image"][:300, :333]
    assert pad_image(img, 16, 64).shape == (304, 336)
    r = analyse(m, img, 3)
    assert r["attention"].shape == (75, 84) and len(r["boxes"]) == 3
    for b in r["boxes"]:
        assert 0 <= b[0] < b[2] <= 336 and 0 <= b[1] < b[3] <= 304
    assert np.allclose(r["probs"]["fused"].sum(1), 1, atol=1e-5)
    r = analyse(m, img, 3, boxes=[(40, 50, 60, 66)])
    assert r["boxes"] == [(40.0, 50.0, 60.0, 66.0)] and r["probs"]["fused"].shape == (1, 6)


def test_decide_takes_the_most_suspicious_box():
    probs = np.array([[0.9, 0.05, 0.05], [0.2, 0.1, 0.7], [0.5, 0.4, 0.1]])
    score, cls, j = decide(probs)
    assert np.isclose(score, 0.8) and cls == 2 and j == 1


# ------------------------------------------------------------------------------------------------ metrics
def test_escape_overkill_and_accuracy():
    y = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    score = np.array([0.1, 0.2, 0.7, 0.1, 0.9, 0.3, 0.8, 0.6])
    cls = np.array([1, 2, 1, 1, 1, 1, 1, 2])
    m = metrics.summary(y, score, cls, 0.5, ["ok", "a", "b"])
    assert m["overkill"] == 0.25 and m["escape"] == 0.25        # one of four each
    assert m["accuracy"] == 5 / 8 and m["defect_class_accuracy"] == 0.75
    assert m["confusion"] == [[3, 1, 0], [1, 1, 0], [0, 1, 1]]
    assert metrics.threshold_for_overkill(y, score, 0.0) > 0.7
    assert 0.2 < metrics.best_threshold(y, score, cls) <= 0.6


def test_auroc():
    assert metrics.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert metrics.auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert metrics.auroc([0.1], [0.9]) == 0.0


# ------------------------------------------------------------------------------------------------ whole pipeline
def test_pipeline_runs_end_to_end(tmp_path):
    from hyfocus.cli import main
    data, run = str(tmp_path / "data"), str(tmp_path / "run")
    main(["gen-data", "--out", data, "--train", "4", "--val", "2", "--test", "2", "--ok-train", "6", "--ok-val", "3", "--ok-test", "3", "--size", "256"])
    main(["train", "--data", data, "--out", run, "--iters", "12", "--batch", "4", "--eval-every", "12", "--threads", "1"])
    assert os.path.exists(os.path.join(run, "hyfocus.pt")) and os.path.exists(os.path.join(run, "history.json"))
    main(["eval", "--data", data, "--weights", os.path.join(run, "hyfocus.pt"), "--out", os.path.join(run, "test.json")])
    main(["eval", "--data", data, "--weights", os.path.join(run, "hyfocus.pt"), "--label-boxes"])
    main(["predict", "--weights", os.path.join(run, "hyfocus.pt"), "--input", os.path.join(data, "test", "images"), "--out", os.path.join(run, "pred")])
    with open(os.path.join(run, "pred", "predictions.csv")) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 13 and all(r["label"] in CLASSES for r in rows)
    assert len([p for p in os.listdir(os.path.join(run, "pred")) if p.endswith("_hyfocus.png")]) == 13


def test_onnx_matches_pytorch(tmp_path):
    pytest.importorskip("onnxruntime"); pytest.importorskip("onnx")
    from hyfocus.export import OnnxHyFocus, export_onnx
    torch.manual_seed(0)
    m = HyFocusNet(6).eval()
    path = str(tmp_path / "m.pt")
    save_model(m, path, {"classes": CLASSES, "thresholds": {"fused": {"accuracy": 0.5, "low_escape": 0.7}}, "topk": 3})
    msg = export_onnx(path, str(tmp_path / "onnx"))
    assert "agree" in msg
    img = make_image(np.random.default_rng(8), 320, "bridge")["image"]
    ref, got = analyse(m, img, 3), OnnxHyFocus(str(tmp_path / "onnx")).analyse(img)
    assert [tuple(b) for b in ref["boxes"]] == [tuple(b) for b in got["boxes"]]
    assert np.abs(ref["probs"]["fused"] - got["probs"]).max() < 1e-4


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, "pretrained", "hyfocus.pt")), reason="no shipped model")
def test_shipped_model_classifies_fresh_synthetic_images():
    from hyfocus.api import HyFocus
    clf = HyFocus.load(os.path.join(REPO, "pretrained", "hyfocus.pt"))
    right = found = n_def = 0
    for k in range(30):
        t = make_image(np.random.default_rng([2027, k]), 512, CLASSES[k % 6], FAMILIES[k % 3])
        r = clf.predict(t["image"])
        right += r.label == t["label"]
        if t["box"]:
            n_def += 1; found += overlap(r.box, t["box"]) > 0
    assert right >= 24 and found >= 0.8 * n_def


def test_yolo_labels_convert_to_the_csv_format(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("yolo_to_csv", os.path.join(REPO, "scripts", "yolo_to_csv.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    img_dir, lab_dir = tmp_path / "train" / "images", tmp_path / "yolo"
    os.makedirs(img_dir); os.makedirs(lab_dir)
    for name in ("a.png", "b.png", "c.png"):
        cv2.imwrite(str(img_dir / name), np.zeros((200, 400), np.uint8))
    (lab_dir / "a.txt").write_text("1 0.5 0.5 0.1 0.2\n")              # one scratch box: 40 x 40 pixels in the middle
    (lab_dir / "c.txt").write_text("0 0.1 0.1 0.05 0.1\n1 0.6 0.6 0.05 0.1\n")   # two classes in one image: left out
    (tmp_path / "classes.txt").write_text("pit\nscratch\n")
    n, mixed = mod.convert(str(img_dir), str(lab_dir), str(tmp_path / "classes.txt"), str(tmp_path / "train" / "labels.csv"))
    assert n == 2 and mixed == ["c.png"]
    d = ImageSet(str(tmp_path), "train")
    assert d.classes == ["ok", "scratch"] and d.boxes[0].tolist() == [[180.0, 80.0, 220.0, 120.0]] and len(d.boxes[1]) == 0
