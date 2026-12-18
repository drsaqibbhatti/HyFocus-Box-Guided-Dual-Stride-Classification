"""Training.

One step:
  1. cut windows from the training images (a defect window holds a labelled defect at a random place);
  2. strided path on the windows -> attention map; attention loss against the labelled boxes;
  3. boxes to classify, one or two per window:
       - the labelled defect (class = its class), pooled with the labelled box moved a little, or with the model's
         own box when it already finds the defect, so the classifier sees the kind of box it will get at inference;
       - the model's strongest false region (class = defect-free). These are exactly the regions the classifier
         has to reject on defect-free images later;
       - on a clean window, one random region (class = defect-free);
  4. low-stride path on the full-resolution crops, box-weighted pooling, class loss on the three exits.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .boxes import box_target, cell_share, contains, crop_origin, jitter_box, overlap, propose
from .data import WindowSampler, photometric
from .evaluate import choose_thresholds, collect, report
from .loss import hyfocus_loss


def make_crops(x, boxes, labels, att, model, rng, p_own_box=0.5, shift=12.0):
    """Boxes to classify for a batch of windows.

    x       float32 [B, 1, S, S] network input (already normalised)
    boxes   list of [n, 4] labelled boxes per window (the chosen defect first), window pixels
    labels  [B] class of each window (0 = clean window)
    att     float [B, S/4, S/4] current attention map (no gradient)
    Returns crops [N, 1, c, c], window index [N], ctx_share [N, 1, S/16, S/16], det_share [N, 1, c/s, c/s],
            class [N], and counters for the log.
    """
    crop, ds, s = model.crop, model.detail.stride, x.shape[-1]
    n_ctx, n_det = s // model.ctx_stride, crop // ds
    crops, index, ctx_share, det_share, cls = [], [], [], [], []
    stats = {"defect_windows": 0, "found": 0, "own_box": 0, "hard_negatives": 0}

    def add(b, box, center, label):
        ox, oy = crop_origin(center, crop, s, s)
        crops.append(x[b, :, oy:oy + crop, ox:ox + crop]); index.append(b); cls.append(label)
        det_share.append(cell_share(box, (ox, oy), (n_det, n_det), ds))
        ctx_share.append(cell_share(box, (0, 0), (n_ctx, n_ctx), model.ctx_stride))

    for b in range(x.shape[0]):
        props = propose(att[b], 4, model.att_stride)
        gts = boxes[b]
        if len(gts):
            gt = gts[0]; stats["defect_windows"] += 1
            chosen = None
            hit = [pb for _, pb in props if overlap(pb, gt) > 0]
            stats["found"] += bool(hit)
            if hit and rng.random() < p_own_box:                 # the model's own box, used as at inference
                pb = hit[0]; c = ((pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2)
                ox, oy = crop_origin(c, crop, s, s)
                if contains((ox, oy, ox + crop, oy + crop), gt) or max(gt[2] - gt[0], gt[3] - gt[1]) >= crop:
                    chosen = (pb, c); stats["own_box"] += 1
            if chosen is None:                                   # the labelled box, moved and resized a little
                room_x = max(min(crop / 2 - (gt[2] - gt[0]) / 2 - 2, shift), 0)
                room_y = max(min(crop / 2 - (gt[3] - gt[1]) / 2 - 2, shift), 0)
                c = ((gt[0] + gt[2]) / 2 + rng.uniform(-room_x, room_x), (gt[1] + gt[3]) / 2 + rng.uniform(-room_y, room_y))
                chosen = (jitter_box(gt, rng), c)
            add(b, chosen[0], chosen[1], int(labels[b]))
        else:                                                    # clean window: a random region
            c = rng.uniform(crop / 2, s - crop / 2, 2)
            w, h = rng.uniform(8, 24, 2); dx, dy = rng.uniform(-6, 6, 2)
            add(b, (c[0] + dx - w / 2, c[1] + dy - h / 2, c[0] + dx + w / 2, c[1] + dy + h / 2), c, 0)
        for _, pb in props:                                      # strongest region whose crop is free of labelled defects
            c = ((pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2)
            ox, oy = crop_origin(c, crop, s, s)
            if all(overlap((ox, oy, ox + crop, oy + crop), g) == 0 for g in gts):
                add(b, pb, c, 0); stats["hard_negatives"] += 1
                break
    return (torch.stack(crops), torch.tensor(index), torch.from_numpy(np.stack(ctx_share))[:, None],
            torch.from_numpy(np.stack(det_share))[:, None], torch.tensor(cls), stats)


def fit(model, train, val, iters=3000, batch=8, window=256, lr=2e-3, weight_decay=1e-4, p_defect=0.6, p_own_box=0.5,
        lam_att=1.0, aux=0.5, topk=3, eval_every=500, warmup=100, seed=0, log=print):
    """Train and keep the weights with the best validation accuracy. Returns the history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = WindowSampler(train, window, p_defect, True, seed)
    if sampler.skipped:
        log(f"note: {sampler.skipped} defective training images have no box and are not used")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warmup) * 0.5 * (1 + np.cos(np.pi * min(i / iters, 1.0))))
    n_att = window // model.att_stride
    hist, best, run, t0 = {"train": [], "val": []}, None, {}, time.time()
    for it in range(1, iters + 1):
        model.train()
        wins, boxes, labels = sampler.sample(batch)
        x = model.normalise(torch.from_numpy(photometric(wins[:, None].astype(np.float32), rng)))
        out = model.scan(x)
        target = torch.from_numpy(np.stack([box_target(b, (n_att, n_att), model.att_stride) for b in boxes]))[:, None]
        att = torch.sigmoid(out["att"]).detach().numpy()[:, 0]
        crops, index, ctx_share, det_share, cls, stats = make_crops(x, boxes, labels, att, model, rng, p_own_box)
        logits = model.classify(crops, out["ctx"][index], ctx_share, det_share)
        loss, parts = hyfocus_loss(out["att"], target, logits, cls, lam_att, aux)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        parts.update(stats); parts["crop_acc"] = float((logits["fused"].argmax(1) == cls).float().mean())
        for k, v in parts.items():
            run[k] = run.get(k, 0.0) + v
        if it % 100 == 0:
            m = {"iter": it, "att": run["att"] / 100, "cls": run["cls"] / 100, "crop_acc": run["crop_acc"] / 100,
                 "found": run["found"] / max(run["defect_windows"], 1), "sec": time.time() - t0}
            hist["train"].append(m); run = {}
            log(f"it {it:5d}  attention loss {m['att']:.3f}  class loss {m['cls']:.3f}  crop accuracy {m['crop_acc']:.3f}  "
                f"defect found by attention {m['found']:.2f}  {m['sec']:.0f} s")
        if val is not None and (it % eval_every == 0 or it == iters):
            res = collect(model, val, topk)
            th = choose_thresholds(res)
            rep = report(res, th, val.classes)
            score = rep["fused"]["accuracy"]
            hist["val"].append({"iter": it, "accuracy": score, "escape": rep["fused"]["escape"], "overkill": rep["fused"]["overkill"],
                                "hit_topk": rep["proposal_hit_topk"]})
            log(f"   validation at {it}: accuracy {score:.3f}  escape {rep['fused']['escape']:.3f}  overkill {rep['fused']['overkill']:.3f}  "
                f"box found (top-{topk}) {rep['proposal_hit_topk']:.3f}")
            if best is None or score >= best[0]:
                best = (score, it, copy.deepcopy(model.state_dict()))
    if best is not None:
        model.load_state_dict(best[2]); hist["best_iter"] = best[1]
    hist["seconds"] = time.time() - t0
    return hist
