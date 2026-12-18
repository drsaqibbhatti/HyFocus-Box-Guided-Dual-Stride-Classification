# Small-Defect-Classification-HyFocus

**HyFocus** is a classifier for images in which the defect is very small compared with the image.
It keeps the usual classification labels (one class per image) and adds one thing to the training label: a **box**
around the defect. The model uses the box in three ways.

1. **The box gets most of the weight.** Features are pooled so that the cells inside the box share 80 % of the weight
   and the rest of the image shares 20 %, whatever the size of the box.
2. **Little stride on the box, a lot of stride on the rest.** A strided path (stride 16) reads the whole image
   cheaply. A low-stride path (stride 4) reads only a 64 x 64 crop around the box at full resolution.
3. **The box teaches the model where to look, so no box is needed at inference.** An attention head is trained to
   reproduce the labelled box, and at inference its strongest regions are the model's own boxes.

> **All images in this repository are synthetic.** They are drawn by `hyfocus/synth.py` to look like patterned-surface
> inspection images (line/space, hole arrays, pad arrays). They are not real product or customer images, and the
> numbers below describe this synthetic benchmark only.

![Synthetic samples](docs/samples.png)

## Why a whole-image classifier struggles here

In the benchmark the labelled box has a median size of 11 x 11 pixels in a 512 x 512 image, which is
0.05 % of the image area. A normal classifier reduces the image by a stride of 16 to 32 and then averages all
positions into one vector. The defect ends up in one or two of about a thousand averaged cells, and the only
teaching signal is one label for the whole image. Resizing the image first shrinks the defect further.

## The model

![Architecture](docs/architecture.png)

| Part | What it reads | Stride | Parameters |
|---|---|---|---|
| Strided path | the whole image | 16 | 0.51 M |
| Attention head | the strided maps, merged top-down | 4 | 0.07 M |
| Low-stride path | a 64 x 64 full-resolution crop around each box | 4 | 0.12 M |
| Pooling and classifier | both paths, box-weighted | | 0.02 M |
| **HyFocus-Net** | | | **0.72 M** |

Inference on one image:

1. The strided path scans the image once and gives the attention map and the context features.
2. The 3 strongest separate regions of the attention map become boxes.
3. For each box, a 64 x 64 crop is cut from the full-resolution image and goes through the low-stride path.
4. Both feature maps are pooled with the box weights, joined, and classified into `ok` or one of the defect classes.
5. The image score is the largest defect probability over the boxes. If it is above the threshold, the image takes
   the defect class of that box; otherwise it is `ok`. The threshold is chosen on the validation split.

The model has three exits that are trained together: both paths (the answer of the model), the strided path alone,
and the low-stride path alone. The two single-path exits show what each path contributes (table below).

## Results on the synthetic benchmark

Test split: 900 images (300 defect-free, 600 defective, 120 per defect class), six classes.
All models were trained from scratch on the same 1,900 training images on a CPU, and every threshold was chosen
on the validation split. A training sample is one image (or one 256 x 256 window for HyFocus).

- **Escape**: share of defective images called `ok`. **Overkill**: share of defect-free images called defective.
- **Accuracy**: share of images with the right class, `ok` included.

| Method | Training label | Training samples | Accuracy | Macro-F1 | Escape | Overkill | Time per image |
|---|---|---|---|---|---|---|---|
| Whole image resized to 256 x 256 | class | 24,000 | 33.2 % | 0.083 | 99.7 % | 0.3 % | 10 ms |
| Whole image at full resolution | class | 24,000 | 32.9 % | 0.090 | 97.5 % | 2.3 % | 38 ms |
| Whole image resized to 256 x 256, four times the training | class | 96,000 | 33.3 % | 0.083 | 100.0 % | 0.0 % | 10 ms |
| **HyFocus (this repository)** | class + box | 24,000 | **97.4 %** | **0.972** | **1.2 %** | **0.7 %** | 62 ms |

The whole-image classifiers use the same strided backbone as HyFocus-Net with global average pooling.
Time per image is for one 512 x 512 image on one CPU thread.

![Results](docs/results.png)

With the same 24,000 training samples as HyFocus, the plain whole-image classifier does not leave the trivial answer: it calls almost every image `ok` (33.2 % accuracy on resized images and 32.9 % at full resolution; 33.3 % of the test images are defect-free). The same training code learns to name the pattern family of an image (lines, holes or pads) to 99.8 % on validation within 200 steps, so the training code itself works. With four times the training (96,000 samples) the classifier on resized images still gives the trivial answer (33.3 % accuracy, escape 100.0 %). A four-times-longer run at full resolution would take about four hours on this CPU and was not made, and a large pretrained network was not tested, so these rows show what the class label alone achieves in a small budget, not the best a whole-image classifier can do.

### The plain classifier on smaller images

A plain classifier can fail here for two reasons: the defect is a small part of the image, or the training is too short. To separate them, the same network was trained in the same way on smaller images: windows cut from the 512 x 512 images so that a defective image still contains its defect, at a random place. The defect is unchanged; only its share of the image grows. Cutting the image like this needs the box at inference too, so these rows are a diagnostic, not a method without a box.

| Image given to the plain classifier | Median share of the image inside the labelled box | Accuracy after 24,000 samples | Accuracy after 96,000 samples |
|---|---|---|---|
| 64 x 64, cut around the defect | 3.02 % | 42.2 % (escape 85.2 %) | 88.0 % (escape 3.3 %) |
| 128 x 128, cut around the defect | 0.75 % | 33.3 % (escape 100.0 %) | 60.7 % (escape 35.3 %) |
| 256 x 256, cut around the defect | 0.19 % | 33.3 % (escape 99.8 %) | not run |
| 512 x 512, the whole image | 0.05 % | 32.9 % (escape 97.5 %) | not run |

With 24,000 samples the plain classifier is at or near the trivial answer at every image size, even on 64 x 64 images (42.2 %). With four times the training it reaches 88.0 % on 64 x 64 images and 60.7 % on 128 x 128 images. In these runs, the larger the image around the same defect, the less the plain classifier learns from a given amount of training. HyFocus reaches 97.4 % on the whole 512 x 512 image with 24,000 samples and without a box at inference.

![Validation accuracy during training](docs/training.png)

### What each part contributes

| Variant | Accuracy | Escape | Overkill |
|---|---|---|---|
| **HyFocus: both paths, box-weighted pooling** | 97.4 % | 1.2 % | 0.7 % |
| Strided path only (stride 16 on the box), box-weighted pooling | 84.7 % | 1.8 % | 2.3 % |
| Low-stride path only (the crop, without the context of the image) | 93.4 % | 6.3 % | 2.7 % |
| Retrained: stride 16 on the box instead of 4, both paths | 90.9 % | 3.8 % | 0.0 % |
| Retrained: plain average pooling instead of box-weighted pooling | 44.9 % | 7.2 % | 4.0 % |
| Labelled box given at inference for the defective images | 97.9 % | 1.2 % | 1.7 % |
| HyFocus, second training run (another random seed) | 97.3 % | 1.7 % | 0.3 % |

- **Two paths.** The strided path alone reaches 84.7 % and the low-stride path alone 93.4 %; together they reach 97.4 %. The strided path already finds almost every defect (escape 1.8 %) but names the right class for only 79.3 % of the defective images, against 97.5 % with both paths: it tells that something is wrong, but at stride 16 it often cannot tell what.
- **Stride on the box.** Retraining the model with stride 16 on the box instead of 4, everything else unchanged, gives 90.9 % accuracy against 97.4 % (escape 3.8 % against 1.2 %).
- **Weight of the box.** Retraining it with plain average pooling instead of box-weighted pooling, everything else unchanged, gives 44.9 % in the same training: the model still finds the defect (escape 7.2 %) but names the right class for only 22.7 % of the defective images. The weighting is what lets the classifier learn the classes in this budget.
- **Box at inference.** Giving the labelled box at inference changes little (97.9 % against 97.4 %), so on this benchmark the model loses almost nothing by having to find the box itself.
- **Repeatability.** A second training run with another random seed gives 97.3 % (escape 1.7 %, overkill 0.3 %).

### Does the model find the box by itself?

| | Share of defective test images |
|---|---|
| The strongest proposed box lies on the labelled defect | 99.0 % |
| One of the 3 proposed boxes lies on the labelled defect | 99.2 % |
| The box that decided the class lies on the labelled defect | 99.2 % |

| Boxes proposed per image | Accuracy | Escape | Overkill |
|---|---|---|---|
| 1 | 97.4 % | 1.2 % | 0.7 % |
| 2 | 97.4 % | 1.2 % | 0.7 % |
| 3 (default) | 97.4 % | 1.2 % | 0.7 % |
| 5 | 97.4 % | 1.2 % | 0.7 % |

The strongest box already lies on the defect for 99.0 % of the defective test images, so classifying more boxes changes nothing on this benchmark.

### Larger images than in training

The model was trained on 256 x 256 windows of 512 x 512 images. The same weights and the same threshold were then used on 300 new synthetic images of 1024 x 1024 pixels (100 defect-free), where the defect takes a quarter of the share of the image:

| Image size | Accuracy | Escape | Overkill | Defect found by one of the proposed boxes | Time per image |
|---|---|---|---|---|---|
| 512 x 512 (test split) | 97.4 % | 1.2 % | 0.7 % | 99.2 % | 62 ms |
| 1024 x 1024 | 97.0 % | 3.0 % | 2.0 % | 99.0 % | 207 ms |

### Per class and per pattern family

| Class | Recall | Precision |
|---|---|---|
| ok | 99.3 % | 97.7 % |
| bridge | 98.3 % | 100.0 % |
| open | 99.2 % | 100.0 % |
| particle | 98.3 % | 99.2 % |
| pit | 90.8 % | 94.0 % |
| scratch | 95.8 % | 93.5 % |

| Pattern family | Accuracy |
|---|---|
| holes | 95.0 % |
| lines | 99.0 % |
| pads | 98.3 % |

The weakest class is `pit` (recall 90.8 %): of its 120 test images, 7 were called `ok` and 4 were called `scratch`.

Confusion matrices, the threshold sweep and the training histories are in [docs/RESULTS.md](docs/RESULTS.md).

![Examples](docs/examples.png)

*Predictions of the shipped model on synthetic test images. Left: whole image; green = labelled box, red = defect
called at the model's own box, yellow = most suspicious box of an image called `ok`. Right: the box enlarged, and the
attention map.*

## Quick start

```bash
pip install -e .                 # or: pip install -r requirements.txt

# classify fresh synthetic images with the shipped model and draw the result
hyfocus demo --weights pretrained/hyfocus.pt --out demo

# the whole pipeline: data -> training -> evaluation -> prediction
hyfocus gen-data --out data/sdc
hyfocus train    --data data/sdc --out runs/hyfocus --config configs/default.yaml
hyfocus eval     --data data/sdc --weights runs/hyfocus/hyfocus.pt
hyfocus predict  --weights runs/hyfocus/hyfocus.pt --input data/sdc/test/images --out out

# optional: ONNX for deployment (two graphs, checked against PyTorch)
hyfocus export   --weights pretrained/hyfocus.pt --out onnx
```

`scripts/reproduce.sh` runs these steps in order. Training the shipped model took 28 minutes on one CPU thread.
`configs/smoke.yaml` is a run of about two minutes that only checks that everything works.

## Using your own images

Put the images in this layout and write one `labels.csv` per split:

```
data/mine/train/images/*.png      data/mine/train/labels.csv
data/mine/val/images/*.png        data/mine/val/labels.csv
data/mine/test/images/*.png       data/mine/test/labels.csv      (optional)
```

```
file,label,x0,y0,x1,y1
0001.png,ok,,,,
0002.png,scratch,301,118,322,140
0003.png,particle,77,402,88,412
```

- One row per image. `label` is the class of the image. The box is in pixels, end-exclusive (`x1`, `y1` are one past
  the last pixel), and is left empty for a defect-free image.
- The defect-free class is called `ok` (change it with `ok_class` in the config). The other class names are taken
  from the file.
- An image with several defects of the same class takes several rows, one box per row.
- Boxes are needed in `train`. In `val` and `test` they are only used to report whether the model found the defect.
- Images are read as grey images and may have any size and different sizes. Training cuts 256 x 256 windows, so
  the training cost does not grow with the image size.

Labels in YOLO format (one `.txt` per image) can be converted with
`python scripts/yolo_to_csv.py --images ... --labels ... --classes classes.txt --out data/mine/train/labels.csv`.

Then train and evaluate exactly as above with `--data data/mine`. Things to adjust in `configs/default.yaml`:

| Setting | Meaning | When to change it |
|---|---|---|
| `crop` | side of the full-resolution crop around a box (64) | larger if your boxes are larger than about 48 pixels |
| `rest_weight` | pooling weight of everything outside the box (0.2) | lower gives the box even more weight |
| `detail_strides` | stride per stage of the low-stride path (1, 2, 2) | a smaller total stride keeps finer detail at more cost (not tested here) |
| `topk` | boxes proposed per image (3) | more boxes can catch a defect that the strongest region misses; on the benchmark it made no difference (table above) |
| `p_defect` | share of training windows with a defect (0.6) | |
| `overkill_limit` | validation overkill allowed for the `low_escape` threshold (0.02) | your process limit |
| `cache` | keep all images in memory (true) | false when the dataset does not fit in memory |

Two thresholds are stored in the model file: `accuracy` (best validation accuracy, the default) and `low_escape`
(lowest escape with validation overkill at or under `overkill_limit`). Choose with `hyfocus predict --mode low_escape`
or pass your own `--threshold`.

## Python

```python
from hyfocus import HyFocus

clf = HyFocus.load("pretrained/hyfocus.pt")
r = clf.predict("image.png")            # a path, or a grey / BGR numpy array of any size
print(r.label, r.score, r.box)          # class name, defect score in [0, 1], box the model looked at
print(r.probs)                          # probability of every class for that box
r.attention                             # attention map, one value per 4 x 4 pixels

# If the region is already known (another detector, a reference comparison, an operator),
# pass it and the model classifies that region instead of proposing its own:
r = clf.predict(image, boxes=[(x0, y0, x1, y1)])
```

## ONNX

`hyfocus export` writes two graphs and one JSON file, and checks them against PyTorch:

| File | Input | Output |
|---|---|---|
| `scan.onnx` | `image` [1, 1, H, W], grey values 0..255, H and W multiples of 16 | `attention` [1, 1, H/4, W/4], `context` [1, 96, H/16, W/16] |
| `classify.onnx` | `crops` [N, 1, 64, 64], `det_share` [N, 1, 16, 16], `z_ctx` [N, 96] | `probs` [N, classes] |
| `hyfocus.json` | class names, thresholds, crop size, number of boxes | |

There are two graphs because the boxes are chosen between them. That step is plain array code: take the strongest
regions of the attention map, cut the crops, and pool the context features with the box weights.
`hyfocus/export.py` contains it as a reference runtime (`OnnxHyFocus`) that needs only numpy and onnxruntime.

## How the training works

One training step (`hyfocus/train.py`):

1. Cut 256 x 256 windows from the training images. A defect window holds a labelled defect at a random position.
   A clean window comes from a defect-free image or from the defect-free part of a defective image.
2. Run the strided path. The attention map is trained against the labelled boxes with a focal loss that is divided
   by the number of box cells, plus a Dice term, because a box covers a handful of cells out of thousands.
3. Choose the boxes to classify. For a defect window: the labelled defect with its class. For every window: the
   model's strongest *false* region, with class `ok`.
4. Cut the 64 x 64 crops, run the low-stride path, pool both paths with the box weights and apply the class loss
   to the three exits.

What the training step takes care of, and why:

- **The defect is never always in the middle** of the window or of the crop, so the network cannot answer from the
  position alone.
- **Having a box does not mean "defective".** Clean regions get boxes too, and regions of a defective image that
  do not contain the defect are labelled `ok`.
- **The classifier is trained on the model's own boxes**, not only on labelled ones: half of the defect boxes are
  the proposed box when the attention already finds the defect, and all negatives are proposed boxes. These are the
  boxes it will see at inference.
- **Several boxes per image could add up overkill.** The negatives are the model's own strongest false regions, which
  are exactly the regions it has to reject on a defect-free image. On this benchmark the overkill is the same
  whether 1, 2, 3 or 5 boxes are classified per image (table above).
- **The weight of the box does not depend on its size.** The weights are set per region (80 % / 20 %), not per
  pixel; with equal weights per pixel a 10 x 10 box would hold 0.04 % of the weight of a 512 x 512 image.

## Limits

- The benchmark is synthetic and the defects, although small, are clearly visible at full resolution. Real images
  bring lower contrast, more pattern types and label noise, so the numbers here will not carry over as they are.
- One class per image. Several defects of the same class are supported; two different defect classes in one image
  are not.
- Training needs a box for each defective image. The boxes are moved and resized a little during training, so they
  need not be exact, but how loose a label the model tolerates was not measured.
- A defect that the attention head misses cannot be classified. On this benchmark that is rare (table above).
- The comparison models are small networks trained from scratch on a CPU. A large pretrained classifier, other
  pooling schemes (max or attention pooling) and a long training at full resolution were not tested here.
- Each number comes from one training run per configuration, except the main model, which was trained twice (97.4 % and 97.3 % accuracy).
- The whole image is scanned in one pass. Very large images (several thousand pixels on a side) need tiling, which
  is not included.

## Repository

```
hyfocus/
  synth.py      synthetic images: 3 pattern families, 5 defect classes, class + box labels
  data.py       labels.csv reader, image set, training windows
  boxes.py      box weights on a feature map, crop placement, proposing boxes from the attention map
  model.py      HyFocus-Net: strided path, attention head, low-stride path, box-weighted pooling, three exits
  loss.py       attention loss (focal + Dice) and class loss
  train.py      training step and loop
  infer.py      inference on one image
  metrics.py    accuracy, escape, overkill, threshold choice
  evaluate.py   run a split, choose thresholds, report
  api.py        HyFocus.load(...).predict(...)
  export.py     ONNX export and a numpy + onnxruntime runtime
  viz.py        result drawings
  cli.py        hyfocus gen-data | train | eval | predict | demo | export
configs/        default.yaml (the shipped model), smoke.yaml
pretrained/     hyfocus.pt (trained on the synthetic set)
tests/          29 tests: pytest -q
docs/           figures and RESULTS.md
scripts/        reproduce.sh (the whole pipeline), yolo_to_csv.py (label conversion)
```

The repository contains the proposed method only. The whole-image classifiers of the comparison are not part of it;
their results are reported above and in `docs/RESULTS.md`.

## Licence

No licence has been chosen yet; see `LICENSE`.
