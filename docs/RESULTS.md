# Results in detail

Everything here was measured on the synthetic benchmark of this repository. **All images are synthetic.**

## Set-up

- Data: `hyfocus gen-data` with the default arguments: 1,900 training, 400 validation and 900 test images of 512 x 512 pixels, three pattern families, five defect classes plus `ok`. Median labelled box 11 x 11 pixels (smallest 6 x 6, largest 36 x 36).
- Training: `configs/default.yaml`: 3000 steps of 8 windows of 256 x 256 pixels, AdamW, learning rate 0.002, cosine schedule, seed 0; 28 minutes on one CPU thread (shared machine). The weights with the best validation accuracy are kept (step 3000).
- Thresholds: chosen on the validation split. `accuracy` = best validation accuracy (0.185); `low_escape` = lowest escape with validation overkill at or under 2 % (0.045).
- Machine: 2 CPU threads, no GPU, PyTorch 2.15.0, Python 3.13.18.

## Main comparison (test split)

| Method | Training label | Training samples | Accuracy | Macro-F1 | Escape | Overkill | Time per image |
|---|---|---|---|---|---|---|---|
| Whole image resized to 256 x 256 | class | 24,000 | 33.2 % | 0.083 | 99.7 % | 0.3 % | 10 ms |
| Whole image at full resolution | class | 24,000 | 32.9 % | 0.090 | 97.5 % | 2.3 % | 38 ms |
| Whole image resized to 256 x 256, four times the training | class | 96,000 | 33.3 % | 0.083 | 100.0 % | 0.0 % | 10 ms |
| **HyFocus (this repository)** | class + box | 24,000 | **97.4 %** | **0.972** | **1.2 %** | **0.7 %** | 62 ms |

The whole-image classifiers use the same strided backbone as HyFocus-Net followed by global average pooling and a linear layer. They were trained on whole images with the class label only, 8 images per step, with the same optimiser, schedule and augmentation as HyFocus. Their code is not part of this repository.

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

![Validation accuracy during training](training.png)

## What each part contributes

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

## Thresholds

| Threshold | Value | Test accuracy | Test escape | Test overkill |
|---|---|---|---|---|
| `accuracy` (default) | 0.185 | 97.4 % | 1.2 % | 0.7 % |
| `low_escape` | 0.045 | 96.4 % | 1.0 % | 4.0 % |

The `low_escape` threshold was set for at most 2 % overkill on the 150 defect-free validation images and gave 4.0 % on the 300 defect-free test images. A limit of this size needs more defect-free validation images than 150 to be set reliably.

![Escape against overkill](tradeoff.png)

## Per class (test split, default threshold)

| Class | Recall | Precision |
|---|---|---|
| ok | 99.3 % | 97.7 % |
| bridge | 98.3 % | 100.0 % |
| open | 99.2 % | 100.0 % |
| particle | 98.3 % | 99.2 % |
| pit | 90.8 % | 94.0 % |
| scratch | 95.8 % | 93.5 % |

Confusion matrix (rows = label, columns = prediction):

| | ok | bridge | open | particle | pit | scratch |
|---|---|---|---|---|---|---|
| **ok** | 298 | 0 | 0 | 0 | 2 | 0 |
| **bridge** | 0 | 118 | 0 | 0 | 0 | 2 |
| **open** | 0 | 0 | 119 | 0 | 0 | 1 |
| **particle** | 0 | 0 | 0 | 118 | 1 | 1 |
| **pit** | 7 | 0 | 0 | 0 | 109 | 4 |
| **scratch** | 0 | 0 | 0 | 1 | 4 | 115 |

## Per pattern family

| Pattern family | Accuracy |
|---|---|
| holes | 95.0 % |
| lines | 99.0 % |
| pads | 98.3 % |

## The model's own boxes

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

## Larger images than in training

The model was trained on 256 x 256 windows of 512 x 512 images. The same weights and the same threshold were then used on 300 new synthetic images of 1024 x 1024 pixels (100 defect-free), where the defect takes a quarter of the share of the image:

| Image size | Accuracy | Escape | Overkill | Defect found by one of the proposed boxes | Time per image |
|---|---|---|---|---|---|
| 512 x 512 (test split) | 97.4 % | 1.2 % | 0.7 % | 99.2 % | 62 ms |
| 1024 x 1024 | 97.0 % | 3.0 % | 2.0 % | 99.0 % | 207 ms |

## Speed

One CPU thread, 512 x 512 images, median of three passes over 100 test images.

| Model | Time per image |
|---|---|
| HyFocus: strided scan, 3 boxes, classification | 62 ms |
| of which the strided scan | 51 ms |
| Plain classifier, whole image resized to 256 x 256 | 10 ms |
| Plain classifier, whole image at full resolution | 38 ms |

## Training history of the shipped model (validation split)

| Step | Accuracy | Escape | Overkill | Defect found by one of the proposed boxes |
|---|---|---|---|---|
| 500 | 67.5 % | 16.0 % | 5.3 % | 91.6 % |
| 1000 | 86.5 % | 7.6 % | 2.0 % | 96.4 % |
| 1500 | 93.8 % | 2.4 % | 2.0 % | 98.8 % |
| 2000 | 96.5 % | 2.0 % | 0.0 % | 99.6 % |
| 2500 | 98.5 % | 0.0 % | 0.7 % | 100.0 % |
| 3000 | 98.5 % | 0.0 % | 0.7 % | 100.0 % |

## What these numbers do not show

- The benchmark is synthetic and its defects are clearly visible at full resolution. Real images are harder.
- The comparison models are small networks trained from scratch on a CPU. A large pretrained classifier, other pooling schemes (max or attention pooling) and a long training at full resolution were not tested.
- One training run per configuration, except the main model, which was trained twice (97.4 % and 97.3 % accuracy). With 900 test images, one image is 0.11 points of accuracy.
