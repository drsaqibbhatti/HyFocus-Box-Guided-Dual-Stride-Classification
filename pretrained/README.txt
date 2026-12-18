hyfocus.pt: HyFocus-Net trained on the SYNTHETIC dataset of this repository (hyfocus gen-data, default arguments)
with configs/default.yaml, seed 0. Classes: ok, bridge, open, particle, pit, scratch.
Stored thresholds: accuracy 0.185, low_escape 0.045 (chosen on the validation split).
Synthetic test split: accuracy 97.4 %, escape 1.2 %, overkill 0.7 %.
It knows only the synthetic patterns and defects it was trained on. For real images, train on your own data.
