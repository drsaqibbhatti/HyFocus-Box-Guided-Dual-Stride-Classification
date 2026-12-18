#!/usr/bin/env bash
# Reproduce the shipped model and its numbers from scratch (CPU; about 40 minutes in total on one thread).
# Usage: bash scripts/reproduce.sh [work_dir]
set -euo pipefail
WORK=${1:-work}
mkdir -p "$WORK"

hyfocus gen-data --out "$WORK/data"                                                    # 1900 / 400 / 900 synthetic images
hyfocus train    --data "$WORK/data" --out "$WORK/run" --config configs/default.yaml   # writes run/hyfocus.pt and history.json
hyfocus eval     --data "$WORK/data" --weights "$WORK/run/hyfocus.pt" --out "$WORK/run/test.json"
hyfocus eval     --data "$WORK/data" --weights "$WORK/run/hyfocus.pt" --label-boxes    # the same with the labelled boxes given
hyfocus predict  --weights "$WORK/run/hyfocus.pt" --input "$WORK/data/test/images" --out "$WORK/predictions" --no-images
hyfocus demo     --weights "$WORK/run/hyfocus.pt" --out "$WORK/demo"
hyfocus export   --weights "$WORK/run/hyfocus.pt" --out "$WORK/onnx"
