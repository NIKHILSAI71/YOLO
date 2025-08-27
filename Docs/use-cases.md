# Use cases and workflows

This document outlines practical scenarios where this repo fits well and maps them to steps in the docs.

## Single-class wildlife detector
- Goal: detect a single species (e.g., elephant).
- Steps:
  1) Label images in Label Studio (`Docs/label-studio.md`).
  2) Build dataset folders and `data.yaml` (`Docs/data-setup.md`).
  3) Fine‑tune from `yolov8s.pt` for ~20–50 epochs (`Docs/usage.md`).
  4) Run inference on new photo batches; review `annotated/` and `results.csv`.

## Visual inventory over archives
- Goal: scan thousands of photos for specific objects (e.g., equipment or logos).
- Steps:
  1) Start with a small labeled sample; fine‑tune a model.
  2) Iterate: run inference on a larger batch, sample errors, add more labels, retrain.
  3) Maintain model versions and output folders under `runs/`.

## Quality control presence/absence
- Goal: verify that required objects appear in product photos.
- Steps:
  1) Train on a few hundred labeled examples across conditions.
  2) Choose thresholds: raise `--conf` to reduce false positives.
  3) Automate folder scans and parse `results.csv` for pass/fail.

## Tips for success
- Tight boxes and consistent classes improve precision.
- Balance train/val splits; keep validation representative of deployment.
- Track changes: version datasets (ZIPs), YAMLs, and model weights.
