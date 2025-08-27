# YOLO object detection: project overview

This repository centers on fast, single-stage object detection using Ultralytics YOLO (v8 family). You prepare a dataset in the standard YOLO format (we recommend labeling with Label Studio), optionally fine‑tune a YOLO model, and then run batch inference over a folder of images to produce annotated outputs and a results CSV.

Note: Earlier CLIP-based similarity matching has been removed. The current pipeline focuses on YOLO detections only.

## What is YOLO and what are we doing here?
- YOLO (You Only Look Once) is a real‑time, single‑pass detector that predicts bounding boxes and classes directly from images. Modern Ultralytics releases (YOLOv8/YOLO11) are fast, accurate, and easy to fine‑tune.
- In this project you:
	1) Label images for your classes in the YOLO format,
	2) Optionally fine‑tune a YOLO model on your dataset,
	3) Run detection across a gallery folder,
	4) Review annotated images and a tabular summary of detections.

### Why YOLO here?
- Speed: single forward pass enables near real‑time inference on GPUs.
- Simplicity: a compact dataset format (images + normalized txt labels) and a single `data.yaml`.
- Flexibility: start with `yolov8s.pt` for speed or `yolov8x.pt` for accuracy, then fine‑tune.

### Typical use cases
- Wildlife monitoring (e.g., elephants in the wild or sanctuaries) from photos or trail cams.
- Visual inventory or asset tagging across large photo archives.
- Quality checks: detect presence/absence of required objects.
- Rapid prototyping of custom detectors for a single or a few classes.

## What’s included in this repo
- Weights: `yolov8s.pt`, `yolov8x.pt` (convenience starting points for fine‑tuning/inference).
- Example dataset: `data/ele_single/` with `data.yaml` describing a single class (`elephant`).
- Sample assets exported from labeling: `project-data/` (images, labels, classes.txt, notes.json) to help you see the expected structure.
- Inference/Training script: `src/match_yolo_clip.py` for optional fine‑tuning and batch detection.

## Start with the docs
- Usage guide (install, train, run): see [Docs/usage.md](Docs/usage.md).
- Full CLI reference (all flags explained): see [Docs/cli-reference.md](Docs/cli-reference.md).
- Label Studio guide (how to label and export YOLO): see [Docs/label-studio.md](Docs/label-studio.md).
- Data folder setup (step‑by‑step structure and data.yaml): see [Docs/data-setup.md](Docs/data-setup.md).
- Practical scenarios and workflows: see [Docs/use-cases.md](Docs/use-cases.md).

These short docs keep the README focused on the model and project scope while giving you task‑specific, up‑to‑date instructions.

## Repo map
- `src/match_yolo_clip.py` — main pipeline to fine‑tune (optional) and run detections over a folder.
- `data/ele_single/` — example YOLO dataset layout and `data.yaml` (single class: elephant).
- `project-data/` — example images/labels exported from a labeling tool.
- `runs/` — training/inference outputs (created at runtime).
- `Docs/` — usage, labeling, and data setup guides linked above.

## Notes
- The script requires a local YOLO `.pt` for inference (e.g., `yolov8s.pt`); if you train, the best checkpoint is used automatically.
- YOLO labels follow normalized `class x_center y_center width height` with zero‑indexed classes.

## Assumptions and limits
- Images: standard formats (jpg/jpeg/png/webp/bmp) are supported.
- Labels: one `.txt` per image, omit `.txt` if no objects present.
- Multi‑class works; ensure `names` in `data.yaml` match your class order.
- This repository focuses on object detection (not segmentation/pose) and batch inference on folders.

## Get this repository and try it

Clone from GitHub and install dependencies:

```powershell
git clone https://github.com/NIKHILSAI71/Yolo
cd Yolo
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

To test a trained model, see the Usage guide: [Docs/usage.md](Docs/usage.md).
