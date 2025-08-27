# CLI reference: match_yolo_clip.py

This document explains all command-line options supported by `src/match_yolo_clip.py`, their defaults, and usage examples.

## Command synopsis
```
python src/match_yolo_clip.py --gallery <folder> --out <folder> [--yolo <weights.pt>] \
  [--device auto|cpu|cuda] [--conf <float>] [--iou <float>] [--imgsz <int>] [--tta] [--save-crops] \
  [--train-data <data.yaml>] [--train-epochs <int>] [--train-weights <weights.pt>]
```

## Required
- `--gallery <folder>`
  - Folder containing images to process for detection (recurses).

## Inference options
- `--yolo <weights.pt>` (default: none)
  - Path to YOLO `.pt` file used for inference. If training runs in the same call, the trained best checkpoint overrides this.
- `--device auto|cpu|cuda` (default: `auto`)
  - `auto` selects `cuda` if available else CPU. `cuda` requires a working NVIDIA/CUDA/PyTorch setup.
- `--conf <float>` (default: `0.45`)
  - Confidence threshold. Lower to increase recall; raise to decrease false positives.
- `--iou <float>` (default: `0.5`)
  - IoU threshold used in NMS.
- `--imgsz <int>` (default: `640`)
  - Inference image size. Inputs are auto-resized while preserving aspect.
- `--tta` (flag)
  - Enable test-time augmentation for inference. Can improve accuracy with a runtime cost.
- `--save-crops` (flag)
  - Save cropped detection chips to `out/crops/` for review.

## Training options (optional)
- `--train-data <data.yaml>` (default: none)
  - Path to a YOLO dataset config file. If provided with `--train-epochs > 0`, training runs before inference.
- `--train-epochs <int>` (default: `0`)
  - Number of epochs. If `> 0`, training is executed.
- `--train-weights <weights.pt>` (default: `yolov8s.pt`)
  - Base weights for fine-tuning.

## Outputs
- `out/annotated/` — annotated copies of inputs.
- `out/crops/` — optional crops when `--save-crops` is set.
- `out/results.csv` — table of detections with image path, class, confidence, and box coordinates.

## Examples
Detect with a provided checkpoint:
```powershell
python src\match_yolo_clip.py --gallery test --out test_results --yolo yolov8x.pt --conf 0.5 --iou 0.5 --imgsz 640 --device auto
```
Train for 30 epochs, then detect using the trained best checkpoint:
```powershell
python src\match_yolo_clip.py --gallery project-data\images --out runs\detect\exp ^
  --train-data data\ele_single\data.yaml --train-epochs 30 --imgsz 640 --device auto
```
High recall sweep with crops saved:
```powershell
python src\match_yolo_clip.py --gallery test --out test_results --yolo yolov8s.pt ^
  --conf 0.25 --iou 0.6 --save-crops
```
