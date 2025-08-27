# Usage guide

This guide covers environment setup, optional training, and running detections. For labeling and dataset layout, see the other docs.

## Prerequisites
- Python 3.10+
- Windows with PowerShell (commands below)
- Optional: NVIDIA GPU + CUDA for speed

## Install
```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```
GPU users: install a matching CUDA-enabled Torch build first from https://pytorch.org/get-started/locally/.

## Dataset quick check
You should have a YOLO dataset and `data.yaml`. This repo includes `data/ele_single/` as an example. See `Docs/data-setup.md` to build your own.

## Optional: train/fine‑tune
Fine‑tune a base model using your dataset. The best checkpoint is auto‑used for inference.
```powershell
python src\match_yolo_clip.py --gallery project-data\images --out runs\detect\train ^
  --train-data data\ele_single\data.yaml --train-epochs 20 --imgsz 640 --device auto
```
Notes:
- `--train-weights` defaults to `yolov8s.pt`. Swap to `yolov8x.pt` for higher accuracy (slower).
- `--imgsz` controls training/inference resize. 640 is a good default.

## Inference: batch detect a folder
Run detections over a folder of images, save annotated copies and a CSV.
```powershell
python src\match_yolo_clip.py --gallery test --out test_results --yolo yolov8s.pt ^
  --conf 0.45 --iou 0.5 --imgsz 640 --device auto --save-crops
```
Outputs:
- `out/annotated/` annotated images
- `out/crops/` cropped detections (if `--save-crops`)
- `out/results.csv` detections table

### Test a trained model
Use your trained checkpoint to run detections. Adjust paths as needed:
```powershell
python src\match_yolo_clip.py ^
  --gallery D:\Downloads\creative\yolo-v1\test_images ^
  --yolo runs\detect\train\weights\best.pt ^
  --conf 0.5 ^
  --out test_results
```

## Tips
- Increase recall: lower `--conf` (e.g., 0.25) and/or raise `--iou` slightly.
- Fewer false positives: raise `--conf` (e.g., 0.6).
- Higher resolution images may benefit from larger `--imgsz` (e.g., 960); expect slower runtime.

## Troubleshooting
- No detections: reduce `--conf`, check your weights, and confirm images are readable.
- CUDA not used: ensure NVIDIA driver + CUDA toolkit installed and PyTorch CUDA build matches; otherwise CPU is used.
- CSV empty: verify the input folder has supported image formats and not just subfolders.
