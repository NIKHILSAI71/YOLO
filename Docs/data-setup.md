# Data folder setup (YOLO)

This doc shows how to build the expected Ultralytics YOLO dataset layout and `data.yaml` from your labeled assets.

## 1) Create folders
Choose a dataset root, e.g., `data/ele_single/`:
```
data/ele_single/
  images/
    train/
    val/
  labels/
    train/
    val/
  data.yaml
```

## 2) Populate images and labels
- Copy your training images to `images/train/` and validation images to `images/val/`.
- For each image, copy the corresponding YOLO label file to the matching `labels/train/` or `labels/val/` subfolder.
- Filenames must match by stem: `elephant001.jpg` ↔ `elephant001.txt`.
- Label lines: `class x_center y_center width height`, normalized (0..1), classes zero‑indexed.

## 3) Write data.yaml
Example (this repo’s sample uses one class `elephant`):
```yaml
path: D:\\Downloads\\creative\\yolo-v1\\data\\ele_single
train: images/train
val: images/val
names:
  - elephant
```
Notes:
- `path` can be absolute as above or relative (e.g., `path: .`).
- `names` order defines class IDs (0..N-1).

### Alternative layouts
Both are supported; adjust `train`/`val` in `data.yaml` accordingly.

Pattern A (images/labels roots):
```
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```
data.yaml:
```yaml
path: dataset
train: images/train
val: images/val
names: [class0, class1]
```

Pattern B (split roots):
```
dataset/
  train/
    images/
    labels/
  val/
    images/
    labels/
```
data.yaml:
```yaml
path: dataset
train: train/images
val: val/images
names: [class0, class1]
```

## 4) Verify structure
- Count images and labels; every image with objects should have a label file.
- Ensure there are no empty or malformed `.txt` lines.
 - Class IDs must be contiguous starting at 0.
 - Check a few files manually to confirm normalized coordinates are within [0,1].

## 5) Train and run
- Train: see `Docs/usage.md` (provides the training command).
- Inference only: pass a `.pt` to `--yolo` and run over a folder.

## 6) Example in repo
- See `data/ele_single/` for a working minimal `data.yaml`.
- See `project-data/` for exported images/labels from a labeling step.
