# Label Studio guide (YOLO)

This doc explains how to label images in Label Studio and export annotations in YOLO format compatible with Ultralytics.

## 1) Create a project and define labels
- Start Label Studio, create a new project, and choose an Object Detection template with `<RectangleLabels>`.
- Add your classes (e.g., `elephant`). Keep names stable; these populate `classes.txt` on export.

## 2) Label images
- Import your images into the project.
- For each image, draw a bounding box around each object instance and select its class.
- Keyboard shortcuts speed up drawing and class selection.

## 3) Export to YOLO format
- When done, click Export and select YOLO (v3/v5/v8) format.
- A ZIP will download. After extracting, typical structure:
```
project-<id>-<timestamp>.zip/
  notes.json
  classes.txt
  images/
    <filename>.jpg
    ...
  labels/
    <filename>.txt
    ...
```
- Each `.txt` line is: `class x_center y_center width height` (normalized 0..1, classes zero‑indexed).

## 4) Move into this repo
- Place the exported folders under `project-data/` (this repo already includes an example):
  - `project-data/images/`
  - `project-data/labels/`
  - `project-data/classes.txt`
  - `project-data/notes.json`
- Then create a YOLO training structure and a `data.yaml` (see `Docs/data-setup.md`).

## 5) Optional: ML pre-labeling integration
- Label Studio can connect a YOLOv8/YOLO11 backend to auto‑propose boxes for review.
- See: Label Studio “Integrate Ultralytics YOLO” docs for setup and backend URL notes.

## Tips
- Ensure class IDs are contiguous starting from 0.
- Filenames of label `.txt` must match image stems (e.g., `img001.jpg` ↔ `img001.txt`).
- If an image has no objects, omit its `.txt` file.

## Best practices
- Class list design: finalize class names early; changing later can break model continuity.
- Label quality: prefer tight boxes around objects; avoid excessive background.
- Multi‑class projects: keep a single project with multiple rectangle labels so exports share a `classes.txt` ordering.
- QC pass: perform a review round; fix mislabeled or missed objects before export.
- Version your exports: keep each ZIP with date/time in `project-data/` to trace dataset lineage.
