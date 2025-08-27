import argparse
import os
import sys
from pathlib import Path
from typing import List
import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from ultralytics import YOLO

# ------------- Utilities -------------
def resolve_device(arg: str) -> torch.device:
    if arg == "auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA not available, falling back to CPU.")
        return torch.device("cpu")
    return torch.device(arg)

# ------------- Detection helpers -------------
def run_yolo_on_image(yolo, image_path, conf, iou, device, imgsz, max_det, tta):
    return yolo.predict(
        source=image_path, conf=conf, iou=iou, device=0 if device.type == 'cuda' else 'cpu',
        imgsz=imgsz, max_det=max_det, augment=bool(tta), verbose=False
    )

def draw_box(image, box, label, color=(0, 255, 0)):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    ((tw, th), _) = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(image, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(image, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return image

# ------------- Main pipeline -------------
def parse_args():
    p = argparse.ArgumentParser(description="Train a YOLO model on a custom dataset and then run inference.")
    p.add_argument('--gallery', type=str, required=True, help='Path to folder of images to run detection on')
    p.add_argument('--out', type=str, default='out', help='Output folder')
    p.add_argument('--yolo', type=str, default=None, help='Path to your trained YOLO weights (.pt) for inference. Ignored if training.')
    p.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    p.add_argument('--conf', type=float, default=0.45, help='Confidence threshold')
    p.add_argument('--iou', type=float, default=0.5)
    p.add_argument('--imgsz', type=int, default=640, help='Inference image size. YOLO will auto-resize inputs.')
    p.add_argument('--tta', action='store_true', help='Enable test-time augmentation for inference')
    p.add_argument('--save-crops', action='store_true', help='Save cropped detections')
    p.add_argument('--train-data', type=str, default=None, help='Path to your custom data.yaml to start training')
    p.add_argument('--train-epochs', type=int, default=0, help='Number of epochs to train. If > 0, training will run.')
    p.add_argument('--train-weights', type=str, default='yolov8s.pt', help='Base weights for fine-tuning.')
    return p.parse_args()

def list_images(folder: str) -> List[Path]:
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    return sorted([p for p in Path(folder).rglob('*') if p.suffix.lower() in exts])

def main(args):
    device = resolve_device(args.device)
    yolo_weights_for_inference = args.yolo

    # --- 1. Handle Training ---
    if args.train_data and args.train_epochs > 0:
        print("-" * 60)
        try:
            with open(args.train_data, 'r') as f:
                yaml.safe_load(f) # Check for valid YAML
        except FileNotFoundError:
            raise SystemExit(f"ERROR: Training data file not found: {args.train_data}")
        except yaml.YAMLError as e:
            raise SystemExit(f"ERROR: Invalid YAML format in {args.train_data}: {e}")
        
        print(f"✅ Training mode enabled. Using dataset: {args.train_data}")
        print(f"🚀 Initializing training with pre-trained weights for fine-tuning: {args.train_weights}")
        
        trainer = YOLO(args.train_weights)
        trainer.train(
            data=args.train_data, epochs=args.train_epochs, imgsz=args.imgsz,
            device=0 if device.type == 'cuda' else 'cpu', pretrained=True,
            verbose=True, patience=50, batch=-1
        )
        yolo_weights_for_inference = Path(trainer.trainer.save_dir) / 'weights' / 'best.pt'
        print(f"🏆 Training complete! Using freshly trained model:\n   {yolo_weights_for_inference}")
        print("-" * 60)
    
    if not yolo_weights_for_inference or not Path(yolo_weights_for_inference).exists():
        raise SystemExit("Error: No model available for inference. Please train a model or provide a valid .pt file via --yolo.")

    # --- 2. Run Inference ---
    print(f"\n🔎 Loading model for inference: {yolo_weights_for_inference}")
    yolo = YOLO(yolo_weights_for_inference)
    names = yolo.model.names
    
    gallery_path = Path(args.gallery)
    if not gallery_path.is_dir():
        raise SystemExit(f"ERROR: Gallery directory not found: {gallery_path}")
        
    gallery_paths = list_images(args.gallery)
    if not gallery_paths:
        print(f"Warning: No images found in '{args.gallery}'. Nothing to do.")
        return

    out_path = Path(args.out)
    ann_dir = out_path / 'annotated'
    crop_dir = out_path / 'crops'
    ann_dir.mkdir(parents=True, exist_ok=True)
    if args.save_crops: crop_dir.mkdir(parents=True, exist_ok=True)

    print(f"🚀 Starting inference on {len(gallery_paths)} images...")
    print(f"   (Images will be auto-resized to {args.imgsz} for processing)")
    
    rows = []
    for img_p in gallery_paths:
        img = cv2.imread(str(img_p))
        if img is None:
            print(f"Warning: Skipping corrupted or unreadable image: {img_p.name}")
            continue

        results = run_yolo_on_image(yolo, str(img_p), args.conf, args.iou, device, args.imgsz, 100, args.tta)
        if not results: continue

        vis = img.copy()
        res = results[0]
        if res.boxes is None: continue
        
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf, cid = box.conf[0].item(), int(box.cls[0].item())
            cname = names.get(cid, str(cid))
            label = f"{cname} {conf:.2f}"
            vis = draw_box(vis, (x1, y1, x2, y2), label)
            
            crop_path = None
            if args.save_crops:
                crop_out_path = crop_dir / f"{img_p.stem}_{len(rows)}.jpg"
                crop_img = img[int(y1):int(y2), int(x1):int(x2), ::-1] # BGR to RGB
                Image.fromarray(crop_img).save(crop_out_path)
                crop_path = str(crop_out_path)
            
            rows.append({'image': str(img_p), 'class_name': cname, 'confidence': conf, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'crop_path': crop_path})

        cv2.imwrite(str(ann_dir / img_p.name), vis)

    df = pd.DataFrame(rows)
    csv_path = out_path / 'results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Done. Wrote {len(rows)} detections to {csv_path}")
    print(f"Annotated images saved in: {ann_dir}")

if __name__ == '__main__':
    try:
        arguments = parse_args()
        main(arguments)
    except (SystemExit, Exception) as e:
        print(f"\n❌ An error occurred: {e}")
        sys.exit(1)