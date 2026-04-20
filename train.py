from ultralytics import YOLO
import torch

# Load the model
model = YOLO("yolo11s.pt")

try:
    print("🚀 Attempting Optimized Speed Run: imgsz=640, batch=4")
    model.train(
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=4,
        device=0,
        # --- SPEED BOOSTERS ---
        cache=True,        # Loads images into RAM (Massive speed up)
        workers=8,         # Uses 8 CPU cores to prepare images
        amp=True,          # Uses Mixed Precision for faster GPU math
        # ----------------------
        project="GunDetection",
        name="optimized_speed_run",
        exist_ok=True,
         lr0=0.001,
       close_mosaic=10 ,
      freeze=10,
      optimizer='AdamW'
    )
except RuntimeError as e:
    if 'out of memory' in str(e).lower():
        print("⚠️ OOM! Dropping to Safe Mode...")
        torch.cuda.empty_cache()
        model.train(
            data="data.yaml",
            epochs=100,
            imgsz=512,
            batch=2,
            device=0,
            project="GunDetection",
            name="safe_fallback"
        )