"""
train.py
========
Fine-tune YOLOv8n-OBB di atas dataset sintetis yang sudah di-generate.

Prasyarat:
  1. Sudah jalankan generate_synthetic_data.py
  2. ultralytics sudah terinstall di venv

Jalankan: python training/train.py
Output  : models/best.pt (weight terbaik berdasarkan val mAP)
"""

import os
import shutil
import sys

# Pastikan bisa import dari root project
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_YAML = os.path.join(os.path.dirname(__file__), "data.yaml")
BASE_MODEL = "yolov8n-obb.pt"   # pretrained COCO OBB — akan auto-download jika belum ada
EPOCHS = 50
IMG_SIZE = 640
BATCH = 8                        # sesuaikan jika OOM; turunkan ke 4 jika perlu
PATIENCE = 15                    # early stopping jika val mAP tidak membaik
PROJECT_DIR = os.path.join(ROOT, "training", "runs")
RUN_NAME = "obb_synthetic_v1"
OUTPUT_MODEL = os.path.join(ROOT, "models", "best.pt")


def main():
    print("=" * 60)
    print("YOLOv8-OBB Training: Kotak Biru/Putih Synthetic Dataset")
    print("=" * 60)
    print(f"Base model : {BASE_MODEL}")
    print(f"Data yaml  : {DATA_YAML}")
    print(f"Epochs     : {EPOCHS}")
    print(f"Batch size : {BATCH}")
    print(f"Image size : {IMG_SIZE}")
    print("=" * 60)

    # Load pretrained model
    model = YOLO(BASE_MODEL)

    # Fine-tune
    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        patience=PATIENCE,
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
        device=0,
        # Augmentasi ringan (data sudah bervariasi dari generator)
        hsv_h=0.015,
        hsv_s=0.3,
        hsv_v=0.2,
        degrees=10,
        translate=0.1,
        scale=0.2,
        flipud=0.1,
        fliplr=0.5,
        mosaic=0.5,
    )

    # Copy best weight ke models/best.pt
    best_src = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "best.pt")
    os.makedirs(os.path.dirname(OUTPUT_MODEL), exist_ok=True)

    if os.path.exists(best_src):
        shutil.copy2(best_src, OUTPUT_MODEL)
        print(f"\nModel tersimpan ke: {OUTPUT_MODEL}")
    else:
        print(f"\nWARNING: best.pt tidak ditemukan di {best_src}")
        # Fallback ke last.pt
        last_src = os.path.join(PROJECT_DIR, RUN_NAME, "weights", "last.pt")
        if os.path.exists(last_src):
            shutil.copy2(last_src, OUTPUT_MODEL)
            print(f"Menggunakan last.pt sebagai fallback: {OUTPUT_MODEL}")

    print("\nTraining selesai!")
    print(f"Hasil training di: {PROJECT_DIR}/{RUN_NAME}/")


if __name__ == "__main__":
    main()
