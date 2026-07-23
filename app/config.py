"""
config.py
=========
Konfigurasi runtime untuk CV service (v2 — YOLOv8-OBB).
"""

import os

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

# Path ke weight YOLOv8-OBB hasil training.
# Bisa di-override via env var MODEL_PATH untuk deployment fleksibel.
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "best.pt"),
)

# Confidence threshold untuk inference.
# Turunkan jika banyak objek tidak terdeteksi; naikkan jika banyak false positive.
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.35"))

# IoU threshold untuk NMS (Non-Maximum Suppression).
IOU_THRESHOLD = float(os.environ.get("IOU_THRESHOLD", "0.45"))

# Ukuran gambar input ke model (harus sama dengan saat training).
MODEL_IMG_SIZE = 640
