"""
model_loader.py
===============
Utility untuk load model YOLOv8-OBB.
Dipisahkan dari inference.py agar bisa di-load saat aplikasi startup (lifespan)
dan di-cache di memori (Singleton-like pattern).
"""

import logging
import os

from ultralytics import YOLO

from app import config

logger = logging.getLogger(__name__)

_model: YOLO | None = None


def load_model_if_needed():
    """Load model ke memory (jika belum diload)."""
    global _model
    if _model is None:
        model_path = config.MODEL_PATH
        if not os.path.exists(model_path):
            logger.warning(
                f"Model file tidak ditemukan di: {model_path}. "
                "Jika ini saat development/testing awal dan training belum jalan, "
                "inference akan gagal. Pastikan sudah menjalankan training."
            )
            # Jangan raise exception di sini agar app masih bisa start (misal untuk /health)
            return

        logger.info(f"Loading YOLOv8-OBB model dari {model_path}...")
        _model = YOLO(model_path)
        logger.info("Model berhasil dimuat ke memory.")


def get_model() -> YOLO:
    """Mendapatkan instance YOLO model, raise error jika belum ada/gagal load."""
    global _model
    if _model is None:
        load_model_if_needed()

    if _model is None:
        raise RuntimeError(
            f"Gagal memuat model. File tidak ditemukan di {config.MODEL_PATH}"
        )
    return _model
