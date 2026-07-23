"""
inference.py
============
Inference gambar menggunakan model YOLOv8-OBB.

Menggantikan white_box.py dan blue_box.py (classical CV) dari v1.
"""

import logging
from dataclasses import dataclass

import numpy as np
from ultralytics.engine.results import Results

from app import config
from app.detector import model_loader

logger = logging.getLogger(__name__)


class WhiteBoxNotFoundError(Exception):
    """Raised ketika model YOLO tidak menemukan class white_box dengan confidence cukup."""
    pass


@dataclass
class Detection:
    """Representasi satu objek terdeteksi."""
    class_id: int
    class_name: str
    confidence: float
    obb_corners: np.ndarray  # shape (4, 2) float32


def run_inference(image: np.ndarray) -> list[Detection]:
    """
    Jalankan model YOLOv8-OBB pada gambar.
    Returns list of Detection.
    """
    model = model_loader.get_model()

    # Inference (verbose=False agar log tidak spammy)
    results: list[Results] = model.predict(
        image,
        imgsz=config.MODEL_IMG_SIZE,
        conf=config.CONF_THRESHOLD,
        iou=config.IOU_THRESHOLD,
        verbose=False,
    )

    # YOLO predict return list of Results (1 per input image)
    res = results[0]

    detections = []
    if res.obb is not None:
        # obb.xyxyxyxy memiliki shape (N, 4, 2)
        corners = res.obb.xyxyxyxy.cpu().numpy()
        confs = res.obb.conf.cpu().numpy()
        cls_ids = res.obb.cls.cpu().numpy().astype(int)

        names = res.names  # dict id -> name

        for i in range(len(confs)):
            detections.append(Detection(
                class_id=cls_ids[i],
                class_name=names[cls_ids[i]],
                confidence=confs[i],
                obb_corners=corners[i]
            ))

    return detections


def extract_white_box(detections: list[Detection]) -> np.ndarray:
    """
    Ekstrak 4 titik sudut kotak putih (asumsi max 1, ambil confidence tertinggi).
    Raise WhiteBoxNotFoundError jika tidak ada.
    """
    wb_detections = [d for d in detections if d.class_name == "white_box"]

    if not wb_detections:
        raise WhiteBoxNotFoundError(
            "Tidak ada kotak putih terdeteksi dalam gambar. "
            f"(Conf threshold: {config.CONF_THRESHOLD})"
        )

    # Ambil confidence tertinggi jika >1 (sesuai konfirmasi user)
    best_wb = max(wb_detections, key=lambda d: d.confidence)
    logger.info(f"White box dipilih dengan confidence: {best_wb.confidence:.3f}")

    return best_wb.obb_corners


def extract_blue_centroids(detections: list[Detection]) -> list[tuple[int, int]]:
    """
    Ekstrak centroid dari semua deteksi kotak biru.
    """
    bb_detections = [d for d in detections if d.class_name == "blue_box"]
    logger.info(f"Ditemukan {len(bb_detections)} blue_box (conf threshold: {config.CONF_THRESHOLD})")

    centroids = []
    for bb in bb_detections:
        # Hitung rata-rata 4 titik sudut OBB untuk mendapatkan centroid
        # corners shape: (4, 2)
        mean_xy = bb.obb_corners.mean(axis=0)
        cx, cy = int(mean_xy[0]), int(mean_xy[1])
        centroids.append((cx, cy))

    return centroids
