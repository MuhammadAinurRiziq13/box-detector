"""
pipeline.py
===========
Orkestrasi seluruh langkah deteksi (v2 - YOLO).

Flow:
  preprocess -> inference YOLO -> parse classes -> containment -> result
"""

import logging

from app.detector import preprocess, inference, containment

logger = logging.getLogger(__name__)


def analyze_image(image_bytes: bytes) -> dict:
    """
    Jalankan pipeline penuh: load gambar → inferensi YOLO → parse kotak → containment.
    """
    # 1. Load & validasi gambar
    image = preprocess.load_image(image_bytes)
    h, w = image.shape[:2]
    logger.info(f"Gambar dimuat: {w}x{h} px")

    # 2. Inferensi objek dengan YOLOv8-OBB
    detections = inference.run_inference(image)
    logger.info(f"Total {len(detections)} objek dideteksi oleh model")

    # 3. Ekstrak Kotak Putih & Kotak Biru
    white_corners = inference.extract_white_box(detections)
    blue_centroids = inference.extract_blue_centroids(detections)

    # 4. Klasifikasi Containment (geometri pointPolygonTest)
    inside, outside = containment.classify_boxes(white_corners, blue_centroids)
    logger.info(f"Hasil klasifikasi → inside: {inside}, outside: {outside}, total: {inside + outside}")

    return {
        "inside_box": inside,
        "outside_box": outside,
        "total": inside + outside,
    }
