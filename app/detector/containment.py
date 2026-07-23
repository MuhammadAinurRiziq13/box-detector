"""
containment.py
==============
Klasifikasi centroid kotak biru sebagai inside atau outside kotak putih.

Menggunakan cv2.pointPolygonTest:
  - result >= 0 → inside (di dalam atau tepat di tepi)
  - result < 0  → outside
"""

import cv2
import numpy as np


def classify_boxes(
    white_corners: np.ndarray,
    centroids: list[tuple[int, int]],
) -> tuple[int, int]:
    """
    Klasifikasikan setiap centroid kotak biru sebagai inside/outside kotak putih.

    Parameters
    ----------
    white_corners : np.ndarray
        Array shape (4, 2) — 4 titik sudut kotak putih dari white_box.detect_white_box().
    centroids : list[tuple[int, int]]
        List of (cx, cy) centroid kotak biru dari blue_box.detect_blue_boxes().

    Returns
    -------
    tuple[int, int]
        (inside_count, outside_count)
    """
    inside_count = 0
    outside_count = 0

    # pointPolygonTest membutuhkan float32
    corners_f32 = white_corners.astype(np.float32)

    for cx, cy in centroids:
        # measureDist=False → hanya return 1.0 (inside), 0.0 (on edge), -1.0 (outside)
        result = cv2.pointPolygonTest(corners_f32, (float(cx), float(cy)), False)

        if result >= 0:
            inside_count += 1
        else:
            outside_count += 1

    return inside_count, outside_count
