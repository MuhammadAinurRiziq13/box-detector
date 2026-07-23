"""
generate_synthetic_data.py
==========================
Generate dataset sintetis untuk training YOLOv8-OBB.

Setiap gambar berisi:
- 1 "kotak putih" (rectangle dengan outline hitam tebal, bisa rotated)
- 0–12 "kotak biru" (rectangle dengan motif hatch diagonal biru, outline hitam)

Label format: YOLO-OBB (class_id x1 y1 x2 y2 x3 y3 x4 y4) — semua ternormalisasi.
  class 0 = white_box
  class 1 = blue_box

Jalankan: python training/generate_synthetic_data.py
Output  : training/dataset/{images,labels}/{train,val}/
"""

import math
import os
import random
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TOTAL_IMAGES = 2000
TRAIN_RATIO = 0.8
IMG_SIZE = 640          # piksel (persegi)
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "dataset")

# Ukuran kotak putih (min/max fraksi dari IMG_SIZE)
WHITE_BOX_MIN_FRAC = 0.30
WHITE_BOX_MAX_FRAC = 0.70

# Ukuran kotak biru (piksel)
BLUE_BOX_MIN_PX = 30
BLUE_BOX_MAX_PX = 80

# Warna biru (BGR) — sedikit variasi
BLUE_BASE_BGR = (220, 150, 50)   # biru cerah (OpenCV BGR)

# Outline thickness
WHITE_OUTLINE_THICKNESS = 6
BLUE_OUTLINE_THICKNESS = 3
HATCH_THICKNESS = 2
HATCH_SPACING = 12       # jarak antar garis hatch (piksel)


# ---------------------------------------------------------------------------
# Helper: rotate polygon points
# ---------------------------------------------------------------------------
def rotate_points(pts: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """Rotasi array of points (N,2) terhadap (cx, cy)."""
    angle_rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    pts = pts.astype(float)
    pts[:, 0] -= cx
    pts[:, 1] -= cy
    rotated = np.stack([
        pts[:, 0] * cos_a - pts[:, 1] * sin_a,
        pts[:, 0] * sin_a + pts[:, 1] * cos_a,
    ], axis=1)
    rotated[:, 0] += cx
    rotated[:, 1] += cy
    return rotated


def box_to_4pts(x, y, w, h) -> np.ndarray:
    """(x,y,w,h) axis-aligned → 4 corner points TL, TR, BR, BL."""
    return np.array([
        [x, y], [x + w, y], [x + w, y + h], [x, y + h]
    ], dtype=float)


def pts_to_yolo_obb(pts: np.ndarray, img_size: int) -> str:
    """4 points (4,2) → string YOLO-OBB normalized."""
    norm = pts / img_size
    norm = np.clip(norm, 0, 1)
    return " ".join(f"{v:.6f}" for v in norm.flatten())


# ---------------------------------------------------------------------------
# Draw hatch-filled rectangle (rotated)
# ---------------------------------------------------------------------------
def draw_blue_box(canvas: np.ndarray, pts: np.ndarray, blue_bgr: tuple):
    """Gambar kotak biru bermotif hatch diagonal di atas canvas."""
    pts_int = pts.astype(np.int32)

    # Bounding rect untuk hatch region
    x_min = max(0, int(pts[:, 0].min()))
    y_min = max(0, int(pts[:, 1].min()))
    x_max = min(canvas.shape[1] - 1, int(pts[:, 0].max()))
    y_max = min(canvas.shape[0] - 1, int(pts[:, 1].max()))

    # Buat mask kotak biru
    mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts_int], 255)

    # Gambar garis hatch diagonal di dalam mask
    step = HATCH_SPACING
    for offset in range(-(y_max - y_min + x_max - x_min), x_max - x_min + y_max - y_min, step):
        # Garis diagonal (kiri atas ke kanan bawah)
        x1 = x_min + offset
        y1 = y_min
        x2 = x_min
        y2 = y_min + offset
        # Clip ke bounding box
        pt1 = (max(x_min, x1), max(y_min, y1))
        pt2 = (min(x_max, x_min + offset + (y_max - y_min)), min(y_max, y_min + offset + (x_max - x_min)))
        # Gambar di canvas temp
        temp = np.zeros_like(canvas)
        cv2.line(temp, (x_min + max(0, offset), y_min),
                       (x_min, y_min + max(0, offset)),
                       blue_bgr, HATCH_THICKNESS)
        # Hanya dalam mask
        canvas[mask > 0] = np.where(
            temp[mask > 0].any(axis=1, keepdims=True),
            temp[mask > 0],
            canvas[mask > 0]
        )

    # Lebih mudah: gambar hatch via cv2.line dengan mask
    # Reset dan pakai pendekatan sederhana
    temp_hatch = np.full_like(canvas, 255)
    for d in range(-(x_max - x_min + y_max - y_min), x_max - x_min + y_max - y_min + step, step):
        x1 = x_min + d
        y1 = y_min
        x2 = x_min
        y2 = y_min + d
        cv2.line(temp_hatch, (x1, y1), (x_max, y_min + (x_max - x_min - d)),
                 blue_bgr, HATCH_THICKNESS)

    # Apply mask: area dalam polygon → ambil dari temp_hatch
    mask3 = np.stack([mask, mask, mask], axis=2)
    canvas[:] = np.where(mask3 > 0, temp_hatch, canvas)

    # Outline hitam
    cv2.polylines(canvas, [pts_int], True, (0, 0, 0), BLUE_OUTLINE_THICKNESS)


def draw_blue_box_v2(canvas: np.ndarray, pts: np.ndarray, blue_bgr: tuple, rng: random.Random):
    """Versi perbaikan: Gambar garis hatch BIRU (bukan background solid biru)."""
    pts_int = pts.astype(np.int32)
    
    # Isi putih agar background di dalam kotak tidak transparan berbayang 
    cv2.fillPoly(canvas, [pts_int], (255, 255, 255))
    
    # Bounding box untuk hatch
    x_min = int(pts[:, 0].min())
    y_min = int(pts[:, 1].min())
    x_max = int(pts[:, 0].max())
    y_max = int(pts[:, 1].max())
    
    # Mask
    mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts_int], 255)
    
    # Randomize hatch properties
    hatch_spacing = rng.randint(8, 16)
    hatch_thickness = rng.randint(1, 3)
    outline_thickness = rng.randint(2, 4)
    
    # Gambar garis BIRU diagonal
    span = (x_max - x_min) + (y_max - y_min)
    for d in range(-span, span + hatch_spacing, hatch_spacing):
        p1 = (x_min + d, y_min)
        p2 = (x_max, y_min + (x_max - x_min - d))
        temp = canvas.copy()
        cv2.line(temp, p1, p2, blue_bgr, hatch_thickness)
        canvas[mask > 0] = temp[mask > 0]
        
    # Outline hitam
    cv2.polylines(canvas, [pts_int], True, (0, 0, 0), outline_thickness)


# ---------------------------------------------------------------------------
# Generate single image
# ---------------------------------------------------------------------------
def generate_image(seed: int) -> tuple[np.ndarray, list[tuple]]:
    """
    Generate satu gambar sintetis.
    Returns: (image_bgr, labels)
      labels = list of (class_id, pts_4x2)
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    canvas = np.full((IMG_SIZE, IMG_SIZE, 3), 255, dtype=np.uint8)
    labels = []

    # --- Kotak Putih ---
    angle_deg = rng.uniform(0, 360)
    wb_w = rng.randint(int(IMG_SIZE * WHITE_BOX_MIN_FRAC), int(IMG_SIZE * WHITE_BOX_MAX_FRAC))
    wb_h = rng.randint(int(IMG_SIZE * WHITE_BOX_MIN_FRAC), int(IMG_SIZE * WHITE_BOX_MAX_FRAC))

    # Center: pastikan tidak terlalu pinggir
    margin = int(IMG_SIZE * 0.1)
    cx_w = rng.randint(margin + wb_w // 2, IMG_SIZE - margin - wb_w // 2)
    cy_w = rng.randint(margin + wb_h // 2, IMG_SIZE - margin - wb_h // 2)

    white_pts = box_to_4pts(cx_w - wb_w // 2, cy_w - wb_h // 2, wb_w, wb_h)
    white_pts = rotate_points(white_pts, cx_w, cy_w, angle_deg)

    # Gambar kotak putih (outline hitam tebal di atas background putih)
    pts_int = white_pts.astype(np.int32)
    # Fill putih sudah ada (background), gambar outline saja
    cv2.polylines(canvas, [pts_int], True, (0, 0, 0), WHITE_OUTLINE_THICKNESS)

    labels.append((0, white_pts.copy()))

    # --- Kotak Biru ---
    # Tentukan jumlah total dan distribusi inside/outside
    n_blue = rng.randint(0, 12)

    # Kasus khusus: 10% chance semua di luar, 5% chance 0 kotak biru
    scenario = rng.random()
    if scenario < 0.05:
        n_blue = 0
    elif scenario < 0.15:
        # semua di luar
        n_inside = 0
        n_outside = rng.randint(4, 12)
        n_blue = n_outside
    else:
        n_inside = rng.randint(0, n_blue)
        n_outside = n_blue - n_inside

    blue_bgr = (
        rng.randint(180, 255),
        rng.randint(100, 170),
        rng.randint(20, 70),
    )

    # Polygon kotak putih untuk pointPolygonTest
    white_pts_f32 = white_pts.astype(np.float32)

    placed = 0
    attempts = 0
    target_inside = n_inside if scenario >= 0.15 else 0
    target_outside = n_blue - target_inside

    inside_placed = 0
    outside_placed = 0
    existing_boxes = []

    while placed < n_blue and attempts < 500:
        attempts += 1
        bb_w = rng.randint(BLUE_BOX_MIN_PX, BLUE_BOX_MAX_PX)
        bb_h = rng.randint(BLUE_BOX_MIN_PX, BLUE_BOX_MAX_PX)
        angle_b = rng.uniform(0, 10)  # kotak biru sedikit rotated

        if inside_placed < target_inside:
            # Coba taruh di dalam kotak putih
            # Sample titik di dalam bounding rect kotak putih
            for _ in range(20):
                t = rng.uniform(0.15, 0.85)
                s = rng.uniform(0.15, 0.85)
                center = (
                    white_pts[0] * (1 - t) * (1 - s) +
                    white_pts[1] * t * (1 - s) +
                    white_pts[2] * t * s +
                    white_pts[3] * (1 - t) * s
                )
                cx_b, cy_b = float(center[0]), float(center[1])
                result = cv2.pointPolygonTest(white_pts_f32, (cx_b, cy_b), False)
                if result >= 0:
                    break
            else:
                continue
        else:
            # Taruh di luar
            max_tries = 30
            found = False
            for _ in range(max_tries):
                side = rng.randint(0, 3)
                if side == 0:
                    cx_b = rng.uniform(20, IMG_SIZE - 20)
                    cy_b = rng.uniform(20, IMG_SIZE * 0.15)
                elif side == 1:
                    cx_b = rng.uniform(IMG_SIZE * 0.85, IMG_SIZE - 20)
                    cy_b = rng.uniform(20, IMG_SIZE - 20)
                elif side == 2:
                    cx_b = rng.uniform(20, IMG_SIZE - 20)
                    cy_b = rng.uniform(IMG_SIZE * 0.85, IMG_SIZE - 20)
                else:
                    cx_b = rng.uniform(20, IMG_SIZE * 0.15)
                    cy_b = rng.uniform(20, IMG_SIZE - 20)
                result = cv2.pointPolygonTest(white_pts_f32, (cx_b, cy_b), False)
                if result < 0:
                    found = True
                    break
            if not found:
                continue

        blue_pts = box_to_4pts(cx_b - bb_w // 2, cy_b - bb_h // 2, bb_w, bb_h)
        blue_pts = rotate_points(blue_pts, cx_b, cy_b, angle_b)

        # Clip ke canvas
        if (blue_pts[:, 0].min() < 0 or blue_pts[:, 0].max() > IMG_SIZE or
                blue_pts[:, 1].min() < 0 or blue_pts[:, 1].max() > IMG_SIZE):
            continue

        # Cek Overlap (berdasarkan jarak antar titik tengah)
        overlap = False
        for (ex, ey, ew, eh) in existing_boxes:
            dist = math.hypot(cx_b - ex, cy_b - ey)
            # Jika jarak pusat lebih kecil dari ukuran kotak, berarti mereka saling tindih
            if dist < max(bb_w, ew) * 0.85:
                overlap = True
                break
        
        if overlap:
            continue

        draw_blue_box_v2(canvas, blue_pts, blue_bgr, rng)
        labels.append((1, blue_pts.copy()))
        existing_boxes.append((cx_b, cy_b, bb_w, bb_h))
        
        placed += 1
        result_check = cv2.pointPolygonTest(white_pts_f32, (cx_b, cy_b), False)
        if result_check >= 0:
            inside_placed += 1
        else:
            outside_placed += 1

    # Gambar ulang outline kotak putih DI ATAS kotak biru (agar tidak tertutup)
    cv2.polylines(canvas, [white_pts.astype(np.int32)], True, (0, 0, 0), WHITE_OUTLINE_THICKNESS)

    return canvas, labels


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    random.seed(42)

    n_train = int(TOTAL_IMAGES * TRAIN_RATIO)
    n_val = TOTAL_IMAGES - n_train

    for split, count, start_idx in [("train", n_train, 0), ("val", n_val, n_train)]:
        img_dir = os.path.join(OUTPUT_DIR, "images", split)
        lbl_dir = os.path.join(OUTPUT_DIR, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        print(f"Generating {count} images for {split}...")
        for i in range(count):
            seed = start_idx + i
            image, labels = generate_image(seed)

            img_path = os.path.join(img_dir, f"img_{seed:05d}.png")
            lbl_path = os.path.join(lbl_dir, f"img_{seed:05d}.txt")

            cv2.imwrite(img_path, image)

            with open(lbl_path, "w") as f:
                for class_id, pts in labels:
                    coords = pts_to_yolo_obb(pts, IMG_SIZE)
                    f.write(f"{class_id} {coords}\n")

            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{count} done")

    print(f"\nDataset generated at: {OUTPUT_DIR}")
    print(f"  Train: {n_train} images")
    print(f"  Val  : {n_val} images")


if __name__ == "__main__":
    main()
