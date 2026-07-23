"""
test_api.py
===========
Test suite untuk Box Detector.

Struktur test:
  - test_health_endpoint      → GET /health harus return {"status": "ok"}
  - test_invalid_file         → upload file non-gambar → 400
  - test_no_white_box         → upload gambar tanpa kotak putih → 400
  - test_gambar_1..4          → 4 acceptance test dari brief §6
                                (di-skip jika file gambar belum tersedia)

Cara run:
  pytest tests/test_api.py -v               # semua test
  pytest tests/test_api.py -v -k "not gambar"   # hanya unit test (tanpa gambar)
"""

import io
import os
import pathlib

import numpy as np
import pytest
from httpx2 import ASGITransport, AsyncClient
from starlette.testclient import TestClient

from app.main import app

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

client = TestClient(app)

TEST_IMAGES_DIR = pathlib.Path(__file__).parent / "test_images"


def _image_path(filename: str) -> pathlib.Path:
    return TEST_IMAGES_DIR / filename


def _skip_if_missing(filename: str):
    """Marker: skip test jika file gambar belum tersedia."""
    path = _image_path(filename)
    return pytest.mark.skipif(
        not path.exists(),
        reason=f"File gambar '{filename}' belum tersedia di tests/test_images/.",
    )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _upload_image(filepath: pathlib.Path):
    """Helper: POST /analyze dengan file gambar dari disk."""
    with open(filepath, "rb") as f:
        response = client.post(
            "/analyze",
            files={"image": (filepath.name, f, "image/png")},
        )
    return response


def _make_plain_white_image_bytes() -> bytes:
    """
    Buat gambar hitam solid 200x200 — tidak ada area putih sama sekali,
    sehingga white_box detector pasti tidak menemukan kontur valid → return 400.
    """
    import cv2
    img = np.zeros((200, 200, 3), dtype=np.uint8)  # hitam solid
    _, encoded = cv2.imencode(".png", img)
    return encoded.tobytes()


def _make_invalid_bytes() -> bytes:
    """Bytes acak yang bukan gambar."""
    return b"this is not an image file at all!!!"


# ---------------------------------------------------------------------------
# Unit Tests (tidak butuh gambar asli)
# ---------------------------------------------------------------------------


def test_health_endpoint():
    """GET /health harus return HTTP 200 dan {"status": "ok"}."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_invalid_file_returns_400():
    """Upload file bukan gambar harus return HTTP 400 dengan field 'error'."""
    fake_bytes = _make_invalid_bytes()
    response = client.post(
        "/analyze",
        files={"image": ("not_an_image.txt", io.BytesIO(fake_bytes), "text/plain")},
    )
    assert response.status_code == 400
    data = response.json()
    assert "error" in data
    assert len(data["error"]) > 0


def test_no_white_box_returns_400():
    """Upload gambar tanpa kotak putih valid harus return HTTP 400."""
    img_bytes = _make_plain_white_image_bytes()
    response = client.post(
        "/analyze",
        files={"image": ("plain.png", io.BytesIO(img_bytes), "image/png")},
    )
    assert response.status_code == 400
    data = response.json()
    assert "error" in data


# ---------------------------------------------------------------------------
# Acceptance Tests (§6) — membutuhkan gambar asli di tests/test_images/
# ---------------------------------------------------------------------------


@_skip_if_missing("gambar1.png")
def test_image_1():
    """
    gambar1.png
    Expected: inside=9, outside=0, total=9
    """
    response = _upload_image(_image_path("gambar1.png"))
    assert response.status_code == 200, f"Response error: {response.text}"
    data = response.json()
    assert data["inside_box"] == 9, f"Expected inside=9, got {data['inside_box']}"
    assert data["outside_box"] == 0, f"Expected outside=0, got {data['outside_box']}"
    assert data["total"] == 9, f"Expected total=9, got {data['total']}"


@_skip_if_missing("gambar2.png")
def test_image_2():
    """
    gambar2.png
    Expected: inside=7, outside=2, total=9
    """
    response = _upload_image(_image_path("gambar2.png"))
    assert response.status_code == 200, f"Response error: {response.text}"
    data = response.json()
    assert data["inside_box"] == 7, f"Expected inside=7, got {data['inside_box']}"
    assert data["outside_box"] == 2, f"Expected outside=2, got {data['outside_box']}"
    assert data["total"] == 9, f"Expected total=9, got {data['total']}"


@_skip_if_missing("gambar3.png")
def test_image_3():
    """
    gambar3.png: kotak putih rotated, 5 di dalam, 4 di luar (vertikal kanan).
    Expected: inside=5, outside=4, total=9
    """
    response = _upload_image(_image_path("gambar3.png"))
    assert response.status_code == 200, f"Response error: {response.text}"
    data = response.json()
    assert data["inside_box"] == 5, f"Expected inside=5, got {data['inside_box']}"
    assert data["outside_box"] == 4, f"Expected outside=4, got {data['outside_box']}"
    assert data["total"] == 9, f"Expected total=9, got {data['total']}"


@_skip_if_missing("gambar4.png")
def test_image_4():
    """
    gambar4.png
    Expected: inside=0, outside=9, total=9
    """
    response = _upload_image(_image_path("gambar4.png"))
    assert response.status_code == 200, f"Response error: {response.text}"
    data = response.json()
    assert data["inside_box"] == 0, f"Expected inside=0, got {data['inside_box']}"
    assert data["outside_box"] == 9, f"Expected outside=9, got {data['outside_box']}"
    assert data["total"] == 9, f"Expected total=9, got {data['total']}"
