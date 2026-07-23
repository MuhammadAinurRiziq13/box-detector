"""
main.py
=======
FastAPI application — entry point untuk CV service deteksi kotak biru/putih.

Endpoints:
  POST /analyze  — analisis gambar, return JSON inside/outside/total
  GET  /health   — health check
"""

import logging

from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.detector import model_loader
from app.detector.pipeline import analyze_image
from app.detector.inference import WhiteBoxNotFoundError
from app.schemas import AnalyzeResponse, ErrorResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app & Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan event dipanggil saat server startup & shutdown.
    Di sini kita pre-load (warm up) model YOLO ke memori
    agar inference request pertama tidak memakan waktu lama.
    """
    logger.info("Starting up Box Detector...")
    try:
        model_loader.load_model_if_needed()
    except Exception as e:
        logger.error(f"Gagal pre-load model saat startup: {e}")
        # Aplikasi tetap jalan, tapi request /analyze akan gagal.
        # Bisa berguna untuk testing /health sebelum training selesai.
    
    yield
    
    logger.info("Shutting down...")


app = FastAPI(
    title="Box Detector",
    description=(
        "REST API mendeteksi kotak biru & kotak putih menggunakan YOLOv8-OBB "
        "lalu mengklasifikasikan containment dengan OpenCV."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["Utility"])
async def health_check() -> dict:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    responses={400: {"model": ErrorResponse}},
    tags=["Detection"],
    summary="Analisis gambar: hitung kotak biru inside/outside kotak putih",
)
async def analyze(
    image: UploadFile = File(..., description="File gambar (JPG/PNG)"),
) -> AnalyzeResponse:
    """
    Menerima 1 file gambar via multipart/form-data (field: `image`).

    Mendeteksi kotak putih dan semua kotak biru (motif hatch diagonal),
    lalu mengklasifikasikan tiap kotak biru sebagai **inside** atau **outside**
    relatif terhadap kotak putih berdasarkan centroid-nya.

    Returns JSON dengan `inside_box`, `outside_box`, dan `total`.
    """
    logger.info(f"Request diterima: filename={image.filename}, content_type={image.content_type}")

    # Baca bytes dari upload
    try:
        image_bytes = await image.read()
    except Exception as exc:
        logger.error(f"Gagal membaca file upload: {exc}")
        return JSONResponse(
            status_code=400,
            content={"error": f"Gagal membaca file: {str(exc)}"},
        )

    # Jalankan pipeline
    try:
        result = analyze_image(image_bytes)
    except ValueError as exc:
        # File bukan gambar valid
        logger.warning(f"File tidak valid: {exc}")
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except WhiteBoxNotFoundError as exc:
        # Kotak putih tidak terdeteksi
        logger.warning(f"Kotak putih tidak ditemukan: {exc}")
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception as exc:
        # Unexpected error — log penuh, kembalikan pesan deskriptif
        logger.exception(f"Error tidak terduga saat memproses gambar: {exc}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Terjadi error internal: {str(exc)}"},
        )

    logger.info(f"Hasil: {result}")
    return AnalyzeResponse(**result)
