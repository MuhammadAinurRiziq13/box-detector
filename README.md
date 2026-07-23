# Box Detector

REST API berbasis **FastAPI** untuk mendeteksi keberadaan kotak biru bermotif hatch diagonal di dalam maupun di luar kotak putih. 

Sistem ini menggunakan **Deep Learning (AI)** dengan arsitektur **YOLOv8-OBB (Oriented Bounding Box)** untuk memberikan tingkat akurasi tinggi dan mengatasi permasalahan variasi pencahayaan, rotasi yang ekstrem, serta kondisi *noise* pada gambar.

---

## 🚀 Fitur Utama
- **Deep Learning Detection:** Menggunakan Ultralytics YOLOv8-OBB yang *robust* terhadap rotasi gambar (hingga kemiringan sembarang derajat).
- **Synthetic Data Training:** Model dilatih menggunakan generator dataset sintetis tanpa memerlukan ribuan data asli secara manual.
- **FastAPI Backend:** API yang sangat cepat dengan dokumentasi otomatis (Swagger UI).
- **Model Caching:** Model YOLO dimuat ke memori saat server *startup* (via Lifespan event) sehingga inferensi per-gambar memakan waktu sangat minim.

---

## 🛠️ Cara Instalasi & Persiapan

### Prasyarat
- Python 3.12 (Disarankan menggunakan virtual environment `.venv`)
- GPU NVIDIA (Opsional tapi sangat disarankan untuk proses *training*)
- pip

### 1. Install Dependencies

Buka terminal, masuk ke folder proyek, dan jalankan:
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> **Catatan untuk Pengguna GPU (CUDA):**
> Jika kamu memiliki GPU NVIDIA dan ingin mempercepat proses deteksi/training, pastikan menginstall PyTorch versi CUDA (misal cu121):
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --force-reinstall
> ```

---

## 🏃 Cara Menjalankan API Server

### Development (dengan auto-reload)

Jalankan server Uvicorn dari terminal:
```bash
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

> Saat dijalankan, server akan memuat file `models/best.pt`. Tunggu hingga muncul tulisan `Application startup complete`.

Server berjalan di: `http://localhost:8000`

### Dokumentasi API interaktif (Swagger UI)
Cara paling mudah untuk melakukan *testing* visual (Upload File):
Buka browser dan arahkan ke: **[http://localhost:8000/docs](http://localhost:8000/docs)**

---

## 🧪 Cara Menjalankan Acceptance Test (Pytest)

Aplikasi dilengkapi dengan skenario uji coba menggunakan `pytest` untuk 4 gambar studi kasus.
Pastikan file asli bernama `gambar1.png`, `gambar2.png`, `gambar3.png`, `gambar4.png` diletakkan di dalam folder `tests/test_images/`.

Jalankan perintah berikut:
```bash
.venv\Scripts\python.exe -m pytest tests/test_api.py -v
```

Semua tes akan mengunggah gambar tersebut ke fungsi deteksi dan mencocokkan jumlah *inside/outside* dengan kunci jawaban asli.

---

## 📡 Penggunaan API via cURL

### 1. Health Check
```bash
curl http://localhost:8000/health
# Response: {"status": "ok"}
```

### 2. Analisis Gambar
(Pastikan parameter form-datanya bernama **`image`**)
```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "image=@tests/test_images/gambar1.png"
```

**Response Sukses (200):**
```json
{
  "status": "success",
  "white_box": {
    "center": [300.5, 400.2],
    "width": 150.0,
    "height": 150.0,
    "angle": 15.0
  },
  "inside_box": 9,
  "outside_box": 0,
  "total": 9
}
```

---

## 🧠 Cara Melakukan Training Model (Opsional)

Jika ke depannya kamu menjumpai gambar dengan variasi baru yang gagal terdeteksi, kamu tidak perlu mengganti kode API. Cukup perbesar variasi augmentasi di *Synthetic Data Generator* lalu latih ulang modelnya.

**1. Generate Dataset Sintetis (1600 Train / 400 Val)**
Akan membuat gambar-gambar simulasi berserta label txt (YOLO OBB format).
```bash
.venv\Scripts\python.exe training\generate_synthetic_data.py
```
*(Membutuhkan waktu sekitar 15-20 detik)*

**2. Jalankan Proses Training**
Model akan di-*fine-tune* dari base `yolov8n-obb.pt` sebanyak 50 Epoch.
```bash
.venv\Scripts\python.exe training\train.py
```
*(Membutuhkan waktu ~5-10 menit dengan GPU. File terbaik otomatis tersalin ke `models/best.pt` ketika selesai)*

---

## 🐳 Docker

Membangun image dan menjalankan kontainer:

**Build:**
```bash
docker build -t box-detector .
```

**Run:**
```bash
docker run -p 8000:8000 box-detector
```

---

## 📂 Struktur Direktori

```text
box-detector/
├── app/
│   ├── main.py              # Entry point FastAPI
│   ├── config.py            # Konfigurasi Threshold (CONF_THRESHOLD, IOU_THRESHOLD)
│   ├── schemas.py           # Pydantic Response Models
│   └── detector/
│       ├── model_loader.py  # Sistem cache untuk model Ultralytics
│       ├── inference.py     # Parsing hasil prediksi dari YOLOv8-OBB
│       ├── containment.py   # Logika Geometri (OpenCV pointPolygonTest)
│       └── pipeline.py      # Orkestrasi fungsi deteksi & hitung
├── models/
│   └── best.pt              # Hasil training YOLOv8-OBB terbaik (WAJIB ADA)
├── tests/
│   ├── test_images/         # Tempat menaruh gambar asli untuk Acceptance Test
│   └── test_api.py          # Pytest suite
├── training/
│   ├── generate_synthetic_data.py # Script pembuat dataset & label augmentasi
│   ├── train.py             # Script eksekusi training Ultralytics
│   └── data.yaml            # Konfigurasi path dataset YOLO
├── Dockerfile
├── requirements.txt
└── README.md
```
