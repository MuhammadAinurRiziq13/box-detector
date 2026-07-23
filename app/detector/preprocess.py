"""
preprocess.py
=============
Utilitas untuk memuat dan memvalidasi gambar dari raw bytes.
"""

import cv2
import numpy as np


def load_image(image_bytes: bytes) -> np.ndarray:
    """
    Decode raw bytes menjadi numpy array BGR.

    Parameters
    ----------
    image_bytes : bytes
        Konten file gambar (jpg/png/dll).

    Returns
    -------
    np.ndarray
        Gambar dalam format BGR (H, W, 3).

    Raises
    ------
    ValueError
        Jika bytes tidak dapat di-decode sebagai gambar valid.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(
            "File yang diunggah bukan gambar valid atau format tidak didukung. "
            "Gunakan format JPG atau PNG."
        )

    return image
