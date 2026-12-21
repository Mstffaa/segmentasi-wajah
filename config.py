from pathlib import Path

ROOT = Path(__file__).parent
DIR_CROP = ROOT / "data" / "crop_yunet"
DIR_GT = ROOT / "data" / "gt"
DIR_HASIL = ROOT / "hasil"
DIR_HASIL.mkdir(exist_ok=True)

UKURAN = (256, 256)   # ukuran seragam semua citra (lebar, tinggi)
EKSTENSI = ("*.jpg", "*.jpeg", "*.png")


def daftar_citra():
    paths = []
    for e in EKSTENSI:
        paths += list(DIR_CROP.glob(f"**/{e}"))
    return sorted(paths)

import cv2

SISI_MAKS = 256


def baca_citra(path):
    """Baca citra, lalu kecilkan/besarkan dengan proporsi tetap."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Gagal membaca: {path}")
    h, w = img.shape[:2]
    skala = SISI_MAKS / max(h, w)
    interp = cv2.INTER_AREA if skala < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * skala), round(h * skala)), interpolation=interp)