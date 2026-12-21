# ekstrak_fitur.py — ekstraksi fitur warna untuk Pengenalan Pola
# Berbasis Fitur Warna + SAD. Dibuat 10 Des 2026 (draf).
#
# Satu modul dipakai bersama K-Means dan KNN-SAD supaya
# perbandingannya adil: citra -> resize sisi terpanjang 256 px
# (SISI_MAKS, sama seperti config.baca_citra) -> Gaussian blur 5x5
# (sama seperti jalur warna segmentasi di uji_terbatas.py) ->
# BGR ke YCrCb (urutan kanal OpenCV: Y, Cr, Cb) -> fitur per
# piksel = (Cr, Cb). Kanal Y sengaja tidak dipakai karena paling
# sensitif terhadap pencahayaan.
#
# Cr dan Cb sama-sama rentang 0-255, jadi SAD
# |Cr1-Cr2| + |Cb1-Cb2| bisa dihitung tanpa skala ulang.

import cv2
import numpy as np

SISI_MAKS = 256  # jangan diubah setelah anotasi GT dimulai


def resize_ukuran_kerja(img_bgr, sisi_maks=SISI_MAKS):
    """Resize proporsional: sisi terpanjang = sisi_maks.
    Citra yang sudah lebih kecil dibiarkan apa adanya."""
    h, w = img_bgr.shape[:2]
    skala = sisi_maks / max(h, w)
    if skala >= 1.0:
        return img_bgr
    return cv2.resize(img_bgr, (round(w * skala), round(h * skala)),
                      interpolation=cv2.INTER_AREA)


def ekstrak_fitur(img_bgr, resize=True):
    """Kembalikan (fitur, bentuk, img_kerja).

    fitur     : array float32 (jumlah_piksel, 2), kolom [Cr, Cb]
    bentuk    : (h, w) citra kerja, untuk menyusun label jadi mask
    img_kerja : citra BGR pada ukuran kerja (untuk panel/overlay)
    """
    img = resize_ukuran_kerja(img_bgr) if resize else img_bgr
    ycrcb = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0),
                         cv2.COLOR_BGR2YCrCb)
    fitur = ycrcb[:, :, 1:3].reshape(-1, 2).astype(np.float32)
    return fitur, img.shape[:2], img


if __name__ == "__main__":
    # Uji cepat satu citra: python ekstrak_fitur.py data/crop_yunet/img3.jpg
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/crop_yunet/img3.jpg"
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Tidak bisa membaca {path}")
    fitur, bentuk, _ = ekstrak_fitur(img)
    print(f"{path}: ukuran kerja {bentuk[1]}x{bentuk[0]}, "
          f"fitur {fitur.shape}")
    print(f"Cr  min {fitur[:, 0].min():.0f}  maks {fitur[:, 0].max():.0f}  "
          f"median {np.median(fitur[:, 0]):.0f}")
    print(f"Cb  min {fitur[:, 1].min():.0f}  maks {fitur[:, 1].max():.0f}  "
          f"median {np.median(fitur[:, 1]):.0f}")
