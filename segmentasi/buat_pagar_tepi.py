# buat_pagar_tepi.py — Tahap 3 rakitan: peta tepi Canny berbasis median
# Dibuat 9 Des 2026 malam. Rumus ambang dari buku referensi Bab 2:
#   bawah = maks(0, 0,7 x median)   atas = min(255, 1,3 x median)
# Jalur tepi memakai FILTER MEDIAN lebih dulu (buku: median mengurangi
# derau sambil mempertahankan tepi) — berbeda dari jalur warna yang
# memakai Gaussian. TEBAL_BARRIER bisa diuji 3 vs 7 pada himpunan setel;
# nilai yang selama ini dipilih Nabil adalah 7.

import cv2
import numpy as np

TEBAL_BARRIER = 7     # pilihan Nabil; uji banding 3 pada Tahap 6
KERNEL_MEDIAN = 5     # kernel filter median jalur tepi (uji pertama: 5)
FAKTOR_BAWAH = 0.7
FAKTOR_ATAS = 1.3


def buat_pagar_tepi(img_bgr, tebal=TEBAL_BARRIER, kernel_median=KERNEL_MEDIAN):
    """Citra BGR -> peta tepi biner (0/255) yang sudah ditebalkan.
    Mengembalikan (tepi, ambang_bawah, ambang_atas)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    halus = cv2.medianBlur(gray, kernel_median)
    median = float(np.median(halus))
    bawah = max(0.0, FAKTOR_BAWAH * median)
    atas = min(255.0, FAKTOR_ATAS * median)
    tepi = cv2.Canny(halus, bawah, atas)
    if tebal and tebal > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tebal, tebal))
        tepi = cv2.dilate(tepi, kernel)
    return tepi, bawah, atas


if __name__ == "__main__":
    import sys

    from config import baca_citra, daftar_citra, DIR_HASIL

    semua = {p.name: p for p in daftar_citra()}
    nama_list = sys.argv[1:] or ["img10_wajah01.jpg", "img26_wajah01.jpg",
                                 "img16_wajah01.jpg"]
    folder = DIR_HASIL / "tepi"
    folder.mkdir(exist_ok=True)
    for nama in nama_list:
        if nama not in semua:
            print(f"Lewati {nama}: tidak ditemukan")
            continue
        img = baca_citra(semua[nama])
        tepi, bawah, atas = buat_pagar_tepi(img)
        cv2.imwrite(str(folder / nama.replace(".jpg", ".png")), tepi)
        print(f"{nama:28s} ambang Canny {bawah:.0f}-{atas:.0f}  "
              f"tepi {100.0 * np.count_nonzero(tepi) / tepi.size:.1f}%")
    print(f"Peta tepi tersimpan di {folder}")
