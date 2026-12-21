# buat_trimap.py — Tahap 2 rakitan: membuat TRIMAP (putih 255 / abu 128 / hitam 0)
# Dibuat 9 Des 2026 malam berdasarkan kode terdokumentasi di DOKUMENTASI_CODE.md
# (config.py, 01, 04, 05). File proyek lama TIDAK diubah; file ini mengimpor
# 04_adaptif dan memakai ulang mask_adaptif() + peta_halus() apa adanya.
#
# Definisi:
# - PUTIH  = lolos rentang warna KETAT dan lolos tekstur ketat (yakin kulit)
# - ABU    = zona ragu: lolos rentang LONGGAR tapi tidak lolos ketat, ATAU
#            lolos warna ketat tetapi gagal tekstur secara TIPIS
#            (std_lokal <= 1,5 x T_LONGGAR) — aturan tekstur tipis yang
#            sudah diputuskan, rancangan sendiri (bukan dari buku)
# - HITAM  = sisanya (yakin bukan kulit)
# Trimap disimpan sebagai PNG (BUKAN JPG — kompresi JPG membuat nilai abu liar).
#
# Asal nilai parameter:
# - KETAT   = nilai bawaan 04_adaptif.py versi dokumentasi
#             (K_C 4,0; K_Y_BAWAH 2,0; K_Y_ATAS 6,0; MIN_Y_BAWAH 12;
#              MIN_Y_ATAS 40; T_TEKSTUR 12)
# - LONGGAR = pilihan Nabil yang berlaku di 06 (K_Y_BAWAH 7; T_TEKSTUR 18).
#             MIN_Y_BAWAH longgar memakai 12 dari dokumentasi — nilai
#             penimpaan 06 yang sebenarnya belum diketahui (06 belum ada).

import importlib

import cv2
import numpy as np

from config import baca_citra, daftar_citra, DIR_HASIL

A = importlib.import_module("04_adaptif")

PARAM_KETAT = dict(K_C=4.0, K_Y_BAWAH=2.0, K_Y_ATAS=6.0,
                   MIN_Y_BAWAH=12, MIN_Y_ATAS=40, T_TEKSTUR=12)
PARAM_LONGGAR = dict(K_C=4.0, K_Y_BAWAH=7.0, K_Y_ATAS=6.0,
                     MIN_Y_BAWAH=12, MIN_Y_ATAS=40, T_TEKSTUR=18)
FAKTOR_TEKSTUR_TIPIS = 1.5   # gagal tekstur <= 1,5 x T_LONGGAR -> abu
K_STD = 7                    # kernel peta std lokal, sama dengan peta_halus()

ABU = 128


def _mask_dengan(ycrcb, patch, param):
    """Jalankan mask_adaptif() dengan parameter sementara, lalu kembalikan
    global 04 ke nilai semula (cara yang sama seperti penimpaan di 06,
    tetapi eksplisit dan tidak menetap)."""
    simpan = {k: getattr(A, k) for k in
              ("K_C", "K_Y_BAWAH", "K_Y_ATAS", "MIN_Y_BAWAH", "MIN_Y_ATAS")}
    try:
        for k, v in param.items():
            if k != "T_TEKSTUR":
                setattr(A, k, v)
        mask, _, _ = A.mask_adaptif(ycrcb, patch)
        return mask
    finally:
        for k, v in simpan.items():
            setattr(A, k, v)


def peta_std(img_bgr, k=K_STD):
    """Peta simpangan baku lokal — rumus yang sama dengan peta_halus() di 04,
    tetapi mengembalikan nilai std-nya (bukan biner) agar aturan tekstur
    tipis bisa memakai jaraknya dari ambang."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rata = cv2.blur(gray, (k, k))
    rata_kuadrat = cv2.blur(gray * gray, (k, k))
    return np.sqrt(np.maximum(rata_kuadrat - rata * rata, 0))


def buat_trimap(img_bgr, patch):
    """Citra BGR (sudah di-resize) + dict patch -> trimap uint8 (0/128/255)
    dan dict statistik persentase."""
    # jalur warna: Gaussian 5x5 -> YCrCb (pola yang sama dengan 05)
    ycrcb = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0),
                         cv2.COLOR_BGR2YCrCb)
    warna_ketat = _mask_dengan(ycrcb, patch, PARAM_KETAT) > 0
    warna_longgar = _mask_dengan(ycrcb, patch, PARAM_LONGGAR) > 0
    std = peta_std(img_bgr)

    t_ketat = PARAM_KETAT["T_TEKSTUR"]
    t_longgar = PARAM_LONGGAR["T_TEKSTUR"]
    putih = warna_ketat & (std <= t_ketat)
    lolos_longgar = warna_longgar & (std <= t_longgar)
    tekstur_tipis = warna_ketat & (std <= FAKTOR_TEKSTUR_TIPIS * t_longgar)
    abu = (lolos_longgar | tekstur_tipis) & ~putih

    trimap = np.zeros(img_bgr.shape[:2], np.uint8)
    trimap[abu] = ABU
    trimap[putih] = 255
    total = trimap.size
    stats = {
        "putih": 100.0 * np.count_nonzero(trimap == 255) / total,
        "abu": 100.0 * np.count_nonzero(trimap == ABU) / total,
        "hitam": 100.0 * np.count_nonzero(trimap == 0) / total,
    }
    return trimap, stats


def patch_untuk(nama):
    return {**A.PATCH_UMUM, **A.PATCH_KHUSUS.get(nama, {})}


if __name__ == "__main__":
    import sys

    semua = {p.name: p for p in daftar_citra()}
    nama_list = sys.argv[1:] or ["img10_wajah01.jpg", "img26_wajah01.jpg",
                                 "img16_wajah01.jpg"]
    folder = DIR_HASIL / "trimap"
    folder.mkdir(exist_ok=True)
    for nama in nama_list:
        if nama not in semua:
            print(f"Lewati {nama}: tidak ditemukan")
            continue
        img = baca_citra(semua[nama])
        trimap, stats = buat_trimap(img, patch_untuk(nama))
        cv2.imwrite(str(folder / nama.replace(".jpg", ".png")), trimap)
        print(f"{nama:28s} putih {stats['putih']:5.1f}%  "
              f"abu {stats['abu']:5.1f}%  hitam {stats['hitam']:5.1f}%")
        if stats["abu"] > 40:
            print("  PERINGATAN: abu > 40% — rentang longgar kemungkinan "
                  "terlalu lebar, periksa sebelum lanjut (aturan Tahap 2).")
    print(f"Trimap tersimpan di {folder}")
