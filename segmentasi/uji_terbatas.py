# uji_terbatas.py — pipeline rakitan pada SEMUA citra di data/crop_yunet,
# diurutkan img1, img2, ... sampai selesai. Diperbarui 10 Des 2026.
# Alur per citra: trimap -> pagar tepi -> tumbuhkan seed (mode MAD)
# -> bersihkan() dari 05 -> mask kulit final.
# Panel 6 kolom: asli | trimap | tepi | biner sementara | mask kulit |
# overlay. Statistik per citra dicetak: % abu trimap dan % putih pita
# bawah 30% pada mask final.
#
# Siluet TIDAK ditampilkan: semua kode siluet di-comment (bukan dihapus),
# jadi bisa diaktifkan lagi dengan membuka comment-nya.
#
# CATATAN: patch masih manual dari 04 (PATCH_UMUM/PATCH_KHUSUS).
# Cara baca citra dan parameter tidak diubah dari versi sebelumnya,
# jadi hasil per citra sama seperti panel yang sudah dihasilkan.

import importlib
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from config import DIR_HASIL
from buat_trimap import buat_trimap, patch_untuk
from buat_pagar_tepi import buat_pagar_tepi
from tumbuhkan_seed import tumbuhkan_seed
# from isi_siluet_wajah import isi_siluet_wajah

P = importlib.import_module("05_postproc")
A = importlib.import_module("04_adaptif")

# Sumber data: hanya data/crop_yunet
FOLDER_SUMBER = Path("data/crop_yunet")
EKSTENSI = {".jpg", ".jpeg", ".png"}


def kunci_urut(path):
    """Urutkan img1, img2, ..., img10, ... (bukan urutan abjad,
    yang menaruh img10 sebelum img2). Nama tanpa pola imgNN
    ditaruh di belakang, urut abjad."""
    cocok = re.search(r"img(\d+)", path.stem.lower())
    if cocok:
        return (0, int(cocok.group(1)), path.name.lower())
    return (1, 0, path.name.lower())


def proses_satu(img_bgr, nama):
    patch = patch_untuk(nama)
    trimap, stats = buat_trimap(img_bgr, patch)
    tepi, bawah, atas = buat_pagar_tepi(img_bgr)
    ycrcb = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0),
                         cv2.COLOR_BGR2YCrCb)
    biner = tumbuhkan_seed(trimap, ycrcb, tepi, mode="mad")
    final = P.bersihkan(biner)
    # siluet = isi_siluet_wajah(final)
    h = final.shape[0]
    pita_bawah = final[int(0.7 * h):, :]
    stats["putih_bawah30"] = 100.0 * np.count_nonzero(pita_bawah) / pita_bawah.size
    stats["ambang_tepi"] = (bawah, atas)
    # return trimap, tepi, biner, final, siluet, stats
    return trimap, tepi, biner, final, stats


JUDUL_KOLOM = ["Asli", "Trimap", "Tepi", "Biner", "Mask kulit",
               # "Siluet",
               "Overlay"]
TINGGI_JUDUL = 26      # pita judul nama berkas
TINGGI_LABEL = 20      # pita label kolom


# def panel(img, trimap, tepi, biner, final, siluet, overlay_img, nama=""):
def panel(img, trimap, tepi, biner, final, overlay_img, nama=""):
    kolom = [img, cv2.cvtColor(trimap, cv2.COLOR_GRAY2BGR),
             cv2.cvtColor(tepi, cv2.COLOR_GRAY2BGR),
             cv2.cvtColor(biner, cv2.COLOR_GRAY2BGR),
             cv2.cvtColor(final, cv2.COLOR_GRAY2BGR),
             # cv2.cvtColor(siluet, cv2.COLOR_GRAY2BGR),
             overlay_img]
    badan = np.hstack(kolom)
    h, w = img.shape[:2]
    lebar_total = badan.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    # pita judul: nama berkas
    pita_judul = np.zeros((TINGGI_JUDUL, lebar_total, 3), np.uint8)
    cv2.putText(pita_judul, nama, (8, TINGGI_JUDUL - 8), font, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    # pita label: nama tiap kolom, sejajar posisi kolomnya
    pita_label = np.zeros((TINGGI_LABEL, lebar_total, 3), np.uint8)
    for i, teks in enumerate(JUDUL_KOLOM):
        cv2.putText(pita_label, teks, (i * w + 6, TINGGI_LABEL - 6), font,
                    0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([pita_judul, pita_label, badan])


if __name__ == "__main__":
    if not FOLDER_SUMBER.exists():
        print(f"Folder sumber tidak ditemukan: {FOLDER_SUMBER}")
        raise SystemExit(1)

    # Semua citra di data/crop_yunet (termasuk subfolder bila ada),
    # urut img1, img2, ... sampai selesai.
    berkas = sorted(
        (p for p in FOLDER_SUMBER.rglob("*")
         if p.is_file() and p.suffix.lower() in EKSTENSI),
        key=kunci_urut,
    )
    if not berkas:
        print(f"Tidak ada citra di {FOLDER_SUMBER}")
        raise SystemExit(1)

    folder = DIR_HASIL / "uji_terbatas"
    folder.mkdir(parents=True, exist_ok=True)

    # Kalau ada nama berkas yang sama di subfolder berbeda, nama
    # keluaran diberi awalan nama subfolder supaya tidak tertimpa.
    jumlah_nama = Counter(p.stem for p in berkas)

    print(f"Membaca dari: {FOLDER_SUMBER}")
    print(f"Total citra ditemukan: {len(berkas)}\n")

    for i, path in enumerate(berkas, start=1):
        nama = path.name
        img = cv2.imread(str(path))
        if img is None:
            print(f"[{i}/{len(berkas)}] Gagal membaca {nama}")
            continue

        # trimap, tepi, biner, final, siluet, stats = proses_satu(img, nama)
        trimap, tepi, biner, final, stats = proses_satu(img, nama)
        over = A.overlay(img, final)
        over = cv2.cvtColor(over, cv2.COLOR_RGB2BGR)

        awalan = path.stem
        if jumlah_nama[path.stem] > 1:
            awalan = f"{path.parent.name}_{path.stem}"
        # cv2.imwrite(str(folder / f"{awalan}_panel.png"),
        #             panel(img, trimap, tepi, biner, final, siluet, over,
        #                   nama=nama))
        cv2.imwrite(str(folder / f"{awalan}_panel.png"),
                    panel(img, trimap, tepi, biner, final, over,
                          nama=nama))
        cv2.imwrite(str(folder / f"{awalan}_mask.png"), final)
        print(f"[{i}/{len(berkas)}] {nama:32s} abu {stats['abu']:5.1f}%  "
              f"putih-bawah30 final {stats['putih_bawah30']:5.1f}%  "
              f"ambang tepi {stats['ambang_tepi'][0]:.0f}-"
              f"{stats['ambang_tepi'][1]:.0f}")
    print(f"\nPanel + mask tersimpan di {folder}")
