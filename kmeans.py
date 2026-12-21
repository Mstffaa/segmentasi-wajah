# jalankan_kmeans.py — clustering K-Means pada fitur (Cr, Cb).
# Tahap 3 Pengenalan Pola Berbasis Fitur Warna + SAD.
# Dibuat 10 Des 2026 (draf, belum dijalankan di folder SEGMENTASI).
#
# K-Means tidak memakai label, jadi file ini bisa jalan SEKARANG
# tanpa menunggu keputusan GT. GT nanti hanya untuk memilih K
# (2 vs 3) di data validasi dan menilai hasil.
#
# Aturan cluster kulit (otomatis, bukan dipilih manual):
# cluster yang paling banyak menempati patch kulit
# (pipi_kiri, pipi_kanan, dahi dari patch_untuk di buat_trimap.py)
# adalah cluster kulit. Patch sudut_kiri_atas TIDAK dihitung
# karena itu patch background/rambut.
#
# Catatan istilah: K-Means standar memakai jarak Euclidean.
# SAD hanya dipakai di KNN (jalankan_knn_sad.py), jangan tulis
# "K-Means-SAD" di laporan.
#
# Cara pakai (dari folder SEGMENTASI, .venv aktif):
#   python jalankan_kmeans.py                 # semua citra, K=3
#   python jalankan_kmeans.py --k 2           # semua citra, K=2
#   python jalankan_kmeans.py img3.jpg        # satu citra saja
# Keluaran: hasil/kmeans/imgN_mask.png, imgN_panel.png,
# dan ringkasan_kmeans_k{K}.csv (cluster kulit, % putih, waktu).

import argparse
import csv
import importlib
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ekstrak_fitur import ekstrak_fitur

try:
    from config import DIR_HASIL
except Exception:
    DIR_HASIL = Path("hasil")

try:
    from buat_trimap import patch_untuk
except Exception:
    # Cadangan dari DOKUMENTASI_CODE.md bila buat_trimap.py tidak
    # bisa diimpor. Periksa lagi terhadap 04_adaptif.py aktual.
    def patch_untuk(nama):
        return {"pipi_kiri": (0.28, 0.54), "pipi_kanan": (0.72, 0.54),
                "dahi": (0.50, 0.24), "sudut_kiri_atas": (0.06, 0.06)}

try:
    _P = importlib.import_module("05_postproc")
    bersihkan = _P.bersihkan
except Exception:
    def bersihkan(mask):
        # Cadangan identik parameter 05 (OPEN_K=3, CLOSE_K=5,
        # MIN_KOMPONEN=0.01, ISI_LUBANG_MAKS=0.002) supaya draf
        # tetap jalan; utamakan bersihkan() asli dari 05_postproc.
        h, w = mask.shape
        luas = h * w
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(
                                 cv2.MORPH_ELLIPSE, (3, 3)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(
                                 cv2.MORPH_ELLIPSE, (5, 5)))
        n, lab, stat, _ = cv2.connectedComponentsWithStats(m, 8)
        out = np.zeros_like(m)
        for i in range(1, n):
            if stat[i, cv2.CC_STAT_AREA] >= 0.01 * luas:
                out[lab == i] = 255
        inv = cv2.bitwise_not(out)
        n, lab, stat, _ = cv2.connectedComponentsWithStats(inv, 4)
        for i in range(1, n):
            x, y, ww, hh, area = stat[i]
            if not (x == 0 or y == 0 or x + ww == w or y + hh == h) \
                    and area <= 0.002 * luas:
                out[lab == i] = 255
        return out

FOLDER_SUMBER = Path("data/crop_yunet")
EKSTENSI = {".jpg", ".jpeg", ".png"}
PATCH_KULIT = ("pipi_kiri", "pipi_kanan", "dahi")
SEED = 42


def kotak_patch(bentuk, cx, cy, frac=0.06):
    """Kotak patch dari koordinat relatif, sama seperti kotak()
    di 04_adaptif (r = 6% sisi terpendek, minimum 3 px)."""
    h, w = bentuk
    r = max(int(min(h, w) * frac), 3)
    x, y = int(cx * w), int(cy * h)
    return max(x - r, 0), max(y - r, 0), min(x + r, w), min(y + r, h)


def pilih_cluster_kulit(label_map, patch, k):
    """Cluster dengan tumpang tindih terbesar terhadap patch kulit.

    Kembalikan (cluster_kulit, skor_per_cluster) dengan skor =
    fraksi piksel patch kulit yang masuk cluster itu.
    """
    h, w = label_map.shape
    di_patch = np.zeros((h, w), bool)
    for nama_patch in PATCH_KULIT:
        if nama_patch not in patch:
            continue
        x0, y0, x1, y1 = kotak_patch((h, w), *patch[nama_patch])
        di_patch[y0:y1, x0:x1] = True
    total = int(di_patch.sum())
    if total == 0:
        raise ValueError("Tidak ada patch kulit yang valid")
    skor = [float(np.count_nonzero(di_patch & (label_map == c))) / total
            for c in range(k)]
    return int(np.argmax(skor)), skor


def proses_satu(img_bgr, nama, k=3):
    """Kembalikan (mask_final, mask_mentah, label_map, img_kerja, info)."""
    mulai = time.perf_counter()
    fitur, bentuk, img_kerja = ekstrak_fitur(img_bgr)
    cv2.setRNGSeed(SEED)  # hasil bisa diulang persis
    kriteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                100, 1.0)
    _, label, pusat = cv2.kmeans(
        fitur, k, None, kriteria, 3, cv2.KMEANS_PP_CENTERS)
    label_map = label.reshape(bentuk)
    cluster_kulit, skor = pilih_cluster_kulit(
        label_map, patch_untuk(nama), k)
    mask_mentah = np.where(label_map == cluster_kulit, 255, 0).astype(
        np.uint8)
    mask_final = bersihkan(mask_mentah)
    info = {
        "nama": nama,
        "k": k,
        "cluster_kulit": cluster_kulit,
        "skor_patch": round(skor[cluster_kulit], 3),
        "pusat_cr": round(float(pusat[cluster_kulit][0]), 1),
        "pusat_cb": round(float(pusat[cluster_kulit][1]), 1),
        "putih_mentah_persen": round(
            100.0 * np.count_nonzero(mask_mentah) / mask_mentah.size, 1),
        "putih_final_persen": round(
            100.0 * np.count_nonzero(mask_final) / mask_final.size, 1),
        "waktu_detik": round(time.perf_counter() - mulai, 3),
    }
    return mask_final, mask_mentah, label_map, img_kerja, info


def panel(img, label_map, mask_mentah, mask_final, k, nama=""):
    """Panel: Asli | Cluster | Mask mentah | Mask bersih | Overlay."""
    warna = np.array([[255, 80, 80], [80, 255, 80], [80, 80, 255],
                      [255, 255, 80], [255, 80, 255]], np.uint8)
    cluster_img = warna[label_map % len(warna)]
    overlay = img.copy()
    overlay[mask_final == 255] = (0.5 * overlay[mask_final == 255]
                                  + 0.5 * np.array([0, 0, 255])).astype(
                                      np.uint8)
    kolom = [img, cluster_img,
             cv2.cvtColor(mask_mentah, cv2.COLOR_GRAY2BGR),
             cv2.cvtColor(mask_final, cv2.COLOR_GRAY2BGR), overlay]
    badan = np.hstack(kolom)
    judul = ["Asli", f"Cluster K={k}", "Mask mentah", "Mask bersih",
             "Overlay"]
    w = img.shape[1]
    pita = np.zeros((46, badan.shape[1], 3), np.uint8)
    cv2.putText(pita, nama, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    for i, teks in enumerate(judul):
        cv2.putText(pita, teks, (i * w + 6, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
                    cv2.LINE_AA)
    return np.vstack([pita, badan])


def kunci_urut(path):
    cocok = re.search(r"img(\d+)", path.stem.lower())
    return (0, int(cocok.group(1)), path.name.lower()) if cocok \
        else (1, 0, path.name.lower())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("nama", nargs="*",
                    help="nama berkas tertentu; kosong = semua citra")
    args = ap.parse_args()

    semua = sorted((p for p in FOLDER_SUMBER.rglob("*")
                    if p.is_file() and p.suffix.lower() in EKSTENSI),
                   key=kunci_urut)
    if args.nama:
        dipilih = {n.lower() for n in args.nama}
        semua = [p for p in semua if p.name.lower() in dipilih]
    if not semua:
        raise SystemExit(f"Tidak ada citra di {FOLDER_SUMBER}")

    folder = DIR_HASIL / "kmeans"
    folder.mkdir(parents=True, exist_ok=True)
    jumlah_nama = Counter(p.stem for p in semua)
    baris = []
    for i, path in enumerate(semua, 1):
        img = cv2.imread(str(path))
        if img is None:
            print(f"[{i}/{len(semua)}] Gagal membaca {path.name}")
            continue
        final, mentah, label_map, img_kerja, info = proses_satu(
            img, path.name, k=args.k)
        awalan = path.stem if jumlah_nama[path.stem] == 1 \
            else f"{path.parent.name}_{path.stem}"
        cv2.imwrite(str(folder / f"{awalan}_mask.png"), final)
        cv2.imwrite(str(folder / f"{awalan}_panel.png"),
                    panel(img_kerja, label_map, mentah, final,
                          args.k, nama=path.name))
        baris.append(info)
        print(f"[{i}/{len(semua)}] {path.name:32s} "
              f"cluster kulit {info['cluster_kulit']} "
              f"(skor patch {info['skor_patch']:.2f})  "
              f"putih {info['putih_mentah_persen']:.1f}% -> "
              f"{info['putih_final_persen']:.1f}%  "
              f"{info['waktu_detik']:.2f} dtk")
    if baris:
        with open(folder / f"ringkasan_kmeans_k{args.k}.csv", "w",
                  newline="") as f:
            penulis = csv.DictWriter(f, fieldnames=list(baris[0]))
            penulis.writeheader()
            penulis.writerows(baris)
    print(f"\nMask + panel tersimpan di {folder}")
