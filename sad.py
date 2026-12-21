# jalankan_sad.py — klasifikasi piksel kulit/non-kulit dengan
# prototipe kelas + jarak SAD (Sum of Absolute Differences).
# Dibuat 11 Des 2026, terpisah dari KNN atas permintaan Nabil:
# SAD dan KNN dijalankan satu-satu, tidak digabung.
#
# KRITIK ISTILAH yang harus jujur di laporan: SAD sendiri adalah
# ukuran jarak, bukan algoritma klasifikasi. Supaya SAD bisa berdiri
# sebagai metode klasifikasi, ia diberi aturan keputusan prototipe:
#   1. Prototipe kulit     = median (Cr, Cb) sampel latih kulit.
#   2. Prototipe non-kulit = median (Cr, Cb) sampel latih non-kulit.
#   3. Piksel uji masuk kelas yang SAD-nya lebih kecil:
#      SAD = |Cr - Cr_prototipe| + |Cb - Cb_prototipe|.
# Jadi nama tepatnya klasifikasi prototipe terdekat berjarak SAD.
# Kelemahannya diakui: satu prototipe per kelas mengasumsikan tiap
# kelas mengumpul di satu titik, padahal sebaran Cr/Cb kita pita
# memanjang dan non-kulit sangat heterogen. Di situlah KNN, yang
# menyimpan banyak sampel, secara teori lebih lentur. Perbandingan
# keduanya justru menguji harga penyederhanaan prototipe ini.
#
# Data latih dari hasil/dataset_piksel.npz (buat_dataset_piksel.py),
# sampel citra uji itu sendiri dikeluarkan. Label latih bisa berupa
# pseudo-label mask segmentasi; dalam keadaan itu hasil mengukur
# kemiripan dengan segmentasi, BUKAN akurasi.
#
# Cara pakai (dari folder SEGMENTASI, .venv aktif):
#   python buat_dataset_piksel.py     # sekali, buat data latih
#   python jalankan_sad.py img3.jpg
#   python jalankan_sad.py            # semua citra
# Keluaran: hasil/sad/imgN_mask.png, imgN_panel.png,
# ringkasan_sad.csv.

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
    _P = importlib.import_module("05_postproc")
    bersihkan = _P.bersihkan
except Exception:
    def bersihkan(mask):
        # Cadangan identik parameter 05; utamakan bersihkan() asli.
        h, w = mask.shape
        luas = h * w
        m_ = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(
                                  cv2.MORPH_ELLIPSE, (3, 3)))
        m_ = cv2.morphologyEx(m_, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(
                                  cv2.MORPH_ELLIPSE, (5, 5)))
        n, lab, stat, _ = cv2.connectedComponentsWithStats(m_, 8)
        out = np.zeros_like(m_)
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


def prototipe_kelas(fitur_latih, label_latih):
    """Median (Cr, Cb) tiap kelas. Median dipilih, bukan rata-rata,
    supaya prototipe tidak ditarik piksel ekstrem/background."""
    if not (label_latih == 1).any() or not (label_latih == 0).any():
        raise ValueError("Data latih harus berisi kulit dan non-kulit")
    return (np.median(fitur_latih[label_latih == 1], axis=0),
            np.median(fitur_latih[label_latih == 0], axis=0))


def prediksi_sad(fitur_uji, proto_kulit, proto_nonkulit):
    """Label 1 bila SAD ke prototipe kulit lebih kecil.

    Kembalikan (label, margin): margin = SAD_nonkulit - SAD_kulit,
    positif berarti condong kulit, besarnya menunjukkan keyakinan.
    """
    sad_kulit = np.abs(fitur_uji - proto_kulit).sum(axis=1)
    sad_nonkulit = np.abs(fitur_uji - proto_nonkulit).sum(axis=1)
    margin = sad_nonkulit - sad_kulit
    return (margin > 0).astype(np.uint8), margin


def proses_satu(img_bgr, nama, dataset):
    mulai = time.perf_counter()
    fitur, bentuk, img_kerja = ekstrak_fitur(img_bgr)
    pakai = dataset["asal"] != nama  # anti-bocor citra sendiri
    fitur_latih = dataset["fitur"][pakai]
    label_latih = dataset["label"][pakai]
    if len(fitur_latih) == 0:
        raise ValueError(f"Tidak ada sampel latih di luar {nama}")
    proto_kulit, proto_nonkulit = prototipe_kelas(fitur_latih,
                                                   label_latih)
    label, margin = prediksi_sad(fitur, proto_kulit, proto_nonkulit)
    mask = (label.reshape(bentuk) * 255).astype(np.uint8)
    mask_bersih = bersihkan(mask)
    # Peta margin dinormalisasi 0-255 untuk panel: abu-abu tengah
    # berarti ragu (margin dekat 0), putih yakin kulit.
    peta = np.clip(128 + margin.reshape(bentuk) * 2, 0, 255)
    persen = lambda m: round(100.0 * np.count_nonzero(m) / m.size, 1)
    return {
        "img_kerja": img_kerja, "mask": mask,
        "mask_bersih": mask_bersih,
        "peta_margin": peta.astype(np.uint8),
        "info": {
            "nama": nama,
            "sampel_latih": int(len(fitur_latih)),
            "proto_kulit_cr": round(float(proto_kulit[0]), 1),
            "proto_kulit_cb": round(float(proto_kulit[1]), 1),
            "proto_nonkulit_cr": round(float(proto_nonkulit[0]), 1),
            "proto_nonkulit_cb": round(float(proto_nonkulit[1]), 1),
            "putih_persen": persen(mask),
            "putih_bersih_persen": persen(mask_bersih),
            "waktu_detik": round(time.perf_counter() - mulai, 3),
        },
    }


def panel(hasil, nama=""):
    img = hasil["img_kerja"]
    overlay = img.copy()
    bersih = hasil["mask_bersih"]
    overlay[bersih == 255] = (0.5 * overlay[bersih == 255]
                              + 0.5 * np.array([0, 0, 255])).astype(
                                  np.uint8)
    ke_bgr = lambda g: cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    kolom = [img, ke_bgr(hasil["peta_margin"]),
             ke_bgr(hasil["mask"]), ke_bgr(bersih), overlay]
    badan = np.hstack(kolom)
    judul = ["Asli", "Margin SAD", "Mask SAD", "Mask bersih",
             "Overlay"]
    w = img.shape[1]
    pita = np.zeros((46, badan.shape[1], 3), np.uint8)
    cv2.putText(pita, f"{nama}  Prototipe SAD", (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA)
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
    ap.add_argument("nama", nargs="*",
                    help="nama berkas tertentu; kosong = semua citra")
    args = ap.parse_args()

    path_dataset = DIR_HASIL / "dataset_piksel.npz"
    if not path_dataset.exists():
        raise SystemExit(
            f"{path_dataset} belum ada. Jalankan "
            "python buat_dataset_piksel.py dulu.")
    dataset = np.load(path_dataset, allow_pickle=False)

    semua = sorted((p for p in FOLDER_SUMBER.rglob("*")
                    if p.is_file() and p.suffix.lower() in EKSTENSI),
                   key=kunci_urut)
    if args.nama:
        dipilih = {n.lower() for n in args.nama}
        semua = [p for p in semua if p.name.lower() in dipilih]
    if not semua:
        raise SystemExit(f"Tidak ada citra di {FOLDER_SUMBER}")

    folder = DIR_HASIL / "sad"
    folder.mkdir(parents=True, exist_ok=True)
    jumlah_nama = Counter(p.stem for p in semua)
    baris = []
    for i, path in enumerate(semua, 1):
        img = cv2.imread(str(path))
        if img is None:
            print(f"[{i}/{len(semua)}] Gagal membaca {path.name}")
            continue
        hasil = proses_satu(img, path.name, dataset)
        info = hasil["info"]
        awalan = path.stem if jumlah_nama[path.stem] == 1 \
            else f"{path.parent.name}_{path.stem}"
        cv2.imwrite(str(folder / f"{awalan}_mask.png"),
                    hasil["mask_bersih"])
        cv2.imwrite(str(folder / f"{awalan}_panel.png"),
                    panel(hasil, nama=path.name))
        baris.append(info)
        print(f"[{i}/{len(semua)}] {path.name:32s} "
              f"proto kulit ({info['proto_kulit_cr']:.0f},"
              f"{info['proto_kulit_cb']:.0f}) non-kulit "
              f"({info['proto_nonkulit_cr']:.0f},"
              f"{info['proto_nonkulit_cb']:.0f})  "
              f"putih {info['putih_persen']:.1f}% -> bersih "
              f"{info['putih_bersih_persen']:.1f}%  "
              f"{info['waktu_detik']:.2f} dtk")
    if baris:
        with open(folder / "ringkasan_sad.csv", "w", newline="") as f:
            penulis = csv.DictWriter(f, fieldnames=list(baris[0]))
            penulis.writeheader()
            penulis.writerows(baris)
    print(f"\nMask + panel tersimpan di {folder}")
