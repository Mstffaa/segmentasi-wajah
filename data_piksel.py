# buat_dataset_piksel.py — dataset piksel berlabel untuk klasifikasi
# KNN (Pengenalan Pola Berbasis Fitur Warna + SAD). Dibuat 11 Des 2026.
#
# KRITIK ISTILAH (penting untuk laporan): SAD adalah ukuran jarak,
# KNN adalah algoritma klasifikasinya. Jadi perbandingan yang sah
# bukan "SAD vs KNN", melainkan KNN berjarak SAD (Manhattan) vs KNN
# berjarak Euclidean, dengan K dan data latih yang sama persis.
#
# Sumber label, urutan prioritas per citra:
#   1. data/gt/imgN.png            -> GT manual (bila sudah ada)
#   2. hasil/uji_terbatas/imgN_mask.png
#      -> mask segmentasi, statusnya PSEUDO-LABEL, bukan GT.
#      KNN yang dilatih dari sini belajar meniru segmentasi;
#      skor terhadap mask yang sama TIDAK boleh disebut akurasi.
#      Evaluasi jujur tetap menunggu GT manual pada data uji.
#
# Sampel diseimbangkan: maksimal SAMPEL_PER_KELAS piksel kulit dan
# non-kulit per citra, diambil acak dengan seed tetap. Nama citra
# asal tiap sampel disimpan supaya jalankan_knn_sad.py bisa
# mengeluarkan sampel citra uji itu sendiri (anti-bocor sederhana:
# citra tidak pernah dilatih dari labelnya sendiri).
#
# Cara pakai (dari folder SEGMENTASI, .venv aktif):
#   python buat_dataset_piksel.py
# Keluaran: hasil/dataset_piksel.npz (fitur, label, asal)

import re
from pathlib import Path

import cv2
import numpy as np

from ekstrak_fitur import ekstrak_fitur

try:
    from config import DIR_HASIL
except Exception:
    DIR_HASIL = Path("hasil")

FOLDER_SUMBER = Path("data/crop_yunet")
FOLDER_GT = Path("data/gt")
FOLDER_MASK_SEGMENTASI = DIR_HASIL / "uji_terbatas"
EKSTENSI = {".jpg", ".jpeg", ".png"}
SAMPEL_PER_KELAS = 2000
SEED = 42


def kunci_urut(path):
    cocok = re.search(r"img(\d+)", path.stem.lower())
    return (0, int(cocok.group(1)), path.name.lower()) if cocok \
        else (1, 0, path.name.lower())


def cari_label(stem, bentuk):
    """Kembalikan (label datar 0/1, sumber) atau (None, None).

    Mask di-resize nearest-neighbor ke ukuran kerja fitur supaya
    piksel label sejajar piksel fitur. Mask segmentasi dari
    uji_terbatas.py dibuat pada ukuran asli, jadi langkah ini wajib.
    """
    kandidat = [(FOLDER_GT / f"{stem}.png", "gt-manual"),
                (FOLDER_MASK_SEGMENTASI / f"{stem}_mask.png",
                 "pseudo-label-segmentasi")]
    for path, sumber in kandidat:
        if not path.exists():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if mask.shape != bentuk:
            mask = cv2.resize(mask, (bentuk[1], bentuk[0]),
                              interpolation=cv2.INTER_NEAREST)
        return (mask.ravel() > 127).astype(np.uint8), sumber
    return None, None


if __name__ == "__main__":
    semua = sorted((p for p in FOLDER_SUMBER.rglob("*")
                    if p.is_file() and p.suffix.lower() in EKSTENSI),
                   key=kunci_urut)
    if not semua:
        raise SystemExit(f"Tidak ada citra di {FOLDER_SUMBER}")

    rng = np.random.default_rng(SEED)
    fitur_semua, label_semua, asal_semua = [], [], []
    hitung_sumber = {}
    tanpa_label = []
    for path in semua:
        img = cv2.imread(str(path))
        if img is None:
            tanpa_label.append(path.name)
            continue
        fitur, bentuk, _ = ekstrak_fitur(img)
        label, sumber = cari_label(path.stem, bentuk)
        if label is None:
            tanpa_label.append(path.name)
            continue
        hitung_sumber[sumber] = hitung_sumber.get(sumber, 0) + 1
        for kelas in (0, 1):
            idx = np.flatnonzero(label == kelas)
            if len(idx) > SAMPEL_PER_KELAS:
                idx = rng.choice(idx, size=SAMPEL_PER_KELAS,
                                 replace=False)
            fitur_semua.append(fitur[idx])
            label_semua.append(label[idx])
            asal_semua.extend([path.name] * len(idx))
        print(f"{path.name:32s} label: {sumber}")

    if not fitur_semua:
        raise SystemExit(
            "Tidak ada citra berlabel. Jalankan uji_terbatas.py dulu "
            "untuk mask segmentasi, atau isi data/gt/ dengan GT manual.")

    fitur = np.vstack(fitur_semua).astype(np.float32)
    label = np.concatenate(label_semua).astype(np.uint8)
    asal = np.array(asal_semua)
    DIR_HASIL.mkdir(parents=True, exist_ok=True)
    tujuan = DIR_HASIL / "dataset_piksel.npz"
    np.savez_compressed(tujuan, fitur=fitur, label=label, asal=asal)

    print(f"\nDataset tersimpan: {tujuan}")
    print(f"Total sampel {len(label)} "
          f"(kulit {int((label == 1).sum())}, "
          f"non-kulit {int((label == 0).sum())}) "
          f"dari {len(set(asal.tolist()))} citra")
    print(f"Sumber label per citra: {hitung_sumber}")
    if tanpa_label:
        print(f"Tanpa label, dilewati: {', '.join(tanpa_label)}")
    if "pseudo-label-segmentasi" in hitung_sumber:
        print("PERINGATAN: sebagian label adalah pseudo-label mask "
              "segmentasi, bukan GT. Jangan sebut skor terhadap "
              "mask itu sebagai akurasi.")
