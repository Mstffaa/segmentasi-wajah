import importlib
import cv2
import numpy as np
import matplotlib.pyplot as plt
from config import daftar_citra, baca_citra, DIR_HASIL

A = importlib.import_module("04_adaptif")   # pakai ulang fungsi dari 04_adaptif.py

OPEN_K = 3
CLOSE_K = 5
MIN_KOMPONEN = 0.01      # buang bercak putih < 1% luas citra
ISI_LUBANG_MAKS = 0.002  # isi lubang hitam < 0.2% luas citra


def bersihkan(mask):
    h, w = mask.shape
    luas = h * w

    # 1. Opening: buang bintik kecil
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_K, OPEN_K))
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k1)

    # 2. Closing kecil: sambung retakan tipis
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_K, CLOSE_K))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k2)

    # 3. Buang komponen putih kecil (berdasarkan luas)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if stat[i, cv2.CC_STAT_AREA] >= MIN_KOMPONEN * luas:
            out[lab == i] = 255

    # 4. Isi lubang KECIL saja; lubang besar (mata, alis, bibir) dibiarkan
    inv = cv2.bitwise_not(out)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        x, y, ww, hh, area = stat[i]
        menyentuh_tepi = x == 0 or y == 0 or x + ww == w or y + hh == h
        if not menyentuh_tepi and area <= ISI_LUBANG_MAKS * luas:
            out[lab == i] = 255
    return out


if __name__ == "__main__":
    semua = {p.name: p for p in daftar_citra()}
    ada = [n for n in A.NAMA_UJI if n in semua]

    fig, axes = plt.subplots(len(ada), 4, figsize=(16, 5 * len(ada)))
    axes = np.atleast_2d(axes)

    for r, nama in enumerate(ada):
        img = baca_citra(semua[nama])
        ycrcb = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
        patch = {**A.PATCH_UMUM, **A.PATCH_KHUSUS.get(nama, {})}

        m_awal, _, _ = A.mask_adaptif(ycrcb, patch)
        m_awal = cv2.bitwise_and(m_awal, A.peta_halus(img))
        m_akhir = bersihkan(m_awal)

        p1 = 100 * np.count_nonzero(m_awal) / m_awal.size
        p2 = 100 * np.count_nonzero(m_akhir) / m_akhir.size
        print(f"{nama:20s} sebelum {p1:5.1f}%  sesudah {p2:5.1f}%")

        axes[r, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[r, 0].set_title(nama, fontsize=9)
        axes[r, 1].imshow(m_awal, cmap="gray", vmin=0, vmax=255); axes[r, 1].set_title(f"Sebelum ({p1:.0f}%)", fontsize=9)
        axes[r, 2].imshow(m_akhir, cmap="gray", vmin=0, vmax=255); axes[r, 2].set_title(f"Sesudah ({p2:.0f}%)", fontsize=9)
        axes[r, 3].imshow(A.overlay(img, m_akhir)); axes[r, 3].set_title("Overlay sesudah", fontsize=9)
        for ax in axes[r]:
            ax.axis("off")

        # cv2.imwrite(str(DIR_HASIL / f"mask_{nama.replace('.jpg', '')}.png"), m_akhir)

    plt.tight_layout()
    plt.savefig(DIR_HASIL / "postproc.png", dpi=100)
    plt.show()