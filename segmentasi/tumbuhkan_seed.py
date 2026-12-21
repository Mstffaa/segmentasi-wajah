# tumbuhkan_seed.py — Tahap 4 rakitan: menyelesaikan zona ABU pada trimap
# dengan region growing dari seed PUTIH, dibatasi pagar tepi.
# Dibuat 9 Des 2026 malam, mengikuti pola Region Grow di buku Bab 2
# (pixelDiff + fullRegionGrow) dengan pengaman hasil double-check:
# - Perbandingan SELALU ke median seed ASLI (tetap), bukan rata-rata
#   wilayah yang sedang tumbuh — mencegah drift pelan-pelan ke rambut.
# - Konektivitas 8 (sama dengan komponen putih di 05).
# - Piksel tepi adalah DINDING: pertumbuhan tidak boleh melangkah ke atau
#   melewati piksel pagar tepi.
# - Abu yang tidak tercapai / terhalang -> HITAM.
#
# Ambang tumbuh (sudah diputuskan):
# - UTAMA  : kelipatan MAD sebaran Cr/Cb seed (mode="mad", K_TUMBUH).
# - PEMBANDING: konstanta buku 4/256 pada kanal Y (mode="buku") — satuannya
#   intensitas abu-abu, TIDAK setara langsung dengan jarak Cr/Cb; hanya
#   lengan pembanding di uji setel. Pilihan akhir dari IoU GT setel.

from collections import deque

import numpy as np

K_TUMBUH = 4.0        # kelipatan MAD (sejajar konvensi K_C di 04); parameter setel
MIN_TUMBUH = 5        # lantai ambang per kanal, sejajar MIN_C di 04
AMBANG_BUKU = 4.0     # 4/256 pada skala 0-255 (mode pembanding)

# geser 8 tetangga
GESER = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def statistik_seed(ycrcb, seed):
    """Median + MAD (diskalakan 1,4826, pola yang sama dengan mask_adaptif)
    dari piksel seed pada kanal Y, Cr, Cb."""
    pix = ycrcb[seed].astype(np.float32)
    med = np.median(pix, axis=0)
    mad = np.median(np.abs(pix - med), axis=0) * 1.4826
    return med, mad


def tumbuhkan_seed(trimap, ycrcb, tepi, mode="mad", k_tumbuh=K_TUMBUH):
    """Trimap (0/128/255) + citra YCrCb + peta tepi (0/255)
    -> mask biner sementara (0/255)."""
    h, w = trimap.shape
    seed = trimap == 255
    abu = trimap == 128
    dinding = tepi > 0
    if not seed.any():
        return np.zeros((h, w), np.uint8)
    med, mad = statistik_seed(ycrcb, seed)
    if mode == "mad":
        ambang = np.maximum(k_tumbuh * mad, MIN_TUMBUH)  # per kanal Y, Cr, Cb
        kanal = (0, 1, 2)
    elif mode == "buku":
        ambang = np.array([AMBANG_BUKU, 1e9, 1e9], np.float32)  # hanya Y
        kanal = (0,)
    else:
        raise ValueError(f"mode tidak dikenal: {mode}")

    hasil = seed.copy()
    antrian = deque(zip(*np.where(seed)))
    dikunjungi = seed.copy()
    ycrcb_f = ycrcb.astype(np.float32)
    while antrian:
        y, x = antrian.popleft()
        for dy, dx in GESER:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            if dikunjungi[ny, nx] or dinding[ny, nx] or not abu[ny, nx]:
                continue
            dikunjungi[ny, nx] = True
            selisih = np.abs(ycrcb_f[ny, nx] - med)
            if all(selisih[k] <= ambang[k] for k in kanal):
                hasil[ny, nx] = True
                antrian.append((ny, nx))
    return (hasil.astype(np.uint8)) * 255


if __name__ == "__main__":
    print("Modul ini dipakai oleh uji_terbatas.py — jalankan file itu.")
