# isi_siluet_wajah.py — membuat OUTPUT KEDUA: siluet wajah padat dari mask kulit
# DRAF, disiapkan 9 Des 2026 atas keputusan Nabil: tambah output kedua siluet wajah.
# Status uji: LOLOS uji sintetis Muse 9 Des 2026 (mask buatan: lubang mata terisi,
# celah dagu di dalam kontur terisi, noise kecil hilang, background tetap hitam).
# BELUM teruji pada mask asli Nabil (mask hasil pipeline belum tersedia di sini).
#
# POSISI FILE INI (penting, jangan tertukar):
# - Mask KULIT tetap hasil utama dan satu-satunya yang dievaluasi (IoU/Dice vs GT kulit).
# - File ini hanya menurunkan tampilan SILUET dari mask kulit yang sudah final:
#   semua lubang diisi, dagu berjanggut yang terkurung kontur ikut terisi.
# - Siluet TIDAK boleh dievaluasi dengan GT kulit, dan TIDAK boleh dipakai
#   sebagai ground truth. Labeli folder outputnya terpisah: hasil/siluet/
# - Berbeda dari 07_opsi_a.py lama: file ini TIDAK memotong leher di garis dagu,
#   karena target turunannya adalah bentuk wajah dari mask yang ada, apa adanya.
#   Kalau siluet tanpa leher dibutuhkan, itu keputusan terpisah.

import cv2
import numpy as np

# Parameter lokal file ini (nanti pindah ke mengumpulkan_parameter.py bila sudah final)
TUTUP_K = 9        # closing untuk menyambung celah antar fragmen kulit sebelum kontur
HALUS_SIGMA = 0.0  # placeholder: penghalusan kontur belum diaktifkan


def isi_siluet_wajah(mask_kulit, tutup_k=TUTUP_K):
    """Ubah mask kulit biner (0/255) menjadi siluet wajah padat (0/255).

    Langkah:
    1. Closing besar: sambung fragmen kulit yang terpisah tipis
       (helai rambut, retakan di batas janggut).
    2. Ambil komponen terhubung terbesar (wajah utama).
    3. Gambar kontur terluar komponen itu sebagai bidang PENUH
       (cv2.RETR_EXTERNAL + drawContours FILLED, pola Bab 3 buku referensi).
       Akibatnya: lubang mata/alis/bibir/gigi terisi, dan wilayah dagu
       berjanggut yang berada DI DALAM kontur terluar ikut putih.
    4. Wilayah di LUAR kontur terluar tetap hitam — jadi dagu yang
       janggutnya terbuka ke background tidak otomatis terisi;
       kasus seperti itu akan terlihat di panel uji dan diputuskan terpisah.
    """
    if mask_kulit is None or mask_kulit.size == 0:
        raise ValueError("mask_kulit kosong")
    m = (mask_kulit > 0).astype(np.uint8) * 255

    # 1. Closing untuk menyambung celah tipis
    if tutup_k and tutup_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tutup_k, tutup_k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    # 2. Komponen terbesar saja
    n, lab, stat, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m)
    terbesar = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
    m = np.where(lab == terbesar, 255, 0).astype(np.uint8)

    # 3. Isi kontur terluar secara penuh
    kontur, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontur:
        return np.zeros_like(m)
    siluet = np.zeros_like(m)
    cv2.drawContours(siluet, [max(kontur, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
    return siluet


if __name__ == "__main__":
    # Contoh pakai mandiri: baca satu mask kulit, simpan siluetnya di sebelahnya.
    import sys
    from pathlib import Path

    if len(sys.argv) < 2:
        print("Pakai: python isi_siluet_wajah.py <file_mask_kulit.png>")
        raise SystemExit(1)
    sumber = Path(sys.argv[1])
    mask = cv2.imread(str(sumber), cv2.IMREAD_GRAYSCALE)
    hasil = isi_siluet_wajah(mask)
    tujuan = sumber.with_name(sumber.stem + "_siluet.png")
    cv2.imwrite(str(tujuan), hasil)
    persen = 100.0 * np.count_nonzero(hasil) / hasil.size
    print(f"{sumber.name} -> {tujuan.name}  (siluet {persen:.1f}% luas citra)")
