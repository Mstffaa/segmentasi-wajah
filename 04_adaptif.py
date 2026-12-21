import cv2
import numpy as np
import matplotlib.pyplot as plt
from config import daftar_citra, baca_citra, DIR_HASIL

NAMA_UJI = ["img10_wajah01.jpg", "img26_wajah01.jpg", "img16_wajah01.jpg"]

PATCH_UMUM = {
    "pipi_kiri": (0.28, 0.54),
    "pipi_kanan": (0.72, 0.54),
    "dahi": (0.50, 0.24),
}
PATCH_KHUSUS = {
    "img16_wajah01.jpg": {"pipi_kiri": (0.30, 0.50), "pipi_kanan": (0.70, 0.53)},
}

DARI_DATA = ((138, 100), (170, 135))   # ((Cr_min, Cb_min), (Cr_max, Cb_max))
K_C = 4.0           # lebar rentang Cr, Cb
MIN_C = 5

K_Y_BAWAH = 2.0     # batas bawah Y: ketat (cegah rambut/janggut gelap)
K_Y_ATAS = 6.0      # batas atas Y: longgar (terima highlight)
MIN_Y_BAWAH = 12
MIN_Y_ATAS = 40

T_TEKSTUR = 12   


def kotak(shape, cx, cy, frac=0.06):
    h, w = shape[:2]
    r = max(int(min(h, w) * frac), 3)
    x, y = int(cx * w), int(cy * h)
    return max(x - r, 0), max(y - r, 0), min(x + r, w), min(y + r, h)


def mask_tetap(ycrcb, lo, hi):
    lower = np.array([0, lo[0], lo[1]], np.uint8)
    upper = np.array([255, hi[0], hi[1]], np.uint8)
    return cv2.inRange(ycrcb, lower, upper)


def mask_adaptif(ycrcb, patch):
    """Rentang dari patch kulit. Y asimetris. Urutan kanal: Y, Cr, Cb."""
    pix = []
    for cx, cy in patch.values():
        x1, y1, x2, y2 = kotak(ycrcb.shape, cx, cy)
        pix.append(ycrcb[y1:y2, x1:x2].reshape(-1, 3))
    pix = np.vstack(pix).astype(np.float32)

    med = np.median(pix, axis=0)
    mad = np.median(np.abs(pix - med), axis=0) * 1.4826

    y_bawah = max(K_Y_BAWAH * mad[0], MIN_Y_BAWAH)
    y_atas = max(K_Y_ATAS * mad[0], MIN_Y_ATAS)
    cr_half = max(K_C * mad[1], MIN_C)
    cb_half = max(K_C * mad[2], MIN_C)

    lo = np.clip([med[0] - y_bawah, med[1] - cr_half, med[2] - cb_half], 0, 255).astype(np.uint8)
    hi = np.clip([med[0] + y_atas, med[1] + cr_half, med[2] + cb_half], 0, 255).astype(np.uint8)
    return cv2.inRange(ycrcb, lo, hi), lo, hi


def peta_halus(img_bgr, k=7, t=T_TEKSTUR):
    """Putih = area halus (kulit). Hitam = area bertekstur kasar (rambut/janggut)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rata = cv2.blur(gray, (k, k))
    rata_kuadrat = cv2.blur(gray * gray, (k, k))
    std = np.sqrt(np.maximum(rata_kuadrat - rata * rata, 0))
    return (std < t).astype(np.uint8) * 255


def overlay(img_bgr, m, alpha=0.45):
    """Warnai area mask dengan merah di atas foto asli."""
    out = img_bgr.astype(np.float32)
    merah = np.array([0, 0, 255], np.float32)          # BGR
    sel = m > 0
    out[sel] = out[sel] * (1 - alpha) + merah * alpha
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    semua = {p.name: p for p in daftar_citra()}
    ada = [n for n in NAMA_UJI if n in semua]

    fig, axes = plt.subplots(len(ada), 4, figsize=(16, 5 * len(ada)))
    axes = np.atleast_2d(axes)

    for r, nama in enumerate(ada):
        img = baca_citra(semua[nama])
        ycrcb = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
        patch = {**PATCH_UMUM, **PATCH_KHUSUS.get(nama, {})}

        m_tetap = mask_tetap(ycrcb, *DARI_DATA)
        m_adp, lo, hi = mask_adaptif(ycrcb, patch)
        m_adp = cv2.bitwise_and(m_adp, peta_halus(img))
        p_tetap = 100 * np.count_nonzero(m_tetap) / m_tetap.size
        p_adp = 100 * np.count_nonzero(m_adp) / m_adp.size

        print(f"\n{nama}")
        print(f"  Dari data : {p_tetap:5.1f}% piksel kulit")
        print(f"  Adaptif   : {p_adp:5.1f}% | Y {lo[0]}-{hi[0]}  Cr {lo[1]}-{hi[1]}  Cb {lo[2]}-{hi[2]}")

        axes[r, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[r, 0].set_title(nama, fontsize=9)
        axes[r, 1].imshow(overlay(img, m_tetap));               axes[r, 1].set_title(f"Dari data, overlay ({p_tetap:.0f}%)", fontsize=9)
        axes[r, 2].imshow(m_adp, cmap="gray", vmin=0, vmax=255); axes[r, 2].set_title(f"Adaptif, mask ({p_adp:.0f}%)", fontsize=9)
        axes[r, 3].imshow(overlay(img, m_adp));                 axes[r, 3].set_title("Adaptif, overlay", fontsize=9)
        for ax in axes[r]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(DIR_HASIL / f"adaptif_C{K_C}_Yb{K_Y_BAWAH}_Ya{K_Y_ATAS}_T{T_TEKSTUR}.png", dpi=100)
    plt.show()