# Taruh di folder program (sejajar kmeans.py), lalu: python cek_hasil.py
# Perlu: pip install scipy. Catatan: folder hasil/ akan ditimpa, jadi salin dulu.
import platform, subprocess, sys
from importlib.metadata import version
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr

for cmd in (["kmeans.py"], ["sad.py"], ["uji_yunet44.py", "uji"]):
    subprocess.run([sys.executable, *cmd], check=True, stdout=subprocess.DEVNULL)

out = []
def tulis(*x):
    out.append(" ".join(str(i) for i in x)); print(out[-1])

tulis("Sistem:", platform.platform(), "| CPU:", platform.processor(), "| Python", platform.python_version())
for p in ("numpy", "pillow", "scipy", "pandas"):
    tulis(p, version(p))
tulis("opencv", cv2.__version__)

def mask(folder, nama, bentuk=None):
    m = cv2.imread(f"hasil/{folder}/{nama}_mask.png", 0)
    if m is None:
        raise SystemExit(f"Mask tidak ada: {folder}/{nama}")
    if bentuk and m.shape != bentuk:
        m = cv2.resize(m, bentuk[::-1], interpolation=cv2.INTER_NEAREST)
    return m > 127

citra = sorted(p for p in Path("data/crop_yunet").rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
D = {"A-B": [], "A-C": [], "B-C": []}
for p in citra:
    b = mask("kmeans", p.stem); c = mask("sad", p.stem); a = mask("uji_terbatas", p.stem, b.shape)
    for k, (x, y) in zip(D, ((a, b), (a, c), (b, c))):
        D[k].append(2 * (x & y).sum() / max(x.sum() + y.sum(), 1))
rng = np.random.default_rng(42)
tulis("Jumlah citra:", len(citra))
for k, v in D.items():
    v = np.array(v); ci = np.percentile(rng.choice(v, (5000, len(v))).mean(1), [2.5, 97.5])
    tulis(f"Dice {k}: rata {v.mean():.3f} median {np.median(v):.3f} KK95 {ci[0]:.3f}-{ci[1]:.3f} >=0,8: {(v >= .8).sum()} >=0,9: {(v >= .9).sum()}")
tulis("Wilcoxon A-B vs A-C p =", f"{wilcoxon(D['A-B'], D['A-C']).pvalue:.2e}")
k = pd.read_csv("hasil/kmeans/ringkasan_kmeans_k3.csv"); s = pd.read_csv("hasil/sad/ringkasan_sad.csv")
for nama, d in (("K-Means", k), ("SAD", s)):
    w = d.waktu_detik * 1000
    tulis(f"Waktu {nama}: {w.mean():.1f} ± {w.std():.1f} ms")
tulis("Wilcoxon waktu p =", f"{wilcoxon(k.waktu_detik, s.waktu_detik).pvalue:.2e}")
r = spearmanr(k.pusat_cr, s.putih_bersih_persen)
tulis(f"Spearman rho = {r.statistic:.2f}, p = {r.pvalue:.1e}")
tulis(Path("hasil/uji_yunet_4_4/ringkasan_4_4.csv").read_text(encoding="utf-8"))
Path("hasil_cek.txt").write_text("\n".join(out), encoding="utf-8")
