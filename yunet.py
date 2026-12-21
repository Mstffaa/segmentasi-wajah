# memotong_wajah_yunet.py — deteksi wajah YuNet lalu crop ulang
# Dibuat ulang 10 Des 2026.
#
# Memakai model YuNet yang sama dengan kode DeepFace yang diberikan Nabil:
#   face_detection_yunet_2023mar.onnx (OpenCV Zoo)
# Model dipanggil langsung lewat cv2.FaceDetectorYN, jadi skrip ini TIDAK
# perlu DeepFace. Yang dipakai dari model hanya kotak wajah, 5 landmark,
# dan skor deteksi.
#
# Cara pakai (dari folder SEGMENTASI, .venv aktif):
#   python memotong_wajah_yunet.py
#       -> masukan bawaan: data/crop_yunet
#          keluaran      : hasil/crop_ulang + hasil/deteksi_yunet.csv
#   python memotong_wajah_yunet.py --input D:\path\foto_asli
#       -> untuk crop ULANG yang sebenarnya, arahkan ke folder FOTO ASLI,
#          bukan ke folder crop lama.
#   python memotong_wajah_yunet.py --input data\foto_asli ^
#          --output hasil\crop_baru --margin 0.20
#
# Perilaku:
# - Semua wajah yang terdeteksi di-crop (bukan hanya yang terbesar).
#   Foto berisi 1 wajah  -> nama crop sama dengan nama berkas sumber.
#   Foto berisi >1 wajah -> nama crop diberi akhiran _wajah01, _wajah02, ...
# - Struktur subfolder masukan dipertahankan di folder keluaran.
# - Ambang skor utama 0,9 (bawaan kode DeepFace); bila tidak ada wajah,
#   dicoba sekali lagi dengan ambang cadangan 0,6 dan diberi status
#   "ok-ambang-cadangan" di CSV.
# - Koordinat kotak + landmark di CSV adalah koordinat pada citra ASLI
#   masukan (bukan pada citra 640 px yang dipakai detektor).

import argparse
import csv
import sys
import urllib.request
from pathlib import Path

import cv2

NAMA_MODEL = "face_detection_yunet_2023mar.onnx"
URL_MODEL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/" + NAMA_MODEL)
EKSTENSI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

KOLOM = ["nama_berkas", "folder",
         "x", "y", "w", "h",
         "mata_kanan_x", "mata_kanan_y", "mata_kiri_x", "mata_kiri_y",
         "hidung_x", "hidung_y",
         "mulut_kanan_x", "mulut_kanan_y", "mulut_kiri_x", "mulut_kiri_y",
         "skor", "jumlah_wajah", "status",
         "nama_crop", "crop_x1", "crop_y1", "crop_x2", "crop_y2"]


def pastikan_model(folder_skrip):
    """Model .onnx ditaruh sefolder dengan skrip; unduh bila belum ada."""
    model = folder_skrip / NAMA_MODEL
    if not model.exists():
        print("Model YuNet belum ada, mengunduh dari OpenCV Zoo...")
        urllib.request.urlretrieve(URL_MODEL, model)
    return model


def buat_detektor(folder_skrip):
    if not hasattr(cv2, "FaceDetectorYN_create"):
        raise RuntimeError(
            "cv2.FaceDetectorYN_create tidak tersedia pada OpenCV ini. "
            "Pasang opencv-contrib-python di .venv lalu jalankan lagi.")
    model = pastikan_model(folder_skrip)
    return cv2.FaceDetectorYN_create(str(model), "", (0, 0))


def deteksi(detektor, img, ambang, ukuran_maks=640):
    """Satu citra -> daftar baris wajah pada koordinat citra asli."""
    h0, w0 = img.shape[:2]
    r = 1.0
    kerja = img
    if max(h0, w0) > ukuran_maks:  # pola kode DeepFace: kecilkan dulu
        r = ukuran_maks / max(h0, w0)
        kerja = cv2.resize(img, (int(w0 * r), int(h0 * r)))
    detektor.setInputSize((kerja.shape[1], kerja.shape[0]))
    detektor.setScoreThreshold(float(ambang))
    if hasattr(detektor, "setNMSThreshold"):
        detektor.setNMSThreshold(0.3)
    _, wajah = detektor.detect(kerja)
    if wajah is None:
        return []
    hasil = []
    for f in wajah:
        g = f.copy()
        g[:14] = g[:14] / r  # kotak + landmark kembali ke skala asli
        hasil.append(g)
    # urutan stabil kiri -> kanan, atas -> bawah, untuk penomoran _wajahNN
    hasil.sort(key=lambda f: (round(float(f[0])), round(float(f[1]))))
    return hasil


def deteksi_dengan_cadangan(detektor, img, ambang_utama, ambang_cadangan):
    wajah = deteksi(detektor, img, ambang_utama)
    if wajah:
        return wajah, "ok"
    wajah = deteksi(detektor, img, ambang_cadangan)
    if wajah:
        return wajah, "ok-ambang-cadangan"
    return [], "tidak-terdeteksi"


def kotak_crop(img, f, margin):
    """Kotak wajah diperlebar margin (fraksi w/h kotak) per sisi."""
    h, w = img.shape[:2]
    x, y, bw, bh = (int(round(float(v))) for v in f[:4])
    x1 = max(int(x - margin * bw), 0)
    y1 = max(int(y - margin * bh), 0)
    x2 = min(int(x + bw + margin * bw), w)
    y2 = min(int(y + bh + margin * bh), h)
    return x1, y1, x2, y2


def proses(args):
    folder_skrip = Path(__file__).resolve().parent
    masuk = Path(args.input)
    keluar = Path(args.output)
    file_csv = Path(args.csv)
    if not masuk.is_dir():
        print(f"Folder masukan tidak ditemukan: {masuk}")
        return 2

    detektor = buat_detektor(folder_skrip)
    berkas = sorted(p for p in masuk.rglob("*")
                    if p.is_file() and p.suffix.lower() in EKSTENSI)

    baris = []
    n_crop = 0
    gagal = []
    for path in berkas:
        relatif = path.relative_to(masuk)
        img = cv2.imread(str(path))
        if img is None:
            gagal.append(path.name)
            baris.append([path.name, str(relatif.parent)] + [""] * 15
                         + [0, "tidak-terbaca"] + [""] * 5)
            continue

        wajah, status = deteksi_dengan_cadangan(
            detektor, img, args.skor, args.skor_cadangan)
        if not wajah:
            gagal.append(path.name)
            baris.append([path.name, str(relatif.parent)] + [""] * 15
                         + [0, status] + [""] * 5)
            continue

        for i, f in enumerate(wajah, start=1):
            if len(wajah) == 1:
                nama_crop = path.name
            else:
                nama_crop = f"{path.stem}_wajah{i:02d}{path.suffix.lower()}"
            x1, y1, x2, y2 = kotak_crop(img, f, args.margin)
            tujuan = keluar / relatif.parent / nama_crop
            tujuan.parent.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(tujuan), img[y1:y2, x1:x2]):
                n_crop += 1
            baris.append([path.name, str(relatif.parent)]
                         + [int(round(float(v))) for v in f[:14]]
                         + [round(float(f[14]), 3), len(wajah), status,
                            nama_crop, x1, y1, x2, y2])

    file_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(file_csv, "w", newline="", encoding="utf-8") as fh:
        tulis = csv.writer(fh)
        tulis.writerow(KOLOM)
        tulis.writerows(baris)

    terdeteksi = sum(1 for b in baris if b[18] != "tidak-terdeteksi"
                     and b[18] != "tidak-terbaca")
    print(f"Berkas diproses : {len(berkas)}")
    print(f"Berkas terdeteksi: {terdeteksi}")
    print(f"Crop tersimpan  : {n_crop}")
    print(f"Gagal           : {len(gagal)} {gagal if gagal else ''}")
    print(f"CSV deteksi     : {file_csv}")
    print(f"Crop ulang      : {keluar}")
    return 0


def main():
    akar = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Deteksi wajah YuNet lalu crop ulang + simpan landmark.")
    p.add_argument("--input", default=str(akar / "data" / "dataset_mentah"),
                   help="folder foto masukan (rekursif)")
    p.add_argument("--output", default=str(akar / "hasil" / "crop_ulang"),
                   help="folder keluaran crop")
    p.add_argument("--csv", default=str(akar / "hasil" / "deteksi_yunet.csv"),
                   help="lokasi CSV deteksi")
    p.add_argument("--margin", type=float, default=0.0,
                   help="pelebaran kotak crop per sisi (bawaan 0 = persis "
                        "kotak YuNet; pakai 0,15 untuk margin seperti semula)")
    p.add_argument("--skor", type=float, default=0.9,
                   help="ambang skor utama (bawaan 0,9)")
    p.add_argument("--skor-cadangan", type=float, default=0.6,
                   help="ambang cadangan bila utama gagal (bawaan 0,6)")
    return proses(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
