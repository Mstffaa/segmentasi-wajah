#!/usr/bin/env python3
"""
Uji subbab 4.4: pengaruh mask kulit dan peta tepi Canny terhadap deteksi YuNet.

Struktur bawaan:
    input/asli/         foto asli sebelum crop
    input/mask_kmeans/  mask K-Means, nama sepadan dengan foto asli
    input/mask_sad/     mask SAD, nama sepadan dengan foto asli
    model/face_detection_yunet_2023mar.onnx
    acuan.csv           kotak wajah acuan: nama_citra,x,y,w,h

Perintah:
    python uji_yunet_4_4.py buat-acuan
    python uji_yunet_4_4.py uji
    python uji_yunet_4_4.py uji --acuan acuan.csv

Catatan penting:
- Mask harus menutupi bidang foto asli yang sama. Mask hasil crop wajah saja
  tidak dapat dipetakan kembali tanpa koordinat crop asalnya.
- Perintah buat-acuan memakai YuNet pada citra asli. Hasilnya adalah acuan
  awal/pseudo-reference dan wajib diperiksa manual sebelum disebut ground truth.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
EKSTENSI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VARIAN = ("asli", "mask_kmeans", "mask_sad", "canny")


@dataclass
class Kotak:
    x: float
    y: float
    w: float
    h: float
    skor: float = 1.0

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h


def daftar_citra(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EKSTENSI],
        key=lambda p: str(p.relative_to(folder)).lower(),
    )


def cari_sepadan(folder: Path, stem: str) -> Path | None:
    kandidat = {stem.lower(), f"{stem.lower()}_mask"}
    for p in daftar_citra(folder):
        if p.stem.lower() in kandidat:
            return p
    return None


def cari_semua_sepadan(folder: Path, stem: str) -> list[Path]:
    """Cari mask/crop satu wajah maupun beberapa wajah dari foto yang sama."""
    stem = stem.lower()
    hasil = []
    for p in daftar_citra(folder):
        nama = p.stem.lower()
        dasar = nama[:-5] if nama.endswith("_mask") else nama
        if dasar == stem or dasar.startswith(f"{stem}_wajah"):
            hasil.append(p)
    return hasil


def lokasi_crop(citra: np.ndarray, crop: np.ndarray) -> tuple[int, int, float]:
    """Cari posisi crop YuNet di foto asli dengan template matching."""
    cv2 = impor_cv2()
    if crop.shape[0] > citra.shape[0] or crop.shape[1] > citra.shape[1]:
        raise ValueError("ukuran crop lebih besar daripada foto asli")
    abu_asli = cv2.cvtColor(citra, cv2.COLOR_RGB2GRAY)
    abu_crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    hasil = cv2.matchTemplate(abu_asli, abu_crop, cv2.TM_CCOEFF_NORMED)
    _, skor, _, lokasi = cv2.minMaxLoc(hasil)
    return int(lokasi[0]), int(lokasi[1]), float(skor)


def buat_mask_dari_crop(citra: np.ndarray, stem: str, folder_mask: Path,
                        folder_crop: Path) -> np.ndarray:
    """Pasang kembali mask crop ke kanvas foto asli pada posisi crop-nya."""
    h, w = citra.shape[:2]
    kanvas = np.zeros((h, w), dtype=bool)
    mask_list = cari_semua_sepadan(folder_mask, stem)
    if not mask_list:
        raise ValueError("mask tidak ditemukan")
    terpasang = 0
    for mask_path in mask_list:
        stem_crop = mask_path.stem[:-5] if mask_path.stem.lower().endswith("_mask") else mask_path.stem
        crop_path = cari_sepadan(folder_crop, stem_crop)
        if crop_path is None:
            continue
        crop = baca_rgb(crop_path)
        x, y, skor = lokasi_crop(citra, crop)
        if skor < 0.90:
            continue
        mask = baca_mask(mask_path, (crop.shape[1], crop.shape[0]))
        kanvas[y:y + crop.shape[0], x:x + crop.shape[1]] |= mask
        terpasang += 1
    if not terpasang:
        raise ValueError(
            "posisi crop tidak ditemukan; periksa folder crop dan nama mask"
        )
    return kanvas


def baca_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def baca_mask(path: Path, ukuran: tuple[int, int]) -> np.ndarray:
    """Baca mask dan ubah ke ukuran citra asli (lebar, tinggi)."""
    with Image.open(path) as im:
        mask = im.convert("L")
        if mask.size != ukuran:
            # Mask dari citra kerja 256 px boleh diperbesar bila rasio aspek sama.
            rasio_mask = mask.width / mask.height
            rasio_asli = ukuran[0] / ukuran[1]
            if abs(rasio_mask - rasio_asli) / rasio_asli > 0.02:
                raise ValueError(
                    f"rasio aspek mask {mask.size} tidak sama dengan citra asli {ukuran}; "
                    "mask crop tidak dapat dipasang tanpa koordinat crop"
                )
            mask = mask.resize(ukuran, Image.Resampling.NEAREST)
        return np.asarray(mask) > 127


def terapkan_mask(citra: np.ndarray, mask: np.ndarray) -> np.ndarray:
    hasil = np.zeros_like(citra)
    hasil[mask] = citra[mask]
    return hasil


def buat_canny(citra_rgb: np.ndarray, blur: int = 5) -> tuple[np.ndarray, int, int]:
    cv2 = impor_cv2()
    abu = cv2.cvtColor(citra_rgb, cv2.COLOR_RGB2GRAY)
    if blur > 1:
        if blur % 2 == 0:
            blur += 1
        abu = cv2.GaussianBlur(abu, (blur, blur), 0)
    median = float(np.median(abu))
    bawah = int(max(0, 0.7 * median))
    atas = int(min(255, 1.3 * median))
    tepi = cv2.Canny(abu, bawah, atas)
    return cv2.cvtColor(tepi, cv2.COLOR_GRAY2RGB), bawah, atas


def impor_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as e:
        raise SystemExit(
            "OpenCV belum terpasang. Jalankan: pip install opencv-python"
        ) from e
    return cv2


class YuNet:
    def __init__(self, model: Path, skor: float = 0.9, nms: float = 0.3,
                 top_k: int = 5000, sisi_deteksi: int = 640):
        if not model.exists():
            kandidat = sorted(ROOT.rglob("*.onnx"))
            pilihan = [k for k in kandidat if "yunet" in k.name.lower()]
            if pilihan:
                model = pilihan[0]
                print(f"Model YuNet ditemukan otomatis: {model}")
            else:
                raise SystemExit(
                    f"Model YuNet tidak ditemukan: {model}\n"
                    "Letakkan model .onnx di folder SEGMENTASI atau gunakan "
                    "argumen --model <path-model>."
                )
        self.cv2 = impor_cv2()
        if not hasattr(self.cv2, "FaceDetectorYN_create"):
            raise SystemExit("OpenCV ini tidak menyediakan FaceDetectorYN_create.")
        self.detektor = self.cv2.FaceDetectorYN_create(
            str(model), "", (320, 320), skor, nms, top_k
        )
        self.sisi_deteksi = sisi_deteksi

    def deteksi(self, citra_rgb: np.ndarray) -> tuple[list[Kotak], float]:
        h, w = citra_rgb.shape[:2]
        skala = min(1.0, self.sisi_deteksi / max(w, h))
        if skala < 1.0:
            kecil = self.cv2.resize(
                citra_rgb, (round(w * skala), round(h * skala)),
                interpolation=self.cv2.INTER_LINEAR,
            )
        else:
            kecil = citra_rgb
        bgr = self.cv2.cvtColor(kecil, self.cv2.COLOR_RGB2BGR)
        self.detektor.setInputSize((kecil.shape[1], kecil.shape[0]))
        mulai = time.perf_counter()
        _, wajah = self.detektor.detect(bgr)
        waktu_ms = (time.perf_counter() - mulai) * 1000
        hasil: list[Kotak] = []
        if wajah is not None:
            for f in wajah:
                hasil.append(Kotak(
                    x=float(f[0]) / skala,
                    y=float(f[1]) / skala,
                    w=float(f[2]) / skala,
                    h=float(f[3]) / skala,
                    skor=float(f[-1]),
                ))
        return hasil, waktu_ms


def iou(a: Kotak, b: Kotak) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.x2, b.x2), min(a.y2, b.y2)
    irisan = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    gabungan = a.w * a.h + b.w * b.h - irisan
    return irisan / gabungan if gabungan > 0 else 0.0


def cocokkan(deteksi: list[Kotak], acuan: list[Kotak], ambang_iou: float = 0.5):
    """Pencocokan greedy satu-ke-satu berdasarkan IoU terbesar."""
    pasangan = []
    for i, d in enumerate(deteksi):
        for j, a in enumerate(acuan):
            nilai = iou(d, a)
            if nilai >= ambang_iou:
                pasangan.append((nilai, i, j))
    pasangan.sort(reverse=True)
    det_terpakai, acu_terpakai, cocok = set(), set(), []
    for nilai, i, j in pasangan:
        if i in det_terpakai or j in acu_terpakai:
            continue
        det_terpakai.add(i)
        acu_terpakai.add(j)
        cocok.append((i, j, nilai))
    tp = len(cocok)
    fp = len(deteksi) - tp
    fn = len(acuan) - tp
    return tp, fp, fn, cocok


def metrik(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def baca_acuan(path: Path) -> dict[str, list[Kotak]]:
    if not path.exists():
        raise SystemExit(
            f"Berkas acuan tidak ditemukan: {path}\n"
            "Buat acuan.csv dengan kolom nama_citra,x,y,w,h, atau jalankan "
            "perintah buat-acuan lalu periksa hasilnya secara manual."
        )
    hasil: dict[str, list[Kotak]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        wajib = {"nama_citra", "x", "y", "w", "h"}
        if not reader.fieldnames or not wajib.issubset(set(reader.fieldnames)):
            raise SystemExit("acuan.csv harus memiliki kolom: nama_citra,x,y,w,h")
        for baris in reader:
            hasil[baris["nama_citra"]].append(Kotak(
                float(baris["x"]), float(baris["y"]),
                float(baris["w"]), float(baris["h"]),
            ))
    return hasil


def gambar_panel(citra: np.ndarray, deteksi: list[Kotak], acuan: list[Kotak],
                 judul: str) -> Image.Image:
    im = Image.fromarray(citra).convert("RGB")
    skala = min(1.0, 480 / max(im.size))
    if skala < 1.0:
        im = im.resize((round(im.width * skala), round(im.height * skala)))
    draw = ImageDraw.Draw(im)
    for a in acuan:
        draw.rectangle([a.x * skala, a.y * skala, a.x2 * skala, a.y2 * skala],
                       outline=(0, 200, 0), width=3)
    for d in deteksi:
        draw.rectangle([d.x * skala, d.y * skala, d.x2 * skala, d.y2 * skala],
                       outline=(255, 0, 0), width=2)
        draw.text((d.x * skala + 2, max(0, d.y * skala - 14)),
                  f"{d.skor:.2f}", fill=(255, 0, 0))
    panel = Image.new("RGB", (im.width, im.height + 28), "white")
    panel.paste(im, (0, 28))
    ImageDraw.Draw(panel).text((6, 7), judul, fill="black")
    return panel


def gabung_panel(panel: list[Image.Image]) -> Image.Image:
    lebar = sum(p.width for p in panel)
    tinggi = max(p.height for p in panel)
    hasil = Image.new("RGB", (lebar, tinggi), "white")
    x = 0
    for p in panel:
        hasil.paste(p, (x, 0))
        x += p.width
    return hasil


def tulis_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def perintah_buat_acuan(args) -> None:
    citra_list = daftar_citra(args.asli)
    if not citra_list:
        raise SystemExit(f"Tidak ada citra asli di {args.asli}")
    yunet = YuNet(args.model, args.skor, args.nms, args.top_k, args.sisi_deteksi)
    rows = []
    for path in citra_list:
        citra = baca_rgb(path)
        deteksi, _ = yunet.deteksi(citra)
        for d in deteksi:
            rows.append({
                "nama_citra": path.relative_to(args.asli).as_posix(),
                "x": f"{d.x:.2f}", "y": f"{d.y:.2f}",
                "w": f"{d.w:.2f}", "h": f"{d.h:.2f}",
                "skor_yunet": f"{d.skor:.4f}",
                "status_pemeriksaan": "BELUM_DIPERIKSA_MANUAL",
            })
        print(f"{path.relative_to(args.asli).as_posix()}: {len(deteksi)} wajah")
    tulis_csv(args.keluaran_acuan,
              ["nama_citra", "x", "y", "w", "h", "skor_yunet", "status_pemeriksaan"],
              rows)
    print(f"\nAcuan awal tersimpan: {args.keluaran_acuan}")
    print("PENTING: periksa dan koreksi kotak ini manual sebelum disebut ground truth.")


def perintah_uji(args) -> None:
    citra_list = daftar_citra(args.asli)
    if not citra_list:
        raise SystemExit(f"Tidak ada citra asli di {args.asli}")
    acuan_map = baca_acuan(args.acuan)
    yunet = YuNet(args.model, args.skor, args.nms, args.top_k, args.sisi_deteksi)
    args.hasil.mkdir(parents=True, exist_ok=True)
    (args.hasil / "panel").mkdir(exist_ok=True)

    total = {v: {"tp": 0, "fp": 0, "fn": 0, "waktu": [], "citra": 0}
             for v in VARIAN}
    per_citra, semua_deteksi, catatan = [], [], []

    for path in citra_list:
        citra = baca_rgb(path)
        h, w = citra.shape[:2]
        nama_rel = path.relative_to(args.asli).as_posix()
        acuan = acuan_map.get(nama_rel, acuan_map.get(path.name, []))
        if not acuan:
            catatan.append(f"{nama_rel}: tidak ada kotak acuan, citra dilewati")
            continue

        varian_citra: dict[str, np.ndarray] = {"asli": citra}
        for nama, folder in (("mask_kmeans", args.mask_kmeans),
                             ("mask_sad", args.mask_sad)):
            try:
                mask = buat_mask_dari_crop(citra, path.stem, folder, args.crop)
            except ValueError as e:
                catatan.append(f"{nama_rel}: {nama} dilewati ({e})")
                continue
            varian_citra[nama] = terapkan_mask(citra, mask)
        canny, bawah, atas = buat_canny(citra, args.blur_canny)
        varian_citra["canny"] = canny

        panel = []
        for nama in VARIAN:
            if nama not in varian_citra:
                continue
            deteksi, waktu = yunet.deteksi(varian_citra[nama])
            tp, fp, fn, _ = cocokkan(deteksi, acuan, args.ambang_iou)
            precision, recall, f1 = metrik(tp, fp, fn)
            total[nama]["tp"] += tp
            total[nama]["fp"] += fp
            total[nama]["fn"] += fn
            total[nama]["waktu"].append(waktu)
            total[nama]["citra"] += 1
            per_citra.append({
                "nama_citra": nama_rel, "varian": nama,
                "jumlah_acuan": len(acuan), "jumlah_deteksi": len(deteksi),
                "tp": tp, "fp": fp, "fn": fn,
                "precision": f"{precision:.4f}", "recall": f"{recall:.4f}",
                "f1": f"{f1:.4f}", "waktu_ms": f"{waktu:.2f}",
                "canny_bawah": bawah if nama == "canny" else "",
                "canny_atas": atas if nama == "canny" else "",
            })
            for d in deteksi:
                semua_deteksi.append({
                    "nama_citra": nama_rel, "varian": nama,
                    "x": f"{d.x:.2f}", "y": f"{d.y:.2f}",
                    "w": f"{d.w:.2f}", "h": f"{d.h:.2f}",
                    "skor": f"{d.skor:.4f}",
                })
            panel.append(gambar_panel(
                varian_citra[nama], deteksi, acuan,
                f"{nama} | TP={tp} FP={fp} FN={fn}",
            ))
        if panel:
            nama_panel = nama_rel.replace("/", "__").rsplit(".", 1)[0]
            gabung_panel(panel).save(args.hasil / "panel" / f"{nama_panel}_panel.png")
        print(f"{nama_rel}: selesai ({len(acuan)} acuan)")

    ringkasan = []
    for nama in VARIAN:
        t = total[nama]
        precision, recall, f1 = metrik(t["tp"], t["fp"], t["fn"])
        waktu = t["waktu"]
        ringkasan.append({
            "varian": nama, "jumlah_citra": t["citra"],
            "tp": t["tp"], "fp": t["fp"], "fn": t["fn"],
            "precision": f"{precision:.4f}", "recall": f"{recall:.4f}",
            "f1": f"{f1:.4f}",
            "waktu_ms_rata_rata": f"{statistics.mean(waktu):.2f}" if waktu else "",
            "waktu_ms_sd": f"{statistics.pstdev(waktu):.2f}" if len(waktu) > 1 else "0.00",
        })

    tulis_csv(args.hasil / "ringkasan_4_4.csv", list(ringkasan[0]), ringkasan)
    if per_citra:
        tulis_csv(args.hasil / "hasil_per_citra.csv", list(per_citra[0]), per_citra)
    if semua_deteksi:
        tulis_csv(args.hasil / "semua_deteksi.csv", list(semua_deteksi[0]), semua_deteksi)

    laporan = [
        "# Hasil Uji Subbab 4.4",
        "",
        f"- Ambang skor YuNet: {args.skor}",
        f"- Ambang NMS YuNet: {args.nms}",
        f"- Ambang IoU pencocokan: {args.ambang_iou}",
        "- Canny: Gaussian blur 5x5, ambang otomatis 0,7 x median dan 1,3 x median",
        "- Kotak hijau pada panel: acuan; kotak merah: deteksi YuNet",
        "",
        "| Varian | Citra | TP | FP | FN | Precision | Recall | F1 | Waktu rata-rata (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ringkasan:
        laporan.append(
            f"| {r['varian']} | {r['jumlah_citra']} | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{r['precision']} | {r['recall']} | {r['f1']} | {r['waktu_ms_rata_rata']} |"
        )
    if catatan:
        laporan += ["", "## Catatan", ""] + [f"- {c}" for c in catatan]
    (args.hasil / "laporan_4_4.md").write_text("\n".join(laporan) + "\n", encoding="utf-8")
    print(f"\nSelesai. Hasil tersimpan di {args.hasil}")
    for r in ringkasan:
        print(r)


def buat_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Uji pengaruh mask dan Canny terhadap YuNet")
    sub = parser.add_subparsers(dest="perintah", required=True)
    for nama in ("buat-acuan", "uji"):
        sp = sub.add_parser(nama)
        sp.add_argument("--asli", "--dataset-mentah", dest="asli", type=Path, default=ROOT / "data" / "dataset_mentah")
        sp.add_argument("--mask-kmeans", type=Path, default=ROOT / "hasil" / "kmeans")
        sp.add_argument("--mask-sad", type=Path, default=ROOT / "hasil" / "sad")
        sp.add_argument("--crop", type=Path, default=ROOT / "data" / "crop_yunet")
        sp.add_argument("--model", type=Path,
                        default=ROOT / "segmentasi" / "face_detection_yunet_2023mar.onnx")
        sp.add_argument("--skor", type=float, default=0.9)
        sp.add_argument("--nms", type=float, default=0.3)
        sp.add_argument("--top-k", type=int, default=5000)
        sp.add_argument("--sisi-deteksi", type=int, default=640)
        sp.add_argument("--acuan", type=Path, default=ROOT / "data" / "acuan_yunet_4_4.csv")
        sp.add_argument("--keluaran-acuan", type=Path, default=ROOT / "data" / "acuan_awal_yunet_4_4.csv")
        sp.add_argument("--hasil", type=Path, default=ROOT / "hasil" / "uji_yunet_4_4")
        sp.add_argument("--ambang-iou", type=float, default=0.5)
        sp.add_argument("--blur-canny", type=int, default=5)
    return parser


if __name__ == "__main__":
    args = buat_parser().parse_args()
    if args.perintah == "buat-acuan":
        perintah_buat_acuan(args)
    else:
        perintah_uji(args)
