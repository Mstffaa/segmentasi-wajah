# Hasil Uji Subbab 4.4

- Ambang skor YuNet: 0.9
- Ambang NMS YuNet: 0.3
- Ambang IoU pencocokan: 0.5
- Canny: Gaussian blur 5x5, ambang otomatis 0,7 x median dan 1,3 x median
- Kotak hijau pada panel: acuan; kotak merah: deteksi YuNet

| Varian | Citra | TP | FP | FN | Precision | Recall | F1 | Waktu rata-rata (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| asli | 64 | 69 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 12.35 |
| mask_kmeans | 63 | 34 | 0 | 34 | 1.0000 | 0.5000 | 0.6667 | 11.65 |
| mask_sad | 63 | 38 | 0 | 30 | 1.0000 | 0.5588 | 0.7170 | 12.32 |
| canny | 64 | 0 | 0 | 69 | 0.0000 | 0.0000 | 0.0000 | 11.35 |

## Catatan

- orang_01/img1.jpg: mask_kmeans dilewati (mask tidak ditemukan)
- orang_01/img1.jpg: mask_sad dilewati (mask tidak ditemukan)
