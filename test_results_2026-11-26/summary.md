# Ringkasan Hasil Pengujian Hardware

Sumber data: `/home/brin-microscope/Documents/Tugas-Akhir/Hardware/test_logs_2026-11-26`

## D2. Latensi Perintah Motor

| Jalur | n | Rata-rata (ms) | SD | p50 | p95 | Maks |
|---|---|---|---|---|---|---|
| Lokal (Jetson→GRBL) | 100 | 7.1 | 0.4 | 7.1 | 7.6 | 7.9 |
| Cloud end-to-end | 100 | 80.7 | 49.7 | 67.1 | 132.5 | 317.6 |
| Cloud satu-arah (kirim→Jetson) | 100 | 60.3 | 49.4 | 47.5 | 101.8 | 304.4 |

Perintah tidak sampai ke Jetson: **0**.

## D3. Latensi Video & FPS

| Metrik | n | Rata-rata | SD | p50 | p95 | Maks |
|---|---|---|---|---|---|---|
| Latensi (ms) | 9592 | 1132.6 | 1040.2 | 842.1 | 3130.0 | 6577.5 |
| FPS | 598 | 16.0 | 5.9 | 17.0 | 25.0 | 42.0 |
| Jarak antar-frame (ms) | 9591 | 62.4 | 74.1 | 46.5 | 163.3 | 1893.6 |
| Bitrate (kbps) | 598 | 38557.8 | 14240.9 | 40855.0 | 59761.1 | 100944.2 |

## D4. Validasi Estimasi Waktu Grid Scan (persamaan 3–4)

| Grid | Tile | Prediksi (s) | Aktual rata-rata (s) | SD | MAPE (%) | Overhead/tile (s) |
|---|---|---|---|---|---|---|
| 3x3 | 9 | 14.9 | 14.3 | 0.8 | 5.6 | -0.06 |
| 5x5 | 25 | 39.8 | 39.3 | 0.8 | 1.8 | -0.02 |
| 10x10 | 100 | 152.0 | 151.1 | 5.1 | 2.7 | -0.01 |

MAPE persamaan (3)–(4) saja: **3.35%**. Overhead capture+unggah rata-rata **-0.03 s/tile**; model diperluas `T = T_pred + n·t_capture` memberi MAPE **2.99%** (t_capture diestimasi dari data yang sama — untuk validasi yang adil, estimasi dari grid kecil lalu uji di grid besar).

## D5. Uji Rate-Limit (persamaan 6)

| Kanal | Dikirim/detik | Diterima/detik (rata-rata) | Diterima/detik (maks) | Total ditolak |
|---|---|---|---|---|
| rest | 20.0 | 1.70 | 3 | 183 |
| ws | 18.2 | 3.64 | 4 | 160 |

## D6. Termal & Sumber Daya Jetson

| Suhu CPU maks (°C) | Suhu GPU maks (°C) | RAM maks (%) | RAM rata-rata (%) | CPU rata-rata (%) | Durasi RAM > 75% (s) |
|---|---|---|---|---|---|
| 55.7 | 55.6 | 59.0 | 58.2 | 28.9 | nan |

## D7. Uji Watchdog Keep-Alive (fail-safe)

20 percobaan (20 saat motor bergerak). 0 pemicu ulang saat Wi-Fi tersambung-putus kembali tidak dihitung. Waktu berhenti diukur dari `FEED_HOLD_SENT` karena telemetri tidak tercatat selama koneksi putus.

| Metrik | n | Rata-rata (ms) | SD | p95 | Maks |
|---|---|---|---|---|---|
| Pesan terakhir → watchdog terpicu | 20 | 3094 | 64 | 3215 | 3244 |
| Pesan terakhir → feed hold terkirim | 20 | 3095 | 65 | 3216 | 3249 |
