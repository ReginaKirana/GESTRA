# Benchmark GESTRA

Angka di CLAUDE.md §4 adalah **target**. Tabel ini hanya berisi hasil ukur nyata.

## Milestone 1 — belum diukur

| Metrik | Target | Hasil | Perangkat | Tanggal |
|---|---|---|---|---|
| Latensi kursor (frame → event Quartz), p95 | < 100 ms | belum diukur | – | – |
| CPU total proses (rata-rata, sesi 10 menit) | < 30% | belum diukur | – | – |

Cara ukur sementara: jalankan `python main.py` selama 10 menit lalu keluar dengan `Q`.
Ringkasan telemetry (mean/p95 per tahap dan CPU rata-rata) dicetak di terminal.
Catatan: latensi `e2e` dihitung dari timestamp setelah `cap.read()` sampai event mouse
terkirim, sehingga belum mencakup latensi sensor kamera.

## Loop tampilan (HUD + overlay kursor), benchmark sintetis — 2026-11-29

Diukur dengan `python -m tests.bench.bench_hud_loop --frames 300` (frame sintetis 1280×720,
478 landmark, jendela OpenCV dan NSWindow sungguhan, diberi jeda seperti kamera 30 fps).
Tanpa kamera dan model, jadi ini **bukan** latensi kursor end-to-end. Angka mean / p95 (ms).

| Tahap | `main` (M2) | `feat/m2-dwell-overlay` sebelum perbaikan | sesudah perbaikan |
|---|---|---|---|
| overlay (cincin dwell) | – | 0,62 / 0,95 | 0,33 / 0,64 |
| hud (compose + imshow) | 22,0 / 24,5 (termasuk waitKey) | 20,8 / 23,1 (termasuk waitKey) | 8,5 / 10,2, hanya 155 dari 300 frame (15 Hz) |
| event (`cv2.waitKey(1)`, tiap frame) | (di dalam hud) | (di dalam hud) | 12,9 / 14,8 |
| total tampilan per frame | 22,1 / 24,6 | 21,6 / 24,1 | 17,7 / 24,8 |

Catatan:
- Di macOS, `cv2.waitKey(1)` memblok ±11 ms walau tidak ada gambar baru (backend Cocoa
  OpenCV menunggu event dengan granularitas ±10 ms), dan ±16 ms tepat setelah `imshow`.
- Perangkat: MacBook (Apple Silicon) pengembang, mode `--show-video` memberi angka serupa.
- Angka FPS dan latensi dengan kamera sungguhan belum diukur ulang setelah perbaikan.
