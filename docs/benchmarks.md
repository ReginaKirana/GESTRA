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
