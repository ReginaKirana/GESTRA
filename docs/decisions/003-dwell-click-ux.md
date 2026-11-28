# ADR 003 — Dwell click menggantikan klik kedip ganda sebagai default

- **Status:** Diterima (Milestone 2)
- **Tanggal:** 2026-11-28
- **Terkait:** `core/dwell.py`, `core/controller.py`, `utils/hud.py`, CLAUDE.md §3.4 (Anti Midas Touch)

## Konteks

Di M1, klik kepala-saja memakai **kedip ganda** (`DoubleBlinkDetector`). Pada uji coba langsung oleh pengembang di MacBook selama Milestone 2, kedip ganda terasa **melelahkan mata** saat dipakai lama, dan sulit dibedakan dari kedipan alami. Ini temuan kualitatif dari satu penguji. Belum ada pengukuran formal (SUS, tingkat salah klik), dan hal itu dijadwalkan untuk uji beta.

Klik lewat cubit tetap ada, tetapi butuh tangan di depan kamera. Pengguna yang hanya memakai kepala butuh cara klik lain yang tidak membebani mata.

## Keputusan

1. **Dwell click** menjadi cara klik kepala-saja secara default (`GESTRA_DWELL_ENABLED=true`):
   - Klik kiri terpicu **sekali** ketika kursor bertahan di dalam `GESTRA_DWELL_RADIUS_PX` = **25 px** selama `GESTRA_DWELL_TIME_MS` = **1000 ms**. Radius diukur dari titik jangkar, sehingga getaran kecil kepala tidak mereset dwell.
   - Setelah klik, dwell **terkunci** sampai kursor keluar dari radius. Tidak ada klik berulang di tempat yang sama.
   - Dwell juga terkunci saat aplikasi mulai, saat jeda kendali, drag, scroll, gestur sedang berlangsung, kalibrasi, wajah hilang, mode cahaya rendah, dan setelah klik lewat suara.
   - Kedipan alami hanya **menahan** timer, tidak mereset dan tidak menyelesaikan dwell.
2. **Penguncian otomatis saat dialog Safety Gate muncul.** Tombol YA di HUD bisa dikenai dwell. Karena itu, setiap kali konfirmasi baru muncul, dwell dikunci. Kursor yang kebetulan diam di bawah dialog tidak bisa menyetujui aksi risky; pengguna harus menggerakkan kursor ke tombol dengan sengaja lalu menahannya.
3. **Klik kedip ganda dimatikan secara default** (`GESTRA_BLINK_CLICK_ENABLED=false`), tetapi masih tersedia sebagai opsi. Cara klik lain tetap aktif: cubit, perintah suara "klik", dan tombol HUD.
4. **Umpan balik visual:** cincin di minimap kursor HUD terisi kuning, lalu berubah hijau saat klik terjadi. Persentase dwell juga ditampilkan di panel telemetri.

## Alternatif yang dipertimbangkan

- **Memperpanjang jendela kedip ganda atau menaikkan ambang.** Tetap membebani mata dan menambah latensi klik.
- **Kedip panjang (mata tertutup ~1 detik).** Mengurangi salah klik, tetapi mata tertutup membuat kursor membeku dan pengguna tidak bisa melihat target.
- **Dwell tanpa penguncian.** Memicu klik berulang saat kursor beristirahat, yaitu Midas Touch klasik.

## Konsekuensi

- (+) Klik kepala-saja tanpa beban pada mata, tetap patuh pada prinsip anti Midas Touch: satu klik per jangkar, dan penguncian di setiap perubahan situasi.
- (+) Safety Gate tidak bisa disetujui secara tidak sengaja lewat dwell. Ini dibuktikan oleh `tests/unit/test_dwell.py`.
- (−) Membaca atau menunggu dengan kursor diam di atas elemen yang bisa diklik akan memicu klik. Pengguna perlu menggeser kepala sedikit, atau menjeda kendali.
- (−) Nilai 1000 ms / 25 px baru diuji oleh pengembang. Nilai ini harus divalidasi di uji beta (target akurasi dan SUS di CLAUDE.md §4) dan bisa diatur lewat `.env`.
