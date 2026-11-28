# ADR 004 — Bridge WebSocket lokal untuk UI Tauri

- **Status:** Diterima (Milestone 3, C.1)
- **Tanggal:** 2026-11-29
- **Terkait:** `core/bridge.py`, `core/protocol.py`, `core/events.py`, `core/app.py`, CLAUDE.md §1, §3.1, §7 (M3)

## Konteks

UI Tauri (M3) harus menampilkan status, telemetri, pratinjau landmark, langkah agent, dan dialog Safety Gate, serta mengirim perintah ke Python. Syaratnya:

- Hanya lokal. Halaman web lain di browser dan proses di jaringan tidak boleh ikut bicara.
- Tidak ada frame kamera atau audio yang keluar dari proses Python, termasuk ke UI.
- UI tidak boleh menjadi jalan pintas melewati Safety Gate.
- Loop tracking tidak boleh menunggu UI (target latensi < 100 ms p95).

## Keputusan

1. **Transport.** Server `websockets` (API asyncio) di thread `gestra-bridge`. Socket dibuat sendiri dan di-bind langsung ke IP loopback (`localhost` → `127.0.0.1`), tanpa resolusi nama. Host non-loopback ditolak di config **dan** di bridge.
2. **Pemeriksaan handshake.** Peer harus loopback. Header `Host` harus `127.0.0.1|localhost|[::1]:<port>` (anti DNS rebinding). `Origin` harus ada di `GESTRA_BRIDGE_ORIGINS` (tanpa wildcard; Origin kosong ditolak). Maksimal 4 klien.
3. **Token sesi.** `secrets.token_urlsafe(32)` baru setiap kali aplikasi start, ditulis ke `~/Library/Application Support/GESTRA/bridge.token` (mode `0600`) dan dihapus saat berhenti. Pesan pertama wajib `auth` dalam `GESTRA_BRIDGE_AUTH_TIMEOUT_MS`. Kalau tidak, koneksi ditutup dengan kode `4401`. Perbandingan memakai `hmac.compare_digest`. Token tidak pernah masuk log atau audit.
4. **Protokol berversi.** Amplop `{"v":1,"type","id","ts","data"}`. Setiap tipe masuk punya skema tertutup: field tak dikenal (mis. `"confirmed": true`), tipe salah, atau versi lain ditolak dengan pesan `error`, dan handler tidak dipanggil. Pesan maksimal 64 KiB (lebih besar → koneksi ditutup, kode `1009`).
5. **Data keluar hanya primitif JSON.** `encode_outbound` menolak array numpy, bytes, NaN, dan objek lain. Pratinjau kamera hanya berisi titik `x,y` ternormalisasi (3 desimal, setiap titik wajah ke-`GESTRA_BRIDGE_FACE_STRIDE`).
6. **Tidak memblokir.** `publish()` aman dari thread mana pun. Setiap klien punya antrean 32 pesan; jika penuh, pesan tertua dibuang. Status dan telemetri dikirim pada `GESTRA_BRIDGE_TELEMETRY_HZ`, landmark pada `GESTRA_BRIDGE_LANDMARKS_HZ`, dan perubahan gate segera.
7. **Gate tetap satu-satunya sumber kebenaran.**
   - Perintah UI masuk ke antrean main thread yang sudah ada (`MainThreadQueue`), lalu `handle_bridge_command` di `core/app.py`. Bridge tidak pernah memanggil executor.
   - `gate.respond` membawa `id` konfirmasi yang ditampilkan. `SafetyGate.respond(..., confirmation_id=...)` menolak jawaban untuk konfirmasi lain, sehingga klik YA yang terlambat tidak bisa menyetujui aksi baru.
   - Jawaban UI tercatat sebagai `ConfirmSource.BUTTON`.
   - `macro.run` hanya menerima nama dari `executor/macros.py` dan berjalan lewat executor, jadi setiap langkah risky tetap berhenti di gate.
   - `assistant.text` ditolak selama gate menunggu, agar teks "ya" tidak menjadi jawaban di luar tombol.
   - Setiap kali gate selesai (UI, suara, gestur, timeout), semua klien menerima `gate.resolved`.

## Pesan

| Arah | Tipe | `data` |
|---|---|---|
| UI → Python | `auth` | `{token}` |
| | `ping` | `{}` → dijawab `pong` |
| | `gate.respond` | `{id: int, approved: bool}` |
| | `control.pause` / `control.resume` / `control.recalibrate` | `{}` |
| | `assistant.ptt` | `{}` (toggle rekam) |
| | `assistant.text` | `{text}` (1–500 karakter) |
| | `macro.run` | `{name}` (`mode_kerja`, `mode_fokus`, `mode_presentasi`, `mode_kuliah`) |
| Python → UI | `hello` | `{protocol, client_id}` |
| | `ack` / `error` | `{ref}` / `{ref, message}` |
| | `status` | `offline_mode`, `send_audio`, `control{mode, cursor, dwell_progress, gesture, ...}`, `assistant{state, transcript, steps[], pending}` |
| | `telemetry` | `{fps, cpu_process, cpu_total, stages{name: {last_ms, mean_ms, p95_ms, count}}}` |
| | `landmarks` | `{face: [[x,y]...], face_stride, hand: [[x,y]...], pose, gesture}` |
| | `gate.pending` / `gate.resolved` | `{id, tool, summary, details[], timeout_s, remaining_s}` / `{id}` |

Pengaturan (`settings.json`), status izin, audit log, dan undo untuk layar 5 akan ditambahkan sebagai tipe baru di C.4, tetap di protokol `v: 1` karena hanya menambah tipe.

## Konsekuensi

- (+) Halaman web, proses jaringan, dan klien tanpa token tidak bisa memakai bridge. Dibuktikan oleh `tests/integration/test_bridge_security.py`.
- (+) Dialog UI dan gate tersinkron, dan UI tidak bisa melewati gate. Dibuktikan oleh `tests/integration/test_bridge_gate_sync.py`.
- (−) Proses lokal lain milik pengguna yang sama bisa membaca file token. Ini sama dengan batas kepercayaan proses pengguna di macOS dan diterima.
- (−) Klien yang lambat kehilangan pesan telemetri lama. Status dikirim ulang berkala, jadi state di UI pulih sendiri.
- Bridge gagal start (mis. port terpakai) hanya mematikan UI; HUD OpenCV tetap jalan.
