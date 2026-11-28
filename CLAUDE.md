# CLAUDE.md — GESTRA

Asisten AI multimodal untuk mengendalikan laptop dengan gerakan kepala, gestur tangan, dan suara Bahasa Indonesia.
Target platform repo ini: **macOS Apple Silicon (M1+)**, Python 3.11–3.12.
Bahasa kode: Inggris. Bahasa UI, pesan pengguna, dan perintah suara: Bahasa Indonesia.

---

## 1. Ringkasan Produk & Prinsip Privasi (tidak boleh dilanggar)

- **Tanpa perangkat keras tambahan.** Hanya webcam dan mikrofon bawaan laptop.
- **Video dan audio mentah 100% diproses on-device.** Frame kamera tidak pernah ditulis ke disk, dicatat di log, atau dikirim ke jaringan.
- **Jaringan hanya dipakai saat push-to-talk aktif**, dan hanya untuk perintah yang tidak dikenali matcher offline:
  - Penyedia LLM dipilih lewat `LLM_PROVIDER`: `openrouter` (default, `OPENROUTER_API_KEY`) atau `google` (Google AI Studio, `GEMINI_API_KEY`). Nilai `auto` mendeteksi dari awalan key (`sk-or-` → OpenRouter, `AIza` → Google).
  - Default (`GESTRA_SEND_AUDIO=false`): hanya **teks** perintah hasil transkripsi lokal yang dikirim ke penyedia LLM. Audio mentah tidak pernah keluar dari perangkat.
  - Opsional (`GESTRA_SEND_AUDIO=true`): klip audio push-to-talk boleh dikirim, **hanya** ke provider `google`. Untuk `openrouter` opsi ini diabaikan dan yang dikirim tetap teks saja. Opsi ini wajib ditampilkan jelas di UI pengaturan dan mati secara default.
  - Dengan OpenRouter, teks perintah melewati OpenRouter sebelum sampai ke penyedia model. Pihak perantara ini wajib disebut di dokumentasi privasi dan di panel privasi UI (Milestone 3).
  - Setiap pengiriman (tujuan, model, teks, jumlah byte audio) dan setiap kegagalan (status HTTP) wajib tercatat di log audit lokal **sebelum** request dikirim. Konteks untuk agent (nama file, judul jendela) dikirim seminimal mungkin.
- **Umpan balik suara (TTS)** memakai perintah macOS `say` secara lokal, tanpa jaringan. Selama GESTRA berbicara, audio mikrofon dibuang agar suaranya sendiri tidak ikut tertranskripsi.
- **Mode offline** (`GESTRA_OFFLINE_MODE=true`): tidak ada panggilan jaringan sama sekali. Kursor kepala, gestur, dan matcher perintah offline tetap jalan.
- Jangan pernah menulis `GEMINI_API_KEY` atau isi `.env` ke log, test fixture, atau commit.

## 2. Arsitektur 4 Lapisan

```
INPUT            PERCEPTION                         UNDERSTANDING                      OS EXECUTION
Webcam ───────▶  Face Landmarker (478 titik,  ───▶  Head pose → cursor mapping   ───▶  Quartz Event Services
                 52 blendshapes)                    Blink/expression state machine     (gerak, klik, scroll, drag)
          ───▶   Hand Landmarker (21 titik)   ───▶  Gesture classifier + debouncer      PyAutoGUI hanya sebagai fallback
                 OpenCV (capture, preprocess)
                 One Euro Filter (smoothing)
Mikrofon (PTT) ▶ VAD + STT lokal              ───▶  Hybrid router:                ───▶  Tool executor (app, file, web, sistem, makro)
                 (faster-whisper, on-device)        1) Offline command matcher         └─ Safety Confirmation Gate
                                                     2) LLM function calling             └─ send2trash, audit log, undo
                                                        (OpenRouter / Google AI Studio,  └─ TTS lokal (`say`)
                                                         model dari .env)
```

Aturan lapisan:
- Lapisan hanya boleh memanggil lapisan di sebelah kanannya. `executor/` tidak boleh mengimpor `perception/`.
- Komunikasi antar-lapisan lewat dataclass bertipe di `core/events.py` (mis. `HeadPose`, `GestureEvent`, `CommandIntent`, `ActionRequest`).
- **Hybrid router:** perintah yang cocok dengan matcher offline (≥ ambang `GESTRA_OFFLINE_MATCH_THRESHOLD`) dieksekusi tanpa jaringan. Perintah lain diteruskan ke penyedia LLM, kecuali mode offline aktif.
- **LLM multi-provider** (`agent/gemini_client.py`, lihat `docs/decisions/002-multi-provider-llm.md`):
  - `openrouter`: endpoint OpenAI-compatible `{OPENROUTER_BASE_URL}/chat/completions` dengan `tools`, dikirim memakai `urllib` standar (tanpa dependensi HTTP tambahan).
  - `google`: SDK `google-genai` (`from google import genai`).
  - Kedua provider memakai deklarasi tool eksplisit yang sama dari katalog executor. Nama model selalu dibaca dari `GEMINI_MODEL`, jangan di-hardcode (untuk OpenRouter berformat `vendor/model`, mis. `google/gemini-2.5-flash`).
  - Wajib ada timeout, retry dengan backoff (hanya untuk 408/429/5xx dan galat jaringan), pencatatan status HTTP dan pesan error asli ke `log.warning` dengan API key disamarkan, serta fallback ke pesan "perintah belum dipahami".
  - Saat `GESTRA_OFFLINE_MODE=true`, client dan request tidak boleh dibuat sama sekali, untuk provider mana pun.
  - Output tool call dari provider mana pun hanya berupa **permintaan**: tetap divalidasi executor dan berhenti di Safety Gate jika risky.
- **Tool executor:** setiap tool punya skema argumen, kategori izin (`app`, `file`, `web`, `system`, `message`, `macro`), dan flag `risky`. Langkah makro didefinisikan tetap di `executor/macros.py`. LLM hanya boleh memilih nama makro, dan setiap langkahnya dinilai serta di-gate sendiri-sendiri.

## 3. Aturan Keselamatan & UX Kritis

1. **Safety Confirmation Gate.** Aksi berisiko (hapus/pindah file, kirim pesan/email, transaksi atau pembayaran, ubah pengaturan sistem, menutup aplikasi dengan data belum tersimpan) **wajib** berhenti di gate:
   - Tampilkan ringkasan aksi.
   - Minta konfirmasi lewat suara ("ya"/"batal"), gestur (jempol), atau tombol.
   - Timeout tanpa jawaban berarti **batal**.
   - Gate tidak boleh bisa dilewati oleh output LLM. Status `risky` ditentukan oleh executor, bukan oleh model.
2. **Tidak ada penghapusan permanen.** Semua "hapus" memakai `send2trash`. `os.remove`, `shutil.rmtree`, dan `rm` dilarang di `executor/`.
3. **Audit log dan undo.** Setiap aksi tercatat di `~/Library/Application Support/GESTRA/audit.log` (tanpa frame atau audio). Aksi file yang bisa dibalik wajib punya operasi undo.
4. **Anti Midas Touch.**
   - Kedipan dan gestur melewati state machine: `IDLE → CANDIDATE → CONFIRMED → COOLDOWN`.
   - Syarat konfirmasi: durasi minimum `GESTRA_GESTURE_HOLD_MS` dan cooldown `GESTRA_GESTURE_COOLDOWN_MS`.
   - **Dwell Click adalah cara klik kepala-saja default** (`GESTRA_DWELL_ENABLED=true`, lihat ADR 003):
     - Klik kiri terpicu sekali saat kursor bertahan dalam `GESTRA_DWELL_RADIUS_PX` (25 px) selama `GESTRA_DWELL_TIME_MS` (1000 ms).
     - Setelah klik, dwell terkunci sampai kursor keluar radius. Dwell juga terkunci saat jeda kendali, drag/scroll/gestur, kalibrasi, wajah hilang, dan cahaya rendah.
     - Dwell **wajib terkunci otomatis setiap kali dialog Safety Gate muncul**, agar kursor yang diam tidak bisa menyetujui aksi risky.
   - Kedipan alami (< `GESTRA_BLINK_MIN_MS`) diabaikan. Klik kedip ganda (jendela `GESTRA_DOUBLE_BLINK_WINDOW_MS`) hanya opsi, mati secara default (`GESTRA_BLINK_CLICK_ENABLED=false`).
   - Tersedia "jeda kendali" (gestur atau perintah suara) yang membekukan kursor.
5. **Fallback pencahayaan rendah.** Jika rata-rata luminans frame < `GESTRA_LOW_LIGHT_THRESHOLD` atau confidence landmark turun di bawah ambang selama > 1 detik:
   - Bekukan kursor.
   - Tampilkan notifikasi.
   - Alihkan otomatis ke mode suara.
   - Pulihkan otomatis saat kondisi kembali normal.
6. **Target besar.** Elemen UI interaktif minimal 44 px, aksi utama 52–56 px. Kursor kepala tidak sepresisi mouse.
7. **Izin macOS.** Aplikasi memeriksa dan memandu pengguna mengaktifkan Camera, Microphone, Accessibility (kontrol input), dan Input Monitoring (hotkey push-to-talk global). Kalau izin belum diberikan, tampilkan pesan, jangan crash.
8. PyAutoGUI `FAILSAFE` tetap aktif. Sudut layar adalah tombol darurat.

## 4. Target Benchmark Performa

| Metrik | Target | Cara ukur |
|---|---|---|
| Latensi kursor (gerak kepala → kursor) | < 100 ms (p95) | Timestamp frame vs event Quartz, `tests/bench/` |
| Pemakaian CPU total proses | < 30% rata-rata | `psutil`, sesi 10 menit, MacBook Air M1 |
| Akurasi gestur tangan | ≥ 95% | 1.000 percobaan, 10 penguji |
| Akurasi perintah suara Bahasa Indonesia | ≥ 90% | 300 perintah, logat beragam |
| Keberhasilan tugas AI agent | ≥ 85% | 50 skenario bertahap |
| SUS | ≥ 70 | Kuesioner penguji beta |

Angka di atas adalah **target**. Laporkan hasil ukur nyata di `docs/benchmarks.md`, jangan diklaim sebelum diukur.

## 5. Struktur Direktori

```
gestra/
├── CLAUDE.md
├── README.md
├── .env.example
├── requirements.txt
├── main.py                 # entry point; hanya wiring, tanpa logika
├── core/                   # config loader, event bus, dataclass events, state machine, lifecycle
├── perception/             # camera capture, face/hand landmarker wrappers, head pose, gesture classifier, filters
├── agent/                  # STT lokal, offline matcher, Gemini client, tool declarations, hybrid router
├── executor/               # Quartz/PyAutoGUI driver, tool implementations, safety gate, audit log, undo
├── utils/                  # logging, timing/telemetry, permissions check, lighting check
├── models/                 # file .task MediaPipe (tidak di-commit; diunduh lewat scripts/)
├── scripts/                # download_models.sh, run_bench.sh
├── tests/                  # unit/, integration/, bench/
├── docs/                   # benchmarks.md, decisions/ (ADR), privacy.md
└── ui/                     # Tauri app (Milestone 3)
```

Model MediaPipe (unduh lewat `scripts/download_models.sh`):
- `models/face_landmarker.task`: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
- `models/hand_landmarker.task`: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`

## 6. Konvensi Kode & Git

**Kode**
- Type hints wajib.
- Format dengan `ruff format`, lint dengan `ruff check`.
- Semua parameter dibaca dari `.env` lewat `core/config.py`, bukan dari konstanta tersebar.
- Satu modul satu tanggung jawab. Fungsi publik punya docstring singkat.
- Setiap perubahan di `executor/` atau gate wajib disertai test.

**Branch**
- `main` selalu bisa dijalankan.
- Kerjakan fitur di `feat/<milestone>-<topik>`, misalnya `feat/m1-head-cursor`.

**Commit** (Conventional Commits)
- Format: `feat(perception): ...`, `fix(executor): ...`, `test(agent): ...`, `docs: ...`, `chore: ...`.
- Commit kecil dan atomik. `pytest` harus lulus sebelum commit.

**Tag per milestone**
- Setiap milestone yang lolos definisi Done diberi tag beranotasi, misalnya `git tag -a v0.1.0-m1 -m "M1: core tracking + HUD"`.
- Rollback dilakukan dengan `git checkout <tag>` atau branch baru dari tag.
- Jangan pernah `force push` ke `main`.

**Rahasia**
- Jangan commit `.env`, file model, rekaman, atau log.

## 7. Coding Roadmap (urutan prioritas)

Kerjakan berurutan. Jangan mulai milestone berikutnya sebelum definisi Done terpenuhi dan tag dibuat.

### Milestone 1 — Core Tracking + HUD Telemetry (`v0.1.0-m1`)

**Pekerjaan**
1. `core/config.py` (pemuat `.env` tervalidasi) dan `core/events.py`.
2. `perception/camera.py`: capture OpenCV, resolusi dan FPS dari `.env`, cek luminans.
3. `perception/face.py`: Face Landmarker dengan blendshapes, lalu head pose (yaw/pitch).
4. `perception/filters.py`: One Euro Filter dengan parameter dari `.env`.
5. `executor/mouse.py`: gerak dan klik lewat Quartz Event Services, PyAutoGUI sebagai fallback.
6. Klik kedip ganda lewat state machine anti Midas Touch, plus fitur jeda kendali.
7. `perception/hand.py` dan pengklasifikasi gestur: cubit = klik, dua jari = scroll, kepal = drag, dengan debouncer.
8. HUD telemetry (overlay OpenCV sederhana): FPS, latensi per tahap, CPU%, confidence, state machine, status cahaya.
9. Fallback pencahayaan rendah (bekukan kursor dan tampilkan notifikasi).

**Done**
- Kursor bisa dikendalikan kepala dan gestur selama 10 menit tanpa crash.
- HUD menampilkan semua metrik.
- `tests/bench` mencatat latensi p95 dan CPU di `docs/benchmarks.md` (tidak harus sudah memenuhi target, tapi harus terukur).
- Unit test state machine dan filter lulus.

### Milestone 2 — Hybrid Offline + Gemini AI Agent + Safety Gate (`v0.2.0-m2`)

**Pekerjaan**
1. Push-to-talk (hotkey dari `.env`) dengan VAD dan STT lokal (keputusan engine dicatat di `docs/decisions/`).
2. `agent/offline_matcher.py`: minimal 30 perintah dasar Bahasa Indonesia, berjalan tanpa jaringan.
3. `agent/gemini_client.py`: `google-genai`, function calling, timeout dan retry, dan patuh pada mode offline.
4. `agent/tools.py`: deklarasi tool (app, file, web, sistem, makro) dengan kategori izin dan flag `risky`.
5. `agent/router.py`: offline dulu, lalu Gemini; perintah multi-langkah dipecah menjadi daftar `ActionRequest`.
6. `executor/safety_gate.py`: konfirmasi suara, gestur, atau tombol dengan timeout yang berarti batal.
7. `executor/files.py` memakai `send2trash`, ditambah audit log dan undo.

**Done**
- 30 perintah offline lulus test tanpa jaringan.
- Skenario "Hapus semua file .tmp di Unduhan, lalu buka Notion" berhenti di gate, lalu file masuk Trash setelah "ya".
- Test membuktikan output LLM tidak bisa melewati gate.
- Tidak ada `os.remove`/`rmtree` di `executor/` (dicek test).
- Mode offline terbukti tanpa koneksi keluar (dicek test dengan socket di-mock).

### Milestone 3 — WebSocket Bridge + UI Tauri 5 Layar (`v0.3.0-m3`)

**Pekerjaan**
1. `core/bridge.py`: server WebSocket lokal (`127.0.0.1` saja, port dari `.env`) dengan pesan JSON berversi.
   - Status mode, telemetry, langkah agent, permintaan konfirmasi, dan riwayat aksi.
   - Token sesi lokal untuk autentikasi.
2. `ui/` Tauri, 5 layar sesuai Lampiran 4:
   - **Beranda:** toggle tiga mode, pratinjau kamera berupa landmark (bukan video), aktivitas terbaru, makro cepat.
   - **Kalibrasi:** kalibrasi kepala dan sensitivitas.
   - **Gestur:** pustaka gestur dan uji gestur.
   - **Asisten AI:** riwayat perintah, rencana langkah, dialog konfirmasi.
   - **Design system:** navy `#0E1220`, cyan `#3DD6C4`, amber `#FFB547`, Space Grotesk + Inter, target ≥ 44 px, kontras ≥ 4,5:1.
3. Panel izin macOS dan pengaturan privasi (termasuk `GESTRA_SEND_AUDIO`).

**Done**
- Kelima layar berfungsi lewat bridge.
- Dialog konfirmasi UI dan gate di Python tersinkron.
- Bridge menolak koneksi non-lokal.
- Semua elemen interaktif bisa dioperasikan dengan kursor kepala.
- Benchmark M1 diukur ulang dengan UI aktif.

## 8. Cara kerja yang diharapkan dari Claude Code

- Baca file ini sebelum setiap tugas.
- Usulkan rencana singkat sebelum mengubah lebih dari tiga file.
- Jalankan `pytest` setelah setiap perubahan, dan jangan menandai tugas selesai jika test gagal.
- Jangan menambah dependensi tanpa memperbarui `requirements.txt` dan menyebut alasannya.
- Jika permintaan bertentangan dengan Bagian 1 atau 3, berhenti dan tanyakan.