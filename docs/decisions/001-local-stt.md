# ADR 001 — Engine STT lokal untuk push-to-talk

- **Status:** Diterima (Milestone 2)
- **Tanggal:** 2026-11-28
- **Terkait:** `agent/stt.py`, `core/assistant.py`, `scripts/download_models.sh`, CLAUDE.md §1 dan §7 (M2 pekerjaan 1)

## Konteks

Perintah suara Bahasa Indonesia harus ditranskripsi **100% on-device**. Saat `GESTRA_SEND_AUDIO=false` (default), hanya teks hasil transkripsi yang boleh keluar ke jaringan, dan pada mode offline tidak boleh ada koneksi sama sekali. Engine yang dipilih harus memenuhi syarat berikut:

1. Berjalan di macOS Apple Silicon (M1+) dengan Python 3.11–3.12.
2. Akurasinya cukup untuk Bahasa Indonesia dengan logat beragam (target ≥ 90%, CLAUDE.md §4).
3. Tidak mengganggu loop tracking kepala/tangan (target CPU total < 30%, latensi kursor < 100 ms p95).
4. Bisa memuat model tanpa jaringan saat runtime.
5. Menerima audio langsung dari memori (numpy), tanpa file sementara.

## Opsi yang dipertimbangkan

| Opsi | Kelebihan | Kekurangan |
|---|---|---|
| **faster-whisper** (CTranslate2, CPU int8) | Model Whisper multibahasa, Bahasa Indonesia baik. Menerima array numpy. Ada `local_files_only`. VAD Silero sudah bawaan. Wheel arm64 stabil. | Berjalan di CPU (tidak memakai GPU/ANE). Model `small` cukup besar. |
| mlx-whisper (Apple MLX, GPU) | Memakai GPU Apple Silicon, cepat untuk model besar. | Bersaing dengan MediaPipe untuk GPU/memori bersama. API dan unduhan model kurang eksplisit soal mode offline. Ekosistemnya lebih muda. |
| whisper.cpp (binding Python) | Ringan, mendukung Metal/Core ML. | Binding Python kurang stabil. Konversi dan manajemen model manual. |
| Apple Speech (`SFSpeechRecognizer`, on-device) | Tanpa model tambahan. | Mode on-device untuk `id-ID` tidak terjamin di semua versi macOS, sehingga ada risiko diam-diam memakai server Apple. Butuh izin Speech Recognition tambahan. |
| Vosk | Sangat ringan. | Akurasi Bahasa Indonesia jauh di bawah Whisper. |

## Keputusan

Kami memakai **faster-whisper** dengan model **`small`**, `compute_type=int8`, `beam_size=1` (greedy), di **CPU**.

- Model diunduh sekali lewat `scripts/download_models.sh` ke `models/stt/faster-whisper-<ukuran>`. Model `small` berukuran sekitar 464 MB di disk dan tidak di-commit.
- Saat runtime, `HF_HUB_OFFLINE=1` dan `WhisperModel(..., local_files_only=True)`. Jika model belum ada, aplikasi menampilkan pesan (`SttUnavailableError`) dan tidak mengunduh apa pun.
- Ukuran model, tipe komputasi, dan beam bisa diatur di `.env` (`GESTRA_STT_MODEL`, `GESTRA_STT_COMPUTE_TYPE`, `GESTRA_STT_BEAM_SIZE`), misalnya `base` untuk laptop yang lebih lambat.
- `initial_prompt` berisi kosakata perintah offline (plus "ya, batal") untuk mengarahkan Whisper ke kata-kata perintah.

Alasan utama: faster-whisper menjamin operasi offline secara eksplisit, akurasi Bahasa Indonesia-nya baik, dan memakai CPU sehingga tidak berebut GPU dengan MediaPipe. Transkripsi hanya berjalan sesaat setelah push-to-talk dilepas, di thread terpisah (`gestra-stt`), jadi loop tracking tidak menunggu.

## VAD (deteksi aktivitas suara)

Ada dua lapis VAD, keduanya di memori:

1. **`EnergyVAD`** (`agent/stt.py`, numpy murni) sebelum Whisper:
   - Klip dengan suara < `GESTRA_VAD_MIN_SPEECH_MS` dibuang tanpa ditranskripsi. Ini mencegah halusinasi Whisper pada klip hening, seperti "Terima kasih.", yang bisa salah terbaca sebagai perintah atau jawaban gate.
   - Hening di awal dan akhir klip dipangkas, sehingga waktu transkripsi lebih pendek.
   - Pada mode tombol/SPASI (toggle), rekaman berhenti otomatis setelah pengguna bicara lalu diam selama `GESTRA_VAD_SILENCE_MS`. Hotkey global yang ditahan tetap berhenti saat tombol dilepas.
   - Ambang energi: `GESTRA_VAD_ENERGY_THRESHOLD` (RMS 0–1).
2. **Silero VAD** bawaan faster-whisper (`vad_filter=True`) sebagai filter kedua di dalam Whisper.

## Privasi

- Audio hanya ada sebagai array numpy di memori. `AudioRecorder.stop()` mengosongkan buffer, dan klip dibuang (`del`) setelah ditranskripsi. Tidak ada file audio yang ditulis (dibuktikan oleh `tests/unit/test_stt.py::test_audio_never_written_to_disk`).
- Klip WAV hanya dibuat di memori (`encode_wav`) dan hanya jika `GESTRA_SEND_AUDIO=true`. Setiap pengiriman dicatat di audit log tanpa isi audio, hanya jumlah byte.
- Saat safety gate menunggu, ucapan ditafsirkan **secara lokal** sebagai ya/batal dan tidak pernah diteruskan ke router atau Gemini.

## Konsekuensi

- (+) Berfungsi penuh di mode offline. Dependensinya sudah tercatat di `requirements.txt` (`faster-whisper`, `sounddevice`, `huggingface_hub` hanya untuk skrip unduhan).
- (−) Transkripsi memakai CPU sesaat setelah setiap perintah. Dampaknya ke CPU rata-rata dan ke latensi kursor selama transkripsi **belum diukur** dan harus dicatat di `docs/benchmarks.md` sebelum klaim apa pun.
- (−) Akurasi Bahasa Indonesia (target ≥ 90% pada 300 perintah) **belum diukur**.
- Jika pengukuran menunjukkan CPU atau latensi melewati target, opsi pertama adalah model `base` atau `compute_type=int8` dengan beam 1. Opsi berikutnya mengevaluasi ulang mlx-whisper dalam ADR baru.
