# ADR 002 — LLM multi-provider (OpenRouter + Google AI Studio) dengan `urllib`

- **Status:** Diterima (Milestone 2)
- **Tanggal:** 2026-11-28
- **Terkait:** `agent/gemini_client.py`, `agent/tools.py`, `core/config.py`, CLAUDE.md §1–§2

## Konteks

Awalnya agent hanya memakai SDK `google-genai` ke Gemini. Proposal GESTRA meminta agent tidak terkunci pada satu penyedia AI. Pengembang juga memakai OpenRouter (`sk-or-...`) dengan model `google/gemini-2.5-flash`. Batasan yang berlaku:

- Tidak boleh ada koneksi atau client sama sekali saat `GESTRA_OFFLINE_MODE=true` (CLAUDE.md §1).
- Output tool call dari LLM tidak boleh bisa melewati Safety Gate (CLAUDE.md §3.1).
- Dependensi baru harus punya alasan kuat (CLAUDE.md §8).

## Keputusan

1. **Satu client, dua backend.** `GeminiClient.plan()` memegang semua aturan bersama: penjaga mode offline, audit `kirim_jaringan` sebelum request, retry dengan backoff (0,5 s → 1 s → …, hanya untuk 408/429/5xx dan galat jaringan), pencatatan error, dan pesan fallback. Bagian yang berbeda per provider hanya "kirim request, uraikan respons".
   - `google`: SDK `google-genai`, sudah ada sejak awal M2.
   - `openrouter`: `POST {OPENROUTER_BASE_URL}/chat/completions`, format `tools` OpenAI-compatible.
2. **OpenRouter memakai `urllib.request` dari pustaka standar**, tanpa `openai`, `httpx`, atau `requests`:
   - Request yang dibutuhkan hanya satu POST JSON dengan timeout. `urllib` sudah cukup.
   - `httpx`/`httpx2` hanya ikut terpasang sebagai dependensi transitif `google-genai`, dan versinya berganti (3.x memakai `httpx2`). Bergantung padanya akan rapuh.
   - SDK `openai` menambah dependensi besar beserta retry internalnya sendiri, yang akan tumpang tindih dengan retry dan audit kita.
   - Transport bisa diinjeksi (`transport=`), sehingga test berjalan tanpa jaringan.
3. **Deklarasi tool berasal dari satu sumber**, yaitu katalog executor. `agent/tools.py` mengubahnya ke format Gemini (`gemini_tools`) atau OpenAI (`openai_tools`). Provider tidak bisa mengubah kategori atau flag `risky`.
4. **Pemilihan provider** lewat `LLM_PROVIDER` = `openrouter` (default) / `google` / `auto`:
   - `auto` memilih berdasarkan awalan key: `AIza` → Google, selain itu OpenRouter.
   - Key `sk-or-` yang diletakkan di `GEMINI_API_KEY` dipindahkan otomatis ke `OPENROUTER_API_KEY`.
   - Nama model tanpa vendor diberi prefix `google/` untuk OpenRouter.
5. **Privasi:** hanya teks transkripsi yang dikirim. `GESTRA_SEND_AUDIO=true` diabaikan untuk OpenRouter (dicatat sebagai peringatan), sehingga audio hanya bisa terkirim ke provider `google` jika pengguna mengaktifkannya sendiri.
6. **Diagnosis:** setiap percobaan yang gagal dicatat sebagai `log.warning` dengan format `HTTP <status>: <pesan provider>`, dengan API key disamarkan. Pesan untuk pengguna menunjuk ke penyebabnya: key ditolak (401/403), kredit habis (402), atau model salah (400/404).

## Konsekuensi

- (+) Tidak ada dependensi baru (`requirements.txt` tidak berubah). Pindah penyedia cukup lewat `.env`.
- (+) Aturan offline, audit, dan gate berlaku sama untuk semua provider. Ini dibuktikan oleh test dengan socket diblokir dan test argumen tambahan seperti `"confirmed": true`, yang selalu ditolak executor.
- (−) Dengan OpenRouter, teks perintah melewati satu pihak perantara sebelum sampai ke penyedia model. Hal ini harus disebutkan di panel privasi UI (M3).
- (−) Backend `urllib` tidak mendukung streaming atau HTTP/2. Untuk respons function calling yang pendek, ini tidak menjadi masalah.
- Nama kelas `GeminiClient` dan variabel `GEMINI_MODEL` dipertahankan agar kompatibel ke belakang. Penggantian nama bisa dilakukan di ADR terpisah.
