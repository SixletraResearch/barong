# Barong — panduan agen

Barong adalah LM decoder-only bahasa Bali (saat ini model uji coba 25M–100M, DECISIONS §5) yang dilatih dari nol dengan
arsitektur, kode, dan tokenizer sendiri. **`DECISIONS.md` adalah sumber kebenaran**;
prompt kerja lengkap ada di `PROMPT.md`. Tulis laporan dan dokumen dalam bahasa Indonesia.

## Perintah

- Venv: `uv venv --python 3.12 .venv && uv pip install -r requirements.txt`
  (driver NVIDIA terpasang; pakai PyTorch CUDA, lihat Fase 3).
- Fase 0: `.venv/bin/python -m barong.phase0.baselines` → `reports/baselines.md`.
- Fase 1: `.venv/bin/python -m barong.corpus.pipeline --help` → `reports/corpus.md`.
- Fase 2: `.venv/bin/python -m barong.tokenizer.train` lalu `-m barong.tokenizer.evaluate` → `reports/tokenizer.md`.
- Fase 3: `.venv/bin/python -m barong.train.ablate --plan` lalu `--sweep lr-transfer` (bisa dihentikan & dijalankan ulang; melanjutkan dari
  checkpoint) → `reports/ablations.md`. PyTorch CUDA: `uv pip install torch --index-url https://download.pytorch.org/whl/cu130`.
- Kendali ablasi: `scripts/ablasi.sh status|log|stop|start|awake` (stop menyimpan checkpoint; start melanjutkan
  dan menahan laptop agar tidak sleep selama ablasi berjalan).
- Penahan tidur tetap (permintaan pemilik 2026-12-01, selalu aktif): `scripts/tahan_tidur.sh on|off|status`
  (systemd-inhibit sleep + idle + tutup lid; hilang setelah reboot, jadi cek `status` di awal sesi).
- Obrolan TUI: `.venv/bin/python -m barong.chat [--model NAMA] [--device auto|cpu|cuda|gpu]` (Textual). `/models` memilih model di
  `exports/` (25M/50M/100M, dasar/tahap 2); mode lanjut/ban2id/id2ban/aksara/latin; `/bantuan` untuk perintah lain.
- Rilis: `scripts/siapkan_rilis.sh` → `release/barong-uji-50m-terjemah/` (lokal saja; model card ditulis tangan di
  sana; jangan unggah tanpa persetujuan pemilik, lihat DECISIONS §15 "Persiapan rilis").
- Penilaian penutur asli: `.venv/bin/python eval/human_sheet.py` → `reports/penilaian/` (kirim hanya `.xlsx`, bukan
  kuncinya); skor isian dengan `eval/human_score.py` (lihat `reports/penilaian/README.md`).
- Gaya kode: `ruff format` + `ruff check` (sama seperti `make style` di transformers).
- Tipe: `ty check src/` — skill `add-or-fix-type-checking` (diimpor dari transformers,
  lihat `.claude/skills/`) berlaku untuk perbaikan tipe.

## Aturan keputusan

- `[DIPUTUSKAN]` diikuti apa adanya. `[REKOMENDASI]` adalah default; kalau eksperimen
  menentangnya, laporkan ke pemilik dulu. `[EKSPERIMEN]` diputuskan dari tabel dengan
  ≥2 seed dan selisih dibandingkan noise antar-seed, lalu diisi di DECISIONS.md §14.
- Jangan pernah menyewa GPU atau membelanjakan uang. Siapkan skrip + estimasi jam,
  lalu minta persetujuan.
- Semua ablasi dan pelatihan final model uji coba di laptop (proxy ≤20–30M). H100 tidak disewa (§13, 2026-11-27).

## Aturan orisinalitas (wajib)

- Tidak memakai bobot, tokenizer, vocab, atau merge Qwen3/Gemma3.
- `modeling_barong.py` ditulis sendiri dalam PyTorch murni. `modeling_qwen3.py` /
  `modeling_gemma3.py` boleh dibaca untuk tabel perbandingan, **tidak boleh disalin**.
  Konsekuensinya, konvensi transformers tentang `# Copied from` dan `modular_*.py`
  (lihat bagian impor di bawah) **tidak berlaku** untuk kode Barong: Barong tidak
  mewarisi dari model mana pun di transformers.
- Tidak ada distilasi dan tidak ada data sintetis dari Qwen3/Gemma3. Keduanya hanya
  baseline evaluasi; outputnya tidak pernah masuk ke `data/`.
- Setiap komponen arsitektur tercatat di tabel provenance (`reports/baselines.md`).

## Data

- Lisensi setiap sumber dicatat di `data/manifest.csv` sebelum dipakai.
- FLORES-200 ban_Latn/ind_Latn dan NusaX-ban test terkunci di `data/eval_locked/`;
  overlap n-gram-nya dibuang dari data latih. Jangan pernah memakainya untuk melatih.
- Kebijakan teks sakral: DECISIONS.md §10. Dokumen yang dikecualikan dicatat di
  `data/review/sacred_excluded.jsonl` untuk ditinjau pemilik.
- Unduhan mentah ada di `data/raw/` (tidak di-commit); hasil olahan di `data/clean/`.

## Konvensi yang diimpor dari transformers

Skill transformers di-link lewat `.ai/skills/` → `.claude/skills/` dan `.agents/skills/`
(meniru `make claude` / `make codex` di repo transformers). `AGENTS.md` transformers
diimpor di `CLAUDE.md`. Yang relevan untuk Barong hanya: format/lint dengan ruff,
pemeriksaan tipe dengan `ty`, dan disiplin bukti (klaim performa butuh angka
sebelum/sesudah pada beban realistis, dengan hardware disebut). Aturan PR/issue
transformers hanya berlaku kalau suatu saat mengirim patch ke repo transformers.
