# data/

| Folder | Isi | Dibangkitkan oleh |
|---|---|---|
| `manifest.csv` | Semua sumber: URL, lisensi, peran, sha256, status | `python -m barong.corpus.download --manifest-only` |
| `raw/<id>/` | Unduhan mentah (+ `_fetch.json`: url, ukuran, sha256, Last-Modified) | `python -m barong.corpus.download` |
| `interim/<id>.jsonl.gz` | Teks hasil ekstraksi, belum disaring | `python -m barong.corpus.extract` |
| `clean/ban/{train,heldout_latin,heldout_aksara}.jsonl.gz` | Korpus Bali final + penanda | `python -m barong.corpus.pipeline --lang ban` |
| `clean/ind/{train,heldout}.jsonl.gz` | Korpus Indonesia final | `python -m barong.corpus.pipeline --lang ind` |
| `eval_locked/` | FLORES-200 + NusaX test, read-only, checksum di `LOCKED.json` | otomatis oleh pipeline |
| `review/` | Daftar untuk ditinjau pemilik: teks sakral yang dikecualikan, sampel register/Kawi, sampel LID & dedup | otomatis oleh pipeline |
| `tokenizer_provisional/` | BPE 32k SEMENTARA, hanya untuk menghitung token di data card | `python -m barong.corpus.datacard` |

Setiap dokumen di `clean/` punya `tags` (script, register, kawi, usada, legacy_font, mantra_density, …),
`lid` (profil GlotLID per baris), `flags` (domain berlisensi belum jelas), dan `meta` (url, kategori, naskah).
Dokumen dengan `flags` bisa dibuang tanpa menjalankan ulang pipeline.
