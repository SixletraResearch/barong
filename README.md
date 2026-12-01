# Barong

| | |
|---|---|
| 📄 Paper | [Barong Technical Report (PDF)](paper/barong_technical_report.pdf) |
| 🤗 Model | [huggingface.co/sixletra/barong](https://huggingface.co/sixletra/barong) |
| 💻 Kode | [github.com/SixletraResearch/barong](https://github.com/SixletraResearch/barong) |

Barong adalah model bahasa (LM) decoder-only untuk **bahasa Bali** yang dilatih dari nol. Arsitektur, kode model
(PyTorch murni), dan tokenizer-nya ditulis sendiri. Semua ablasi dan pelatihan berjalan di satu laptop
(RTX 3050 Ti 4 GB).

> **English summary.** Barong is a from-scratch decoder-only language model for Balinese, with its own architecture
> code and tokenizer, trained entirely on a laptop GPU. The current trial model has 50.6M parameters. A fine-tuned
> version translates Balinese ↔ Indonesian and runs in llama.cpp via GGUF. This repository holds the code: corpus
> pipeline, tokenizer, model, ablations, fine-tuning, evaluation, GGUF export, and a terminal chat app. Training data
> and model weights are not included. Code license: Apache-2.0.

**Status: model uji coba (25M–100M).** Repositori ini berisi kode untuk seluruh alur kerja. Data latih tidak
disertakan. Bobot model terjemahan beserta berkas GGUF Q8_0 ada di
[Hugging Face](https://huggingface.co/sixletra/barong).

## Hasil singkat

Model uji coba 50M (d512, 12 layer, 50,6M parameter, 300 juta token pralatih, ±3 jam GPU laptop):

- **Pralatih.** Bits per byte bahasa Bali (lebih rendah lebih baik). FLORES-200 devtest ban_Latn: Barong 1,74,
  Qwen3-0.6B-Base 2,99, Gemma3-1B-pt 2,62. NusaX-MT test Bali: 2,11 vs 2,99 / 2,76.
- **Terjemahan (fine-tuning).** chrF++ di FLORES-200 devtest kalimat 301–1012:

  | Arah | Barong 50M | Salin sumber | Qwen3-0.6B-Base 5-shot | Gemma3-1B-pt 5-shot |
  |---|---:|---:|---:|---:|
  | Bali → Indonesia | **32,4** | 31,7 | 27,3 | 31,0 |
  | Indonesia → Bali | 27,2 | **31,4** | 25,3 | 25,3 |

  *Salin sumber* (keluaran = kalimat sumber) adalah pembanding yang kuat karena bahasa Bali dan Indonesia berbagi banyak
  kata. Untuk Indonesia → Bali, Barong masih di bawahnya.
- **Perangkat.** GGUF Q8_0 berukuran 55 MB dan menghasilkan ±290–390 token/detik di CPU laptop (Ryzen 7 5800H).
- **Aksara Bali.** Dengan constrained decoding, ada 0 lingkaran putus-putus dan 0 glyph `.notdef` dalam 97.638
  karakter keluaran.

Qwen3 dan Gemma3 hanya dipakai sebagai pembanding evaluasi. Bobot, tokenizer, kode, dan keluarannya tidak pernah masuk
ke Barong (tidak ada distilasi atau data sintetis dari keduanya).

## Paper

[**Barong Technical Report: A Balinese Language Model Trained from Scratch under Data Scarcity**](paper/barong_technical_report.pdf)
(SixLetra Research, 2026; bahasa Inggris). Isinya:
- arsitektur, data, tokenizer, dan ablasi;
- empat putaran fine-tuning;
- protokol evaluasi, yaitu apa saja yang perlu dievaluasi untuk model bahasa dengan data sedikit;
- analisis bagaimana data yang sedikit membuat model mengarang isi (halusinasi).

Kalau memakai Barong dalam penelitian, silakan rujuk:

```bibtex
@techreport{sixletra2026barong,
  title       = {Barong Technical Report: A Balinese Language Model Trained from Scratch under Data Scarcity},
  author      = {{SixLetra Research}},
  institution = {SixLetra Research},
  year        = {2026},
  url         = {https://github.com/SixletraResearch/barong}
}
```

## Isi repositori

| Folder | Isi |
|---|---|
| `src/barong/corpus/` | Unduh, ekstraksi, penyaringan (GlotLID), dedup, dekontaminasi data uji, data card |
| `src/barong/aksara/` | Gugus aksara Bali, konverter Latin ↔ aksara berbasis aturan, konverter font Bali Simbar, constrained decoding |
| `src/barong/tokenizer/` | Pelatihan dan evaluasi tokenizer BPE/Unigram yang sadar gugus aksara |
| `src/barong/model/` | Model Barong (`core.py`, PyTorch murni) |
| `src/barong/train/` | Pipeline pralatih proxy, ablasi bertahap, uji ukuran, fine-tuning, back-translation |
| `src/barong/hf/` | Ekspor ke format transformers (`trust_remote_code`) dan GGUF (llama.cpp) |
| `src/barong/chat/` | Aplikasi obrolan di terminal (Textual) |
| `src/barong/phase0/` | Tabel pembanding Qwen3/Gemma3 dan provenance komponen |
| `eval/` | Evaluasi bpb, terjemahan, transliterasi, GGUF, orisinalitas kode, lembar penilaian penutur asli |
| `tests/` | Tes pytest |
| `configs/` | Config pembanding (Qwen3, Gemma3) untuk tabel Fase 0 |
| `data/manifest.csv` | Semua sumber data: URL, lisensi, peran, sha256, status |
| `paper/` | Technical report (PDF) |

## Instalasi

Python 3.12, dengan [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
```

PyTorch dengan CUDA (opsional; tanpa GPU semua perintah berjalan di CPU):

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu130
```

```bash
uv pip install -e .
```

## Pemakaian

### Obrolan di terminal

```bash
.venv/bin/python -m barong.chat --device gpu
```

Perintah `/models` memilih model di `exports/`. Mode yang tersedia: lanjut teks, terjemahan ban2id/id2ban, dan
transliterasi aksara/latin dengan konverter aturan. `--device` menerima `auto`, `cpu`, `cuda`, atau `gpu`. Ketik
`/bantuan` untuk perintah lain.

### Model terjemahan di transformers

Format prompt: `<s>` + `<latin>` (Bali) atau `<id>` (Indonesia) + kalimat + baris baru + token bahasa sasaran.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "sixletra/barong"  # atau folder lokal hasil ekspor, mis. exports/barong-uji-50m-p4a-s2
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).eval()

src, tgt = tok.convert_tokens_to_ids("<id>"), tok.convert_tokens_to_ids("<latin>")
ids = [tok.bos_token_id, src, *tok.encode("Saya pergi ke pasar.", add_special_tokens=False)]
ids += [tok.convert_tokens_to_ids("<0x0A>"), tgt]
x = torch.tensor([ids])
out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=64, do_sample=False,
                     no_repeat_ngram_size=4, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
print(tok.decode(out[0, len(ids):], skip_special_tokens=True).split("\n")[0])
```

Kode model memakai API konfigurasi transformers 5.

### GGUF untuk llama.cpp

```bash
.venv/bin/python -m barong.hf.to_gguf exports/barong-uji-50m-p4a-s2 --types f16 q8_0
```

```bash
.venv/bin/python -m barong.hf.to_gguf exports/barong-uji-50m-p4a-s2 --verify
```

llama.cpp belum mengenal arsitektur Barong. Karena komponennya sama, bobot dipetakan ke graf komputasi `qwen3` milik
llama.cpp. Hanya label grafnya yang dipinjam: bobot, tokenizer, dan kode tetap milik Barong.

## Alur kerja lengkap

Setiap modul punya `--help` dengan contoh perintah.

| Langkah | Perintah |
|---|---|
| Unduh sumber | `python -m barong.corpus.download` |
| Ekstraksi dan korpus bersih | `python -m barong.corpus.extract`, lalu `python -m barong.corpus.pipeline --lang ban` (dan `--lang ind`) |
| Tokenizer | `python -m barong.tokenizer.train`, lalu `python -m barong.tokenizer.evaluate` |
| Ablasi proxy | `python -m barong.train.ablate --plan`, lalu `--sweep lr-transfer` (bisa dihentikan dan dilanjutkan) |
| Uji ukuran dan model final | `python -m barong.train.sizes --run`, lalu `--final` |
| Fine-tuning | `python -m barong.train.finetune --base runs/final__50m__s1 --name NAMA --concat 4 --nusax-repeat 4 --bt BT.jsonl --pilih akhir` |
| Back-translation | `python -m barong.train.backtranslate EXPORT --n 12000` |
| Ekspor | `python -m barong.hf.export RUN EXPORT`, lalu `python -m barong.hf.to_gguf EXPORT` |
| Evaluasi | `eval/run_eval.py`, `eval/run_ft_eval.py`, `eval/ft_compare.py`, `eval/ft_confirm.py`, `eval/gguf_check.py` |

Aturan penting:
- FLORES-200 dan NusaX test dikunci di `data/eval_locked/` dan tidak pernah dipakai melatih. n-gram keduanya dibuang
  dari data latih.
- Keputusan arsitektur diambil dari ablasi dengan ≥2 seed. Selisih dibandingkan dengan noise antar-seed.
- Teks sakral (mantra, puja, teks khusus sulinggih/pemangku) dikecualikan dari data latih.

## Tes

```bash
.venv/bin/python -m pytest -q
```

Tes yang butuh tokenizer, data, atau model hasil pelatihan otomatis dilewati kalau berkasnya belum ada.

## Data

Data latih tidak disertakan karena lisensi tiap sumber berbeda. `data/manifest.csv` mencatat URL, lisensi, peran, dan
checksum setiap sumber, dan `data/README.md` menjelaskan susunan folder data. Sumber utamanya Wikipedia dan Wikisource
bahasa Bali dan Indonesia, Common Crawl (FineWeb-2, MADLAD-400), blog berbahasa Bali, BASAibu Wiki, dan koleksi buku
berbahasa Bali. Sebagian sumber punya batasan (misalnya `ai-train=no` di BASAibu), dan statusnya tercatat di manifest.

## Lisensi

Kode: Apache-2.0 (`LICENSE`). Copyright 2026 SixLetra Research.

Lisensi ini hanya berlaku untuk kode di repositori ini. Data latih tetap mengikuti lisensi sumbernya masing-masing.
