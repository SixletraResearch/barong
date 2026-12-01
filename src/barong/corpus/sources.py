"""Registri sumber korpus Barong. Satu-satunya tempat URL, lisensi, dan peran sumber dicatat;
`data/manifest.csv` dibangkitkan dari sini (`python -m barong.corpus.download --manifest-only`).

peran:
  latih      — masuk korpus pra-latih setelah pipeline
  eval       — terkunci untuk evaluasi; n-gram-nya dibuang dari data latih
  alat       — bukan teks (model LID dsb.)
  diblokir   — belum diambil; alasannya di `catatan` dan butuh keputusan pemilik
"""

from __future__ import annotations

from dataclasses import dataclass, field

WM = "https://dumps.wikimedia.org"
HF = "https://huggingface.co"


@dataclass
class Source:
    id: str
    nama: str
    bahasa: str
    skrip: str
    peran: str
    lisensi: str
    url_lisensi: str
    files: list[tuple[str, str]] = field(default_factory=list)  # (url, nama file lokal)
    catatan: str = ""


SOURCES: list[Source] = [
    # ---------------------------------------------------------------- Bali
    Source(
        "banwiki",
        "Wikipedia bahasa Bali (dump pages-articles)",
        "ban",
        "Latn+Bali",
        "latih",
        "CC BY-SA 4.0 + GFDL",
        "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
        [(f"{WM}/banwiki/latest/banwiki-latest-pages-articles.xml.bz2", "banwiki-pages-articles.xml.bz2")],
        "Atribusi + share-alike untuk redistribusi teks. Sebagian artikel adalah kontribusi BASAbali.",
    ),
    Source(
        "banwikisource",
        "Wikisource bahasa Bali (transkripsi lontar, aksara + Latin)",
        "ban(+kaw)",
        "Bali+Latn",
        "latih",
        "CC BY-SA 4.0 (transkripsi); naskah sumber umumnya domain publik",
        "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
        [
            (
                f"{WM}/banwikisource/latest/banwikisource-latest-pages-articles.xml.bz2",
                "banwikisource-pages-articles.xml.bz2",
            )
        ],
        "Sumber utama transkripsi lontar ber-teks (bukan hanya gambar). Berisi Kawi; ditandai per dokumen.",
    ),
    Source(
        "fineweb2_ban",
        "FineWeb-2 ban_Latn (Common Crawl, LID GlotLID)",
        "ban",
        "Latn",
        "latih",
        "ODC-By 1.0 (kompilasi) + Common Crawl Terms of Use",
        "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
        [
            (
                f"{HF}/datasets/HuggingFaceFW/fineweb-2/resolve/af9c133/data/ban_Latn/train/000_00000.parquet",
                "train-000.parquet",
            )
        ],
        "Teks web; hak cipta isi tetap milik situs asal. Disaring ulang dengan GlotLID di pipeline Barong.",
    ),
    Source(
        "madlad_ban",
        "MADLAD-400 ban (clean + noisy)",
        "ban",
        "Latn",
        "latih",
        "ODC-By 1.0 (kompilasi) + Common Crawl Terms of Use",
        "https://huggingface.co/datasets/allenai/MADLAD-400",
        [
            (
                f"{HF}/datasets/allenai/MADLAD-400/resolve/9d886a7/data/ban/ban_clean_0000.jsonl.gz",
                "ban_clean_0000.jsonl.gz",
            ),
            (
                f"{HF}/datasets/allenai/MADLAD-400/resolve/9d886a7/data/ban/ban_noisy_0000.jsonl.gz",
                "ban_noisy_0000.jsonl.gz",
            ),
        ],
        "Split noisy hanya dipakai setelah lolos GlotLID ketat.",
    ),
    Source(
        "glot500_ban",
        "Glot500-c ban_Latn",
        "ban",
        "Latn",
        "latih",
        "CC0 (kemasan) + lisensi per sumber asli",
        "https://github.com/cisnlp/Glot500#glot500-c",
        [(f"{HF}/datasets/cis-lmu/Glot500/resolve/f7b3e9d/ban_Latn/train/data-00000-of-00001.arrow", "train.arrow")],
        "Lisensi per baris mengikuti sumber aslinya; sumber yang tidak berlisensi jelas dibuang di pipeline.",
    ),
    Source(
        "basaibu",
        "BASAibu Wiki (basaibubali.org): kamus + Wikithon + ruang komunitas",
        "ban",
        "Latn+Bali",
        "latih",
        "belum diketahui; robots.txt: Content-Signal ai-train=no (reservasi hak, EU DSM Art. 4)",
        "https://basaibubali.org/robots.txt",
        [("https://basaibubali.org/w/api.php", "ns*.jsonl.gz (barong.corpus.scrape_basaibu)")],
        "Diambil lewat MediaWiki API atas instruksi pemilik (2026-11-23). Aksara kamus berfont Bali Simbar-B, "
        "dikonversi ke Unicode (barong.aksara.simbar). Ditandai `basaibu_ai_train_no` sampai ada izin BASAbali.",
    ),
    Source(
        "blogs_ban",
        "Blog & majalah berbahasa Bali (Suara Saking Bali + 17 blog; feed Blogger/WordPress)",
        "ban",
        "Latn",
        "latih",
        "hak cipta penulis masing-masing; tidak ada Content-Signal ai-train=no pada situs yang diambil",
        "data/raw/blogs/_sites.json",
        [("data/raw/blogs/_sites.json", "<domain>.jsonl.gz (barong.corpus.scrape_blogs)")],
        "Benih domain dari FineWeb-2 ban_Latn. Situs dengan ai-train=no (balitopnews.com, pustakaekspresi.com) "
        "tidak diambil. Disaring GlotLID di pipeline.",
    ),
    Source(
        "barong_data",
        "Koleksi pemilik (barong_data/: buku teks Udiana Sastra, kamus, cerpen, satua, diktat)",
        "ban",
        "Latn+Bali",
        "latih",
        "koleksi pemilik; lisensi per buku belum dicatat",
        "../barong_data",
        [],
        "PDF berfont Bali Simbar/Dwijendra dikonversi ke Unicode; PDF pindaian di-OCR (Tesseract ind, teks Latin saja). "
        "Termasuk 123+15 PDF majalah/jurnal/buku Suara Saking Bali, 1 DOCX, dan transkrip 32 set TTS (audio tidak dipakai; "
        "asal teks transkrip belum dicatat, perlu dipastikan bukan hasil generasi LLM, DECISIONS §2/§4).",
    ),
    Source(
        "bali_orti",
        "Bali Orti (suplemen berbahasa Bali, Bali Post)",
        "ban",
        "Latn",
        "diblokir",
        "Hak cipta Bali Post (pemilik memberi izin internal untuk mengumpulkan)",
        "https://www.balipost.com/copyright",
        [],
        "Tidak ada arsip teks daring: tidak ada kategori Bali Orti di WordPress balipost.com (dicek 2026-11-23), "
        "hanya 9 dokumen Bali Post di Common Crawl. Perlu PDF/e-paper/pindaian dari Bali Post; pipeline OCR siap.",
    ),
    Source(
        "basabali_wiki",
        "BASAbali Wiki lama (dictionary.basabali.org)",
        "ban",
        "Latn",
        "diblokir",
        "belum diketahui",
        "https://dictionary.basabali.org/",
        [],
        "Domain lama di balik tantangan Cloudflare; isinya kini di basaibubali.org (sumber `basaibu`).",
    ),
    # ---------------------------------------------------------------- Indonesia
    Source(
        "idwiki",
        "Wikipedia bahasa Indonesia",
        "ind",
        "Latn",
        "latih",
        "CC BY-SA 4.0 + GFDL",
        "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
        [(f"{WM}/idwiki/latest/idwiki-latest-pages-articles.xml.bz2", "idwiki-pages-articles.xml.bz2")],
        "Teks manusia berlisensi jelas. Artikel stub hasil bot ditandai (dedup MinHash).",
    ),
    Source(
        "idwikisource",
        "Wikisource bahasa Indonesia",
        "ind",
        "Latn",
        "latih",
        "CC BY-SA 4.0 / domain publik",
        "https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use",
        [
            (
                f"{WM}/idwikisource/latest/idwikisource-latest-pages-articles.xml.bz2",
                "idwikisource-pages-articles.xml.bz2",
            )
        ],
        "",
    ),
    # ---------------------------------------------------------------- evaluasi terkunci
    Source(
        "flores200",
        "FLORES-200 (ban_Latn, ind_Latn; dev + devtest)",
        "ban,ind",
        "Latn",
        "eval",
        "CC BY-SA 4.0",
        "https://github.com/facebookresearch/flores/blob/main/flores200/README.md",
        [("https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz", "flores200_dataset.tar.gz")],
        "Dikunci untuk evaluasi. n-gram dibuang dari data latih.",
    ),
    Source(
        "nusax_mt_test",
        "NusaX-MT test (balinese, indonesian)",
        "ban,ind",
        "Latn",
        "eval",
        "CC BY-SA 4.0",
        "https://github.com/IndoNLP/nusax",
        [("https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/mt/test.csv", "mt_test.csv")],
        "Dikunci untuk evaluasi.",
    ),
    Source(
        "nusax_senti_ban_test",
        "NusaX-senti balinese test",
        "ban",
        "Latn",
        "eval",
        "CC BY-SA 4.0",
        "https://github.com/IndoNLP/nusax",
        [
            (
                "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment/balinese/test.csv",
                "senti_ban_test.csv",
            )
        ],
        "Dikunci untuk evaluasi.",
    ),
    # ---------------------------------------------------------------- alat
    Source(
        "glotlid",
        "GlotLID v4 model fastText (model.bin = model_v4.bin)",
        "-",
        "-",
        "alat",
        "Apache-2.0",
        "https://huggingface.co/cis-lmu/glotlid",
        [(f"{HF}/cis-lmu/glotlid/resolve/e9592e0/model.bin", "model.bin")],
        "Dipakai untuk menyaring sumber web dan memeriksa sumber wiki.",
    ),
]

BY_ID = {s.id: s for s in SOURCES}
