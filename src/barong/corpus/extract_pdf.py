"""Ekstraksi koleksi pemilik (barong_data/: PDF, PPTX, DOCX, transkrip TTS .tsv) → data/interim/barong_data.jsonl.gz.

    .venv/bin/python -m barong.corpus.extract_pdf

- Span berfont Bali Simbar (Bali-Simbar-B, BaliSimbarDJ*) dikonversi ke Unicode aksara Bali
  (`barong.aksara.simbar`). PDF yang nama fontnya tersamar (font10, CIDFont+F2) dideteksi dari isi
  span (`looks_like_simbar`).
- Span berfont AksaraBali sudah Unicode → dipakai apa adanya.
- PDF hasil pindai tanpa lapisan teks di-OCR dengan Tesseract (model `ind`, hanya teks Latin; aksara
  pada halaman pindai belum bisa di-OCR).
- Satu dokumen per halaman, supaya LID di pipeline bisa membuang halaman berbahasa Indonesia.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import pymupdf

from barong.aksara import simbar

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT.parent / "dataset" / "barong_data"  # dipindah pemilik dari ../barong_data pada 2026-11-24
OUT = ROOT / "data" / "interim" / "barong_data.jsonl.gz"
TESSDATA = ROOT / "data" / "raw" / "tessdata"
_SIMBAR_FONT = re.compile(r"simbar", re.I)
_UNICODE_BALI_FONT = re.compile(r"aksarabali|noto.*balinese|vimala", re.I)


def page_text(page, stats: Counter) -> str:
    lines_out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            parts = []
            for span in line["spans"]:
                t = span["text"]
                if not t.strip():
                    parts.append(t)
                    continue
                font = re.sub(r"^[A-Z]{6}\+", "", span["font"])
                if _SIMBAR_FONT.search(font) or (not _UNICODE_BALI_FONT.search(font) and simbar.looks_like_simbar(t)):
                    uni, unk = simbar.convert(t)
                    stats["span_simbar"] += 1
                    stats["kode_simbar"] += len(t.replace(" ", ""))
                    stats["kode_tak_dikenal"] += unk
                    parts.append(uni)
                else:
                    stats["span_latin"] += 1
                    parts.append(t)
            lines_out.append("".join(parts).strip())
    return "\n".join(ln for ln in lines_out if ln)


OCR_CACHE = ROOT / "data" / "interim" / "_ocr_cache"


def ocr_page(page) -> str:
    key = OCR_CACHE / f"{hashlib.md5(page.parent.name.encode()).hexdigest()[:12]}_{page.number}.txt"
    if key.exists():
        return key.read_text()
    with tempfile.TemporaryDirectory() as td:
        img = os.path.join(td, "p.png")
        page.get_pixmap(dpi=300).save(img)
        env = {**os.environ, "TESSDATA_PREFIX": str(TESSDATA)}
        r = subprocess.run(["tesseract", img, "-", "-l", "ind", "--psm", "4"], capture_output=True, text=True, env=env)
        OCR_CACHE.mkdir(parents=True, exist_ok=True)
        key.write_text(r.stdout)
        return r.stdout


def extract_pptx(path: Path) -> list[str]:
    slides = []
    with zipfile.ZipFile(path) as z:
        names = sorted(
            (n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)),
            key=lambda n: int(re.findall(r"\d+", n)[-1]),
        )
        for n in names:
            xml = z.read(n).decode("utf-8", "replace")
            slides.append("\n".join(re.findall(r"<a:t>([^<]*)</a:t>", xml)))
    return slides


def extract_docx(path: Path, paras_per_page: int = 40) -> list[str]:
    """Paragraf <w:p> dari word/document.xml, dikelompokkan per ~40 paragraf ("halaman" semu)."""
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    paras = ["".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", p)) for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)]
    paras = [p for p in paras if p.strip()]
    return ["\n".join(paras[i : i + paras_per_page]) for i in range(0, len(paras), paras_per_page)]


def extract_tts_tsv(path: Path) -> str:
    """Transkrip TTS (mapping.tsv: audio_filename, sentence); urutan kalimat dipertahankan, audio diabaikan."""
    import csv

    with path.open(newline="", encoding="utf-8") as f:
        return "\n".join(r["sentence"].strip() for r in csv.DictReader(f, delimiter="\t") if r.get("sentence"))


def main() -> None:
    stats: Counter = Counter()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    per_file = {}
    with gzip.open(OUT, "wt", encoding="utf-8") as out:
        for path in sorted(SRC.rglob("*")):
            if path.suffix.lower() not in (".pdf", ".pptx", ".docx", ".tsv"):
                continue
            rel = str(path.relative_to(SRC))
            pages: list[tuple[int, str, str]] = []
            if path.suffix.lower() == ".pptx":
                pages = [(i, t, "pptx") for i, t in enumerate(extract_pptx(path), 1)]
            elif path.suffix.lower() == ".docx":
                pages = [(i, t, "docx") for i, t in enumerate(extract_docx(path), 1)]
            elif path.suffix.lower() == ".tsv":
                pages = [(1, extract_tts_tsv(path), "tts_transkrip")]
            else:
                doc = pymupdf.open(path)
                # sampel merata (bukan hanya halaman awal, yang sering berupa sampul bergambar)
                sample = sorted({int(k * (len(doc) - 1) / 9) for k in range(10)}) if len(doc) > 1 else [0]
                has_text = sum(len(doc[i].get_text().strip()) > 100 for i in sample) >= max(1, len(sample) // 3)
                for i, page in enumerate(doc, 1):
                    if has_text:
                        pages.append((i, page_text(page, stats), "teks"))
                    else:
                        pages.append((i, ocr_page(page), "ocr"))
                        stats["halaman_ocr"] += 1
            n = 0
            for i, text, how in pages:
                if len(text.strip()) < 50:
                    continue
                out.write(
                    json.dumps(
                        {
                            "id": f"barong_data:{rel}:{i}",
                            "source": "barong_data",
                            "title": path.stem,
                            "text": text,
                            "meta": {"file": rel, "page": i, "work": rel, "method": how},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n += 1
            per_file[rel] = n
            print(f"{rel}: {n} halaman", flush=True)
    stats_p = ROOT / "data" / "interim" / "_barong_data_stats.json"
    stats_p.write_text(json.dumps({"per_file": per_file, **stats}, indent=1, ensure_ascii=False))
    print(dict(stats))


if __name__ == "__main__":
    main()
