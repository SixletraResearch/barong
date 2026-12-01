"""Evaluasi intrinsik kandidat tokenizer + pembanding Qwen3/Gemma3 → reports/tokenizer.md.

    .venv/bin/python -m barong.tokenizer.evaluate

Hanya split held-out Barong yang dipakai (bukan FLORES/NusaX yang terkunci). Pemenang TIDAK dipilih di sini:
DECISIONS §3/§14 memutuskannya dari bpb model proxy (Fase 3). Metrik di sini menyaring dan menjelaskan.
"""

from __future__ import annotations

import gzip
import json
import time
import unicodedata
from pathlib import Path

from tokenizers import Tokenizer

from barong.aksara import translit
from barong.aksara.cluster import bali_cluster_spans, is_bali
from barong.aksara.latin2bali import latin_to_bali, latin_to_bali_lex, load_lexicon, loose

ROOT = Path(__file__).resolve().parents[3]
CLEAN = ROOT / "data" / "clean"
TOKS = ROOT / "data" / "tokenizers"
BASE = ROOT / "data" / "raw" / "baseline_tokenizers"
REPORT = ROOT / "reports" / "tokenizer.md"
DATA = ROOT / "reports" / "data" / "tokenizer_eval.json"
SETS = {
    "Bali Latin": ("ban", "heldout_latin", 1_500_000),
    "Bali aksara": ("ban", "heldout_aksara", 1_500_000),
    "Indonesia": ("ind", "heldout", 1_500_000),
}
CANDIDATES = [f"{k}-{s}k" for k in ("bpe", "unigram") for s in (16, 32, 48, 64)]


def load_set(lang: str, split: str, cap: int) -> list[str]:
    docs, n = [], 0
    with gzip.open(CLEAN / lang / f"{split}.jsonl.gz", "rt") as fh:
        for line in fh:
            t = unicodedata.normalize("NFC", json.loads(line)["text"])[:20000]
            docs.append(t)
            n += len(t.encode())
            if n >= cap:
                break
    return docs


def measure(tok: Tokenizer, docs: list[str]) -> dict:
    encs = tok.encode_batch(docs, add_special_tokens=False)
    n_tok = n_bytes = n_words = n_clu = n_split = n_frag_chars = n_chars = n_bali = rt_ok = 0
    for d, e in zip(docs, encs):
        n_tok += len(e.ids)
        n_bytes += len(d.encode())
        n_words += len(d.split())
        n_chars += len(d)
        n_bali += sum(is_bali(c) for c in d)
        spans = [o for o in e.offsets if o[1] > o[0]]
        bounds, inner = set(), set()
        for i in range(1, len(spans)):
            (inner if spans[i][0] == spans[i - 1][0] else bounds).add(spans[i][0])
        n_frag_chars += len(inner)
        for a, b in bali_cluster_spans(d):
            n_clu += 1
            n_split += any(a < p < b for p in bounds) or any(a <= p < b for p in inner)
        rt_ok += tok.decode(e.ids, skip_special_tokens=False).strip() == d.strip()
    return {
        "tokens": n_tok,
        "bytes_per_token": n_bytes / n_tok,
        "chars_per_token": n_chars / n_tok,
        "fertility": n_tok / max(1, n_words),
        "cluster_split_pct": 100 * n_split / max(1, n_clu),
        "clusters": n_clu,
        "fragmented_char_pct": 100 * n_frag_chars / max(1, n_chars),
        "roundtrip_pct": 100 * rt_ok / len(docs),
        "bali_chars": n_bali,
    }


def converter_eval() -> dict:
    lex_path = ROOT / "data" / "lexicon" / "basaibu_dictionary.jsonl.gz"
    gold = []
    with gzip.open(lex_path, "rt") as fh:
        for line in fh:
            e = json.loads(line)
            if e.get("aksara") and e.get("aksara_roundtrip_ok"):
                gold.append((e["word"].lower(), e["aksara"].replace(" ", "")))
    ex = lo = rt = 0
    for w, g in gold:
        o = latin_to_bali(w, keep_spaces=False)
        ex += o == g
        lo += loose(o) == loose(g)
        rt += translit.compare_key(translit.to_latin(o)) == translit.compare_key(w)
    lex = load_lexicon()
    cov = [latin_to_bali_lex(d[:3000], lex)[1] for d in load_set("ban", "heldout_latin", 1_000_000)]
    return {
        "pairs": len(gold),
        "exact_pct": 100 * ex / len(gold),
        "loose_pct": 100 * lo / len(gold),
        "roundtrip_pct": 100 * rt / len(gold),
        "lexicon_entries": len(lex),
        "lexicon_coverage_pct": 100 * sum(cov) / len(cov),
    }


def main() -> None:
    sets = {k: load_set(*v) for k, v in SETS.items()}
    toks: dict[str, Tokenizer] = {}
    for name in CANDIDATES:
        p = TOKS / name / "tokenizer.json"
        if p.exists():
            toks[name] = Tokenizer.from_file(str(p))
    for name in ("qwen3", "gemma3"):
        toks[f"{name} (pembanding)"] = Tokenizer.from_file(str(BASE / name / "tokenizer.json"))
    results: dict = {}
    for name, tok in toks.items():
        t0 = time.time()
        results[name] = {"vocab": tok.get_vocab_size(), **{k: measure(tok, docs) for k, docs in sets.items()}}
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
    conv = converter_eval()
    meta = json.loads((TOKS / "_train_meta.json").read_text()) if (TOKS / "_train_meta.json").exists() else {}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps({"tokenizers": results, "converter": conv, "train_meta": meta}, indent=1))
    tail = ROOT / "reports" / "tokenizer_tail.md"
    REPORT.write_text(render(results, conv, meta) + ("\n" + tail.read_text() if tail.exists() else ""))
    print(f"ditulis: {REPORT}")


def render(res: dict, conv: dict, meta: dict) -> str:
    L: list[str] = []
    w = L.append
    w("# Fase 2 — Tokenizer Barong\n")
    w(
        "Dibangkitkan oleh `python -m barong.tokenizer.evaluate`. Pelatihan: `python -m barong.tokenizer.train`. "
        "Pemenang **tidak** dipilih di sini; DECISIONS §3/§14 memutuskannya dari bpb model proxy (Fase 3).\n"
    )
    w("## 1. Desain kandidat\n")
    w(
        "- **BPE vs Unigram × 16k/32k/48k/64k**, normalisasi NFC, pre-tokenisasi Metaspace (gaya SentencePiece), "
        "**byte-fallback** (256 token `<0xXX>`, tidak ada `<unk>` dalam praktik), token khusus §3: "
        "`<pad> <s> </s> <unk> <latin> <aksara> <alus> <andap> <kawi> <id>`."
    )
    w("- Korpus latih tokenizer: split train Bali (136 MB) + sampel Indonesia (68 MB, rasio byte 2:1).")
    w(
        "- **Sadar-gugus**: gugus aksara multi-code-point paling sering (≈22% anggaran vocab) dijadikan inventaris. "
        "Korpus dipetakan (gugus → satu simbol PUA) sehingga merge/piece lintas gugus hanya menggabungkan gugus utuh, "
        "lalu dipetakan balik. BPE: rantai merge tiap gugus disusun dengan mensimulasikan encoding (sub-gugus yang "
        "lebih sering, mis. ᬭᬶ di dalam ᬤ᭄ᬭᬶ, dipakai dulu) dan ditaruh paling awal → gugus inventaris dijamin utuh. "
        "Unigram: piece yang diawali tanda kombinasi dibuang. Hasilnya tetap `tokenizer.json` standar "
        "(BPE/Unigram + byte-fallback) yang bisa dikonversi ke GGUF.\n"
    )
    w("| Kandidat | Vocab | Inventaris gugus | Cakupan kemunculan gugus (train) |\n|---|---:|---:|---:|")
    for n in CANDIDATES:
        if n in meta:
            m = meta[n]
            w(f"| {n} | {m['vocab_size']:,} | {m['cluster_inventory']:,} | {100 * m['cluster_coverage']:.2f}% |")
    for setname in SETS:
        w(f"\n## 2. Held-out {setname}\n")
        w(
            "| Tokenizer | Vocab | Byte/token ↑ | Fertility (token/kata) ↓ | Gugus aksara terpotong ↓ | "
            "Karakter terfragmentasi ↓ | Round-trip |\n|---|---:|---:|---:|---:|---:|---:|"
        )
        for n, r in res.items():
            m = r[setname]
            clu = f"{m['cluster_split_pct']:.2f}%" if m["clusters"] else "—"
            w(
                f"| {n} | {r['vocab']:,} | {m['bytes_per_token']:.2f} | {m['fertility']:.2f} | {clu} | "
                f"{m['fragmented_char_pct']:.2f}% | {m['roundtrip_pct']:.0f}% |"
            )
    w(
        "\nByte/token lebih tinggi = kompresi lebih baik (urutan lebih pendek untuk teks yang sama). *Karakter "
        "terfragmentasi* = karakter yang dipecah ke beberapa token (byte-level/byte-fallback). Gugus terpotong "
        "pada kandidat Barong hampir seluruhnya gugus langka di luar inventaris, sebagian besar salah ketik "
        "(mis. dua sandangan vokal sekaligus); gugus inventaris tidak pernah terpotong. Round-trip = "
        "decode(encode(x)) sama persis dengan x (NFC).\n"
    )
    w("## 3. Konverter Latin → aksara (`src/barong/aksara/latin2bali.py`)\n")
    w(
        f"Dinilai terhadap {conv['pairs']:,} pasangan kata BASAibu yang aksaranya lolos round-trip "
        "(`reports/aksara_converter.md`).\n"
    )
    w("| Metrik | Nilai |\n|---|---:|")
    w(f"| Sama persis dengan ejaan aksara kamus | {conv['exact_pct']:.1f}% |")
    w(f"| Sama setelah mengabaikan murda, vokal panjang, akara/ha awal | {conv['loose_pct']:.1f}% |")
    w(f"| Round-trip Latin → aksara → Latin | {conv['roundtrip_pct']:.1f}% |")
    w(f"| Mode leksikon: entri kata tunggal | {conv['lexicon_entries']:,} |")
    w(f"| Mode leksikon: porsi kata held-out Bali Latin yang ada di leksikon | {conv['lexicon_coverage_pct']:.1f}% |")
    w(
        "\nSelisih persis vs longgar adalah *pasang aksara* yang tidak tertulis di ejaan Latin (aksara murda, "
        "vokal panjang, sa saga/sapa). Galat longgar yang tersisa terutama pepet vs taling: ejaan Latin kamus menulis "
        'keduanya "e". Mode leksikon memakai ejaan kamus untuk kata yang dikenal dan aturan untuk sisanya. Konverter '
        "ini membuka dua baris §14: *Aksara: Unicode native vs Latin + konverter saat output* dan *Augmentasi "
        "dwi-skrip*. Augmentasi tetap [EKSPERIMEN] karena konverter bisa mengajarkan ejaan aksara yang salah.\n"
    )
    return "\n".join(L)


if __name__ == "__main__":
    main()
