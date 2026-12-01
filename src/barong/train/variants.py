"""Varian data untuk ablasi DECISIONS §14, bisa digabung dengan "+" (mis. "ctl+nokawi").

    ctl       token kontrol di awal dokumen (§3): <latin>/<aksara>, <alus>/<andap>, <kawi>; dokumen Indonesia <id>.
              Saat evaluasi prefiks yang sama diberikan sebagai konteks dan tidak ikut dinilai.
    nokawi    dokumen Bali bertanda Kawi dibuang dari data latih (§9).
    dwiskrip  augmentasi dwi-skrip (§4.4): tiap dokumen Bali Latin ditambah salinan aksara hasil
              `latin2bali` (mode leksikon). Dinilai pada held-out aksara ASLI.
    bali50    50% dokumen Bali unik (acak, seed tetap) → epoch Bali ±2× lebih banyak pada anggaran sama.
    bali25    25% dokumen Bali unik → ±4× epoch.
    dedup     buang baris templat: baris (≥20 karakter) yang muncul di ≥10 dokumen latih Bali dari sumber yang sama
              disisakan satu salinan saja (mis. catatan URL banwiki, pertanyaan komunitas BASAibu, biodata penulis
              majalah). Set evaluasi tidak diubah, supaya angka held-out tetap sebanding (DECISIONS §15, 2026-11-30).

Shard dibangun saat pertama dipakai: data/shards/<tokenizer>/<varian>/. Bagian yang tidak berubah
(shard Indonesia, set evaluasi) memakai symlink ke shard dasar.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from barong.train.data import CLEAN, EOS, EVAL_CAP_BYTES, EVAL_SETS, TOKS, build_shards

COMPONENTS = {"ctl", "nokawi", "dwiskrip", "bali50", "bali25", "dedup"}
TEMPLATE_MIN_DOCS = 10
TEMPLATE_MIN_CHARS = 20


def _norm_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def template_lines(docs, min_docs: int = TEMPLATE_MIN_DOCS) -> dict[str, set[str]]:
    """Baris (dinormalisasi) yang muncul di ≥ min_docs dokumen berbeda dari sumber yang sama. docs: (sumber, teks)."""
    from collections import Counter, defaultdict

    count: dict[str, Counter] = defaultdict(Counter)
    for src, text in docs:
        count[src].update({n for line in text.split("\n") if len(n := _norm_line(line)) >= TEMPLATE_MIN_CHARS})
    return {src: {line for line, n in c.items() if n >= min_docs} for src, c in count.items()}


def drop_templates(src: str, text: str, templates: dict[str, set[str]], seen: set[tuple[str, str]]) -> tuple[str, int]:
    """Hapus baris templat dari `text`, kecuali kemunculan pertamanya di seluruh korpus (`seen` diperbarui).
    Mengembalikan teks baru dan jumlah byte yang dibuang."""
    tset, keep, dropped = templates.get(src, set()), [], 0
    for line in text.split("\n"):
        n = _norm_line(line)
        if n in tset:
            if (src, n) in seen:
                dropped += len(line.encode()) + 1
                continue
            seen.add((src, n))
        keep.append(line)
    return "\n".join(keep), dropped


def control_tokens(doc: dict, lang: str) -> list[str]:
    if lang == "ind":
        return ["<id>"]
    t = doc.get("tags", {})
    heavy = t.get("n_bali", 0) >= 0.3 * max(1, t.get("n_bali", 0) + t.get("n_latin", 0))
    out = ["<aksara>" if heavy else "<latin>"]
    if not heavy and t.get("register") in ("alus", "andap"):
        out.append(f"<{t['register']}>")
    if t.get("kawi"):
        out.append("<kawi>")
    return out


def insert_after_eos(chunk: np.ndarray, tok_id: int) -> np.ndarray:
    """Sisipkan tok_id tepat setelah setiap </s> (awal dokumen berikutnya)."""
    return np.insert(chunk, np.flatnonzero(chunk == EOS) + 1, tok_id).astype(np.uint16)


def parse(variant: str) -> set[str]:
    comps = set(variant.split("+")) - {"base", ""}
    unknown = comps - COMPONENTS
    if unknown:
        raise ValueError(f"komponen varian tidak dikenal: {unknown}")
    if {"bali50", "bali25"} <= comps:
        raise ValueError("bali50 dan bali25 tidak bisa digabung")
    return comps


def _link(src: Path, dst: Path) -> None:
    if not dst.exists():
        os.symlink(os.path.relpath(src, dst.parent), dst)


def build_variant(tok_name: str, variant: str) -> Path:
    comps = parse(variant)
    base = build_shards(tok_name)
    if not comps:
        return base
    out = base / "+".join(sorted(comps))
    marker = out / "_done.json"
    if marker.exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOKS / tok_name / "tokenizer.json"))
    ctl = "ctl" in comps
    keep_frac = 0.5 if "bali50" in comps else (0.25 if "bali25" in comps else 1.0)
    lex = None
    if "dwiskrip" in comps:
        from barong.aksara.latin2bali import latin_to_bali_lex, load_lexicon

        lex = load_lexicon()
    stats = {"docs": 0, "tokens": 0, "dibuang_kawi": 0, "dibuang_subset": 0, "salinan_aksara": 0}
    rnd = random.Random(20261123)
    templates, seen = {}, set()
    if "dedup" in comps:
        with gzip.open(CLEAN / "ban" / "train.jsonl.gz", "rt") as fh:
            templates = template_lines(
                (d.get("source", "?"), unicodedata.normalize("NFC", d["text"])) for d in map(json.loads, fh)
            )
        stats |= {"baris_templat": sum(map(len, templates.values())), "byte_templat_dibuang": 0}

    def ids_of(text: str, prefix: list[str]) -> list[int]:
        pre = [tok.token_to_id(p) for p in prefix] if ctl else []
        return pre + tok.encode(text, add_special_tokens=False).ids + [EOS]

    with open(out / "ban_train.bin.part", "wb") as f, gzip.open(CLEAN / "ban" / "train.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            if rnd.random() >= keep_frac:
                stats["dibuang_subset"] += 1
                continue
            if "nokawi" in comps and d.get("tags", {}).get("kawi"):
                stats["dibuang_kawi"] += 1
                continue
            text = unicodedata.normalize("NFC", d["text"])
            if templates:
                text, dropped = drop_templates(d.get("source", "?"), text, templates, seen)
                stats["byte_templat_dibuang"] += dropped
            arr = np.asarray(ids_of(text, control_tokens(d, "ban")), dtype=np.uint16)
            f.write(arr.tobytes())
            stats["docs"] += 1
            stats["tokens"] += len(arr)
            if lex is not None and d.get("tags", {}).get("script") == "latin":
                aks, _ = latin_to_bali_lex(text, lex)
                d2 = {**d, "tags": {**d.get("tags", {}), "n_bali": len(aks), "n_latin": 0}}
                arr = np.asarray(ids_of(aks, control_tokens(d2, "ban")), dtype=np.uint16)
                f.write(arr.tobytes())
                stats["salinan_aksara"] += 1
                stats["tokens"] += len(arr)
    (out / "ban_train.bin.part").rename(out / "ban_train.bin")
    if ctl:  # sisipkan <id> di awal setiap dokumen Indonesia (setelah tiap </s>)
        id_tok = tok.token_to_id("<id>")
        src = np.memmap(base / "ind_train.bin", dtype=np.uint16, mode="r")
        with open(out / "ind_train.bin.part", "wb") as f:
            f.write(np.asarray([id_tok], dtype=np.uint16).tobytes())
            step = 64_000_000
            for i in range(0, len(src), step):
                f.write(insert_after_eos(np.asarray(src[i : i + step]), id_tok).tobytes())
        (out / "ind_train.bin.part").rename(out / "ind_train.bin")
        for name, (lang, split) in EVAL_SETS.items():  # set evaluasi dengan prefiks (triple)
            docs, total = [], 0
            with gzip.open(CLEAN / lang / f"{split}.jsonl.gz", "rt") as fh:
                for line in fh:
                    d = json.loads(line)
                    text = unicodedata.normalize("NFC", d["text"])
                    pre = [tok.token_to_id(p) for p in control_tokens(d, lang)]
                    ids = pre + tok.encode(text, add_special_tokens=False).ids
                    docs.append((torch.tensor(ids, dtype=torch.int32), len(text.encode()), len(pre)))
                    total += len(text.encode())
                    if total >= EVAL_CAP_BYTES:
                        break
            torch.save(docs, out / f"eval_{name}.pt")
    else:
        _link(base / "ind_train.bin", out / "ind_train.bin")
        for name in EVAL_SETS:
            _link(base / f"eval_{name}.pt", out / f"eval_{name}.pt")
    marker.write_text(json.dumps({"variant": variant, **stats}, indent=1))
    return out
