"""Kunci set evaluasi dan buang overlap n-gram-nya dari data latih.

Set terkunci (ditulis ke data/eval_locked/, read-only, dengan sha256):
  FLORES-200 ban_Latn + ind_Latn (dev, devtest); NusaX-MT test (balinese, indonesian);
  NusaX-senti balinese test.

Aturan buang (Brown et al. 2020 memakai 13-gram; kalimat FLORES rata-rata ~20 kata, jadi
Barong memakai 8-gram kata yang lebih ketat): baris latih yang memuat ≥1 8-gram kata dari
set evaluasi, atau yang sama persis dengan kalimat evaluasi pendek (<8 kata), dibuang.
Dokumen yang kehilangan >50% karakternya dibuang utuh.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
LOCKED = ROOT / "data" / "eval_locked"
N = 8
_W = re.compile(r"\w+")


def _norm_words(s: str) -> list[str]:
    return _W.findall(s.lower())


def _grams(words: list[str]) -> set[int]:
    # hash() 64-bit bawaan Python: konsisten dalam satu proses (set evaluasi dan data latih di-hash di proses
    # yang sama). CRC32 32-bit sebelumnya menghasilkan tabrakan palsu (~1 per 40 ribu 8-gram pada 100 ribu
    # 8-gram evaluasi).
    return {hash(" ".join(words[i : i + N])) for i in range(len(words) - N + 1)}


def load_eval_sets() -> dict[str, list[str]]:
    fl = RAW / "flores200" / "x" / "flores200_dataset"
    sets: dict[str, list[str]] = {}
    for lang in ("ban_Latn", "ind_Latn"):
        for split in ("dev", "devtest"):
            sets[f"flores200.{lang}.{split}"] = (fl / split / f"{lang}.{split}").read_text().splitlines()
    with (RAW / "nusax_mt_test" / "mt_test.csv").open() as f:
        rows = list(csv.DictReader(f))
    sets["nusax_mt.test.balinese"] = [r["balinese"] for r in rows]
    sets["nusax_mt.test.indonesian"] = [r["indonesian"] for r in rows]
    with (RAW / "nusax_senti_ban_test" / "senti_ban_test.csv").open() as f:
        sets["nusax_senti.ban.test"] = [r["text"] for r in csv.DictReader(f)]
    return sets


def lock(sets: dict[str, list[str]]) -> dict[str, dict]:
    LOCKED.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, lines in sets.items():
        p = LOCKED / f"{name}.txt"
        if p.exists():
            os.chmod(p, stat.S_IWUSR | stat.S_IRUSR)
        p.write_text("\n".join(lines) + "\n")
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        info[name] = {"lines": len(lines), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (LOCKED / "LOCKED.json").write_text(json.dumps(info, indent=1))
    (LOCKED / "README.md").write_text(
        "# Set evaluasi terkunci\n\nJANGAN dipakai untuk melatih, menyetel tokenizer, atau memilih data.\n"
        "Dibangkitkan oleh `barong.corpus.decontam`; overlap 8-gram kata dibuang dari data latih.\n"
        "Checksum: `LOCKED.json`.\n"
    )
    return info


class Decontaminator:
    def __init__(self, sets: dict[str, list[str]]):
        self.grams: set[int] = set()
        self.short: set[str] = set()
        for lines in sets.values():
            for s in lines:
                w = _norm_words(s)
                if len(w) >= N:
                    self.grams |= _grams(w)
                elif w:
                    self.short.add(" ".join(w))

    def clean(self, text: str) -> tuple[str, int]:
        """Mengembalikan (teks tanpa baris terkontaminasi, jumlah baris dibuang)."""
        kept, dropped = [], 0
        for line in text.split("\n"):
            w = _norm_words(line)
            hit = (len(w) >= N and not self.grams.isdisjoint(_grams(w))) or (
                0 < len(w) < N and " ".join(w) in self.short
            )
            if hit:
                dropped += 1
            else:
                kept.append(line)
        return "\n".join(kept), dropped
