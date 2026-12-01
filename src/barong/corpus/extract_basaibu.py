"""BASAibu Wiki mentah (data/raw/basaibu/ns*.jsonl.gz) → korpus + leksikon.

    .venv/bin/python -m barong.corpus.extract_basaibu

Keluaran:
- data/interim/basaibu.jsonl.gz: dokumen teks (satu per halaman konten; contoh kalimat kamus digabung
  per 50 entri). Hanya field berbahasa Bali (`... ban`, `ban`) dan field teks tanpa label bahasa
  (disaring GlotLID di pipeline); field `id`/`en` dan metadata dilewati.
- data/lexicon/basaibu_dictionary.jsonl.gz: entri kamus terstruktur (andap, kasar, mider, alus
  sor/madya/mider/singgih, dialek, terjemahan, definisi, contoh) + aksara yang dikonversi dari
  Bali Simbar ke Unicode, dengan status validasi round-trip.
"""

from __future__ import annotations

import gzip
import json
import re
import zlib
from collections import Counter
from pathlib import Path

import mwparserfromhell as mw

from barong.aksara import simbar, translit

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "basaibu"
OUT = ROOT / "data" / "interim" / "basaibu.jsonl.gz"
LEX = ROOT / "data" / "lexicon" / "basaibu_dictionary.jsonl.gz"
SKIP_PARAM = re.compile(
    r"photo|image|video|instagram|tiktok|link|website|^year$|regency|author|^time$|location|^ref|kategori|topic|"
    r"affiliation|school|sponsor|gender|^age$|winner|jury|isbn|publisher|where to buy|illustrator|contributor|"
    r"related|competition|^title$|full name|pen name|audio|media|^wikithon$|record|category|date|page title",
    re.I,
)
LANG_SUFFIX = re.compile(r"(?:^|\s)(ban|id|en)$", re.I)
WORD_FIELDS = [
    "andap",
    "kasar",
    "mider",
    "halus",
    "alus sor",
    "alus madya",
    "alus mider",
    "alus singgih",
    "aga",
    "dataran",
    "northern",
    "root",
    "is root",
    "synonyms",
    "antonyms",
    "related words",
    "english translations",
    "indonesian translations",
    "origin",
    "part of speech",
]


def rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        try:
            for line in f:
                yield json.loads(line)
        except (EOFError, zlib.error, json.JSONDecodeError):
            return


def plain(v) -> str:
    s = mw.parse(str(v)).strip_code(normalize=True, collapse=True)
    s = s.replace("​", "").strip()
    return "" if s in ("-", "—") else s


def aksara_unicode(raw: str) -> tuple[str, str]:
    """(teks Unicode, metode): 'unicode' kalau sudah Unicode, 'simbar' kalau dikonversi, 'latin'/'kosong'."""
    raw = raw.strip()
    if not raw:
        return "", "kosong"
    if any("ᬀ" <= c <= "᭿" for c in raw):
        return raw, "unicode"
    if re.fullmatch(r"[A-Za-z\- ']+", raw) and sum(c in "aiueo" for c in raw.lower()) > 0.3 * len(
        raw.replace(" ", "")
    ):
        return "", "latin"
    return simbar.convert(raw)[0], "simbar"


def parse_word(t) -> dict:
    f = {str(p.name).strip(): p.value for p in t.params}
    entry = {k: plain(f[k]) for k in WORD_FIELDS if k in f and plain(f[k])}
    raw_aksara = plain(f.get("balinese word", ""))
    uni, how = aksara_unicode(raw_aksara)
    entry.update({"aksara_raw": raw_aksara, "aksara": uni, "aksara_method": how})
    defs, exs = [], []
    for sub in mw.parse(str(f.get("definitions", ""))).filter_templates():
        sp = {str(p.name).strip(): plain(p.value) for p in sub.params}
        if sp.get("definition"):
            defs.append(
                {"lang": sp.get("language", ""), "text": sp["definition"], "pos": sp.get("part of speech", "")}
            )
    for sub in mw.parse(str(f.get("examples", ""))).filter_templates():
        sp = {str(p.name).strip(): plain(p.value) for p in sub.params}
        if any(sp.get(k) for k in ("ban", "en", "id")):
            exs.append({k: sp.get(k, "") for k in ("ban", "en", "id")})
    entry["definitions"], entry["examples"] = defs, exs
    return entry


def roundtrip_ok(title: str, entry: dict) -> bool | None:
    if not entry.get("aksara"):
        return None
    got = translit.compare_key(translit.to_latin(entry["aksara"]))
    cands = [title, entry.get("andap", ""), entry.get("root", "")]
    return got in {translit.compare_key(c.split(";")[0]) for c in cands if c}


def page_texts(wikitext: str) -> list[str]:
    texts = []
    for t in mw.parse(wikitext).filter_templates(recursive=False):
        for p in t.params:
            name = str(p.name).strip()
            m = LANG_SUFFIX.search(name)
            lang = m.group(1).lower() if m else None
            if lang in ("id", "en") or (lang is None and SKIP_PARAM.search(name)):
                continue
            v = plain(p.value)
            # baris berfont Bali Simbar di dalam teks komunitas → Unicode
            v = "\n".join(simbar.convert(ln)[0] if simbar.looks_like_simbar(ln) else ln for ln in v.split("\n"))
            if len(v) >= 40 or (lang == "ban" and len(v) >= 10):
                texts.append(v)
    return texts


def main() -> None:
    stats: Counter = Counter()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    LEX.parent.mkdir(parents=True, exist_ok=True)
    example_buf: list[str] = []
    with gzip.open(OUT, "wt", encoding="utf-8") as out, gzip.open(LEX, "wt", encoding="utf-8") as lex:

        def flush_examples(final: bool = False):
            while len(example_buf) >= 50 or (final and example_buf):
                chunk, example_buf[:] = example_buf[:50], example_buf[50:]
                out.write(
                    json.dumps(
                        {
                            "id": f"basaibu:contoh:{stats['dok_contoh']}",
                            "source": "basaibu",
                            "title": "contoh kalimat kamus",
                            "text": "\n".join(chunk),
                            "meta": {"kind": "contoh_kamus", "url": "https://basaibubali.org/"},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                stats["dok_contoh"] += 1

        for path in sorted(RAW.glob("ns*.jsonl.gz")):
            for r in rows(path):
                stats["halaman"] += 1
                code = mw.parse(r["wikitext"])
                words = [t for t in code.filter_templates(recursive=False) if str(t.name).strip() == "Balinese Word"]
                url = "https://basaibubali.org/" + r["title"].replace(" ", "_")
                if words:
                    entry = parse_word(words[0])
                    ok = roundtrip_ok(r["title"], entry)
                    stats[f"aksara_{entry['aksara_method']}"] += 1
                    if ok is not None:
                        stats["aksara_dicek"] += 1
                        stats["aksara_cocok"] += ok
                    lex.write(
                        json.dumps(
                            {"word": r["title"], "url": url, "revid": r["revid"], **entry, "aksara_roundtrip_ok": ok},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    stats["entri_kamus"] += 1
                    example_buf.extend(e["ban"] for e in entry["examples"] if e.get("ban"))
                    flush_examples()
                    continue
                texts = page_texts(r["wikitext"])
                if not texts:
                    stats["halaman_tanpa_teks"] += 1
                    continue
                out.write(
                    json.dumps(
                        {
                            "id": f"basaibu:{r['pageid']}",
                            "source": "basaibu",
                            "title": r["title"],
                            "text": "\n\n".join(texts),
                            "meta": {"url": url, "ns": r["ns"], "revid": r["revid"], "work": r["title"]},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                stats[f"dok_ns{r['ns']}"] += 1
        flush_examples(final=True)
    (ROOT / "data" / "interim" / "_basaibu_stats.json").write_text(json.dumps(dict(stats), indent=1))
    print(dict(stats))


if __name__ == "__main__":
    main()
