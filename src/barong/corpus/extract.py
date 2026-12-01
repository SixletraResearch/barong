"""Tahap 1: sumber mentah → data/interim/<id>.jsonl.gz (satu dokumen per baris).

    .venv/bin/python -m barong.corpus.extract --only banwiki,banwikisource
    .venv/bin/python -m barong.corpus.extract --workers 10

Field: id, source, title, text, meta{url, categories, ...}. Belum ada penyaringan selain
membuang markup; semua keputusan buang/simpan ada di pipeline.py supaya tercatat.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import re
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

from barong.corpus import wiki

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"

_PROOF_PAGE = re.compile(r"^[^:]+:(.+\.(?:pdf|djvu|tif|tiff|jpg|png))/(\d+)$", re.I)
_PAGE_NS_NAMES = ("Kaca", "Halaman", "Page")
_IMG_PAGE_TAIL = re.compile(r"[-_ ]*\(?(\d+)\)?\s*([abAB])?$")


def _page_key(title: str) -> tuple[str, int] | None:
    """Halaman proofread → (naskah, urutan). Mendukung 'X.pdf/12' dan gambar tunggal 'X-12a.jpg'."""
    m = _PROOF_PAGE.match(title)
    if m:
        return m.group(1), 2 * int(m.group(2))
    prefix, _, rest = title.partition(":")
    if prefix not in _PAGE_NS_NAMES or not rest:
        return None
    stem = re.sub(r"\.(?:jpe?g|png|tiff?|gif)$", "", rest, flags=re.I)
    t = _IMG_PAGE_TAIL.search(stem)
    if not t or not t.group(1):
        return stem, 0
    return stem[: t.start()] or stem, 2 * int(t.group(1)) + (1 if (t.group(2) or "").lower() == "b" else 0)


_QUALITY = re.compile(r'pagequality level="(\d)"')
_INDEX_FIELD = re.compile(r"^\|\s*(\w+)\s*=\s*(.*)$", re.M)
_PAGES_TAG = re.compile(r'<pages\b[^>]*index\s*=\s*"?([^"\n/>]+?)"?\s', re.I)


def _writer(name: str):
    INTERIM.mkdir(parents=True, exist_ok=True)
    return gzip.open(INTERIM / f"{name}.jsonl.gz", "wt", encoding="utf-8")


def _clean_page(p: dict) -> dict:
    return {**p, "clean": wiki.clean_wikitext(p["text"]), "cats": wiki.categories(p["text"])}


# ---------------------------------------------------------------- Wikipedia
def extract_wikipedia(src: str, dump: Path, lang: str, workers: int) -> Counter:
    stats: Counter = Counter()
    with _writer(src) as out, mp.Pool(workers) as pool:
        pages = wiki.iter_pages_with_updates(str(dump), str(dump.parent / "update.jsonl.gz"), {"0"})
        for p in pool.imap(_clean_page, pages, chunksize=64):
            stats["halaman"] += 1
            if len(p["clean"]) < 50:
                stats["terlalu_pendek"] += 1
                continue
            title = p["title"]
            out.write(
                json.dumps(
                    {
                        "id": f"{src}:{p['id']}",
                        "source": src,
                        "title": title,
                        "text": p["clean"],
                        "meta": {
                            "url": f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                            "categories": p["cats"],
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            stats["dokumen"] += 1
    return stats


# ---------------------------------------------------------------- Wikisource (halaman proofread → satu dokumen per naskah)
def extract_wikisource(src: str, dump: Path, lang: str, workers: int) -> Counter:
    stats: Counter = Counter()
    books: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    index_meta: dict[str, dict] = {}
    main_of_index: dict[str, tuple[str, list[str]]] = {}
    main_docs: list[dict] = []
    with mp.Pool(workers) as pool:
        pages = wiki.iter_pages_with_updates(str(dump), str(dump.parent / "update.jsonl.gz"))
        for p in pool.imap(_clean_page, pages, chunksize=64):
            title = p["title"]
            key = _page_key(title) if p["ns"] not in ("0", "4", "10", "14", "828", "252") else None
            if key:
                q = _QUALITY.search(p["text"])
                quality = int(q.group(1)) if q else -1
                stats[f"halaman_q{quality}"] += 1
                if quality == 0:  # "tanpa teks"
                    continue
                books[key[0]].append((key[1], quality, p["clean"]))
            elif p["ns"] == "252" or title.split(":", 1)[0] in ("Indéks", "Index", "Indeks"):
                fields = {k.lower(): v.strip() for k, v in _INDEX_FIELD.findall(p["text"])}
                index_meta[title.split(":", 1)[1]] = fields
            elif p["ns"] == "0":
                for idx in _PAGES_TAG.findall(p["text"]):
                    main_of_index[idx.strip()] = (title, p["cats"])
                if len(p["clean"]) >= 200:
                    main_docs.append(p)
    with _writer(src) as out:
        for book, pages in books.items():
            pages.sort()
            text = "\n".join(t for _, _, t in pages if t.strip())
            if len(text) < 50:
                stats["naskah_kosong"] += 1
                continue
            main_title, cats = main_of_index.get(book, (None, []))
            im = index_meta.get(book, {})
            title = main_title or re.sub(r"\[\[|\]\]", "", im.get("title", "")) or book
            qs = [q for _, q, _ in pages]
            out.write(
                json.dumps(
                    {
                        "id": f"{src}:{book}",
                        "source": src,
                        "title": title,
                        "text": text,
                        "meta": {
                            "url": f"https://{lang}.wikisource.org/wiki/Index:{urllib.parse.quote(book)}",
                            "categories": cats,
                            "work": book,
                            "index_language": im.get("language", ""),
                            "author": im.get("author", ""),
                            "n_pages": len(pages),
                            "quality_min": min(qs),
                            "quality_share_proofread": sum(q >= 3 for q in qs) / len(qs),
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            stats["dokumen_naskah"] += 1
        for p in main_docs:
            out.write(
                json.dumps(
                    {
                        "id": f"{src}:main:{p['id']}",
                        "source": src,
                        "title": p["title"],
                        "text": p["clean"],
                        "meta": {
                            "url": f"https://{lang}.wikisource.org/wiki/{urllib.parse.quote(p['title'])}",
                            "categories": p["cats"],
                            "work": p["title"],
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            stats["dokumen_main"] += 1
    return stats


# ---------------------------------------------------------------- web
def extract_fineweb2(src: str, path: Path) -> Counter:
    import pyarrow.parquet as pq

    stats: Counter = Counter()
    with _writer(src) as out:
        for r in pq.read_table(path).to_pylist():
            out.write(
                json.dumps(
                    {
                        "id": f"{src}:{r['id']}",
                        "source": src,
                        "title": "",
                        "text": r["text"],
                        "meta": {
                            "url": r["url"],
                            "domain": urllib.parse.urlparse(r["url"]).netloc.lower(),
                            "dump": r["dump"],
                            "fw2_lang_score": float(r["language_score"]),
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            stats["dokumen"] += 1
    return stats


def extract_madlad(src: str, d: Path) -> Counter:
    stats: Counter = Counter()
    with _writer(src) as out:
        for split in ("clean", "noisy"):
            with gzip.open(d / f"ban_{split}_0000.jsonl.gz", "rt") as fh:
                for i, line in enumerate(fh):
                    text = json.loads(line)["text"].replace("\\n", "\n")
                    out.write(
                        json.dumps(
                            {
                                "id": f"{src}:{split}:{i}",
                                "source": src,
                                "title": "",
                                "text": text,
                                "meta": {"madlad_split": split},
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    stats[f"dokumen_{split}"] += 1
    return stats


GLOT500_KEEP = {"nllb_seed": "CC BY-SA 4.0", "Tatoeba": "CC BY 2.0 FR"}
GLOT500_DROP = {
    "Flores200": "set evaluasi terkunci (FLORES-200)",
    "Leipzig_web": "CC BY-NC-SA 3.0 (non-komersial, bentrok dengan rilis Apache-2.0)",
    "Leipzig_wikipedia": "CC BY-NC-SA 3.0; isinya juga sudah ada di dump ban.wikipedia",
    "Leipzig_community": "CC BY-NC-SA 3.0",
    "mtdata": "lisensi campuran, tidak bisa dipastikan per baris",
}


def extract_glot500(src: str, path: Path, sents_per_doc: int = 20) -> Counter:
    import pyarrow as pa

    stats: Counter = Counter()
    with pa.memory_map(str(path)) as fh:
        try:
            table = pa.ipc.open_stream(fh).read_all()
        except pa.ArrowInvalid:
            table = pa.ipc.open_file(fh).read_all()
    by_ds: dict[str, list[str]] = defaultdict(list)
    for r in table.to_pylist():
        if r["dataset"] in GLOT500_KEEP:
            by_ds[r["dataset"]].append(r["text"])
        else:
            stats[f"buang:{r['dataset']}"] += 1
    with _writer(src) as out:
        for ds, sents in by_ds.items():
            for i in range(0, len(sents), sents_per_doc):
                out.write(
                    json.dumps(
                        {
                            "id": f"{src}:{ds}:{i // sents_per_doc}",
                            "source": src,
                            "title": "",
                            "text": "\n".join(sents[i : i + sents_per_doc]),
                            "meta": {"glot500_dataset": ds, "license": GLOT500_KEEP[ds]},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                stats[f"dokumen:{ds}"] += 1
                stats[f"kalimat:{ds}"] += len(sents[i : i + sents_per_doc])
    return stats


def extract_blogs(src: str, d: Path) -> Counter:
    stats: Counter = Counter()
    with _writer(src) as out:
        for f in sorted(d.glob("*.jsonl.gz")):
            with gzip.open(f, "rt") as fh:
                for i, line in enumerate(fh):
                    r = json.loads(line)
                    out.write(
                        json.dumps(
                            {
                                "id": f"{src}:{r['domain']}:{i}",
                                "source": src,
                                "title": r.get("title", ""),
                                "text": (r.get("title", "") + "\n" + r["text"]).strip(),
                                "meta": {"url": r["url"], "domain": r["domain"], "date": r.get("date", "")},
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    stats[f"dokumen:{r['domain']}"] += 1
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="banwiki,banwikisource,fineweb2_ban,madlad_ban,glot500_ban,idwikisource,idwiki")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    jobs = {
        "banwiki": lambda: extract_wikipedia(
            "banwiki", RAW / "banwiki/banwiki-pages-articles.xml.bz2", "ban", args.workers
        ),
        "banwikisource": lambda: extract_wikisource(
            "banwikisource", RAW / "banwikisource/banwikisource-pages-articles.xml.bz2", "ban", args.workers
        ),
        "fineweb2_ban": lambda: extract_fineweb2("fineweb2_ban", RAW / "fineweb2_ban/train-000.parquet"),
        "madlad_ban": lambda: extract_madlad("madlad_ban", RAW / "madlad_ban"),
        "glot500_ban": lambda: extract_glot500("glot500_ban", RAW / "glot500_ban/train.arrow"),
        "idwikisource": lambda: extract_wikisource(
            "idwikisource", RAW / "idwikisource/idwikisource-pages-articles.xml.bz2", "id", args.workers
        ),
        "blogs_ban": lambda: extract_blogs("blogs_ban", RAW / "blogs"),
        "idwiki": lambda: extract_wikipedia(
            "idwiki", RAW / "idwiki/idwiki-pages-articles.xml.bz2", "id", args.workers
        ),
    }
    all_stats = {}
    stats_path = INTERIM / "_extract_stats.json"
    if stats_path.exists():
        all_stats = json.loads(stats_path.read_text())
    for name in args.only.split(","):
        print(f"[extract] {name}", flush=True)
        all_stats[name] = dict(jobs[name]())
        print(json.dumps(all_stats[name], ensure_ascii=False), flush=True)
        INTERIM.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(all_stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
