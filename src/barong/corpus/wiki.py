"""Ekstraksi teks dari dump MediaWiki (pages-articles.xml.bz2)."""

from __future__ import annotations

import bz2
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator

import mwparserfromhell

CAT_RE = re.compile(r"\[\[\s*(?:Kategori|Category)\s*:\s*([^\]|]+)", re.I)
_DROP_TAGS = {
    "ref",
    "references",
    "gallery",
    "math",
    "chem",
    "score",
    "timeline",
    "syntaxhighlight",
    "source",
    "pre",
    "code",
    "templatestyles",
    "mapframe",
    "graph",
    "imagemap",
    "noinclude",
    "includeonly",
}
_FILE_LINK = re.compile(r"^(?:file|berkas|image|gambar|media|kategori|category)\s*:", re.I)
_INTERWIKI = re.compile(r"^[a-z]{2,3}(?:-[a-z]+)?:", re.I)
_HEADING_ONLY = re.compile(r"^=+.*=+$")
_FOLIO = re.compile(r"^\[[^\]\n]{1,24}\]$")


def iter_pages(path: str, namespaces: set[str] | None = None) -> Iterator[dict]:
    with bz2.open(path) as fh:
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag.rsplit("}", 1)[-1] != "page":
                continue
            ns = el.findtext("{*}ns")
            if (namespaces is None or ns in namespaces) and el.find("{*}redirect") is None:
                yield {
                    "ns": ns,
                    "title": el.findtext("{*}title") or "",
                    "id": el.findtext("{*}id"),
                    "text": el.findtext("{*}revision/{*}text") or "",
                }
            el.clear()


def iter_pages_with_updates(path: str, update_path: str | None, namespaces: set[str] | None = None) -> Iterator[dict]:
    """Halaman dump, tetapi judul yang ada di file pembaruan (wiki_update.py) diganti versi terbarunya."""
    import gzip
    import json
    import os

    updates: dict[str, dict] = {}
    if update_path and os.path.exists(update_path):
        with gzip.open(update_path, "rt") as fh:
            for line in fh:
                u = json.loads(line)
                if namespaces is None or u["ns"] in namespaces:
                    updates[u["title"]] = u
    for p in iter_pages(path, namespaces):
        if p["title"] not in updates:
            yield p
    yield from ({k: u[k] for k in ("ns", "title", "id", "text")} for u in updates.values())


def clean_wikitext(raw: str) -> str:
    """Wikitext → teks polos. Templat, tabel, ref, berkas, kategori, interwiki dibuang."""
    raw = re.sub(r"<noinclude>.*?</noinclude>", "", raw, flags=re.S)
    raw = re.sub(r"<br\s*/?>", "\n", raw, flags=re.I)
    raw = re.sub(r"\{\|.*?\|\}", "", raw, flags=re.S)  # tabel
    raw = re.sub(r"<pages\b[^>]*/>", "", raw, flags=re.I | re.S)
    try:
        code = mwparserfromhell.parse(raw)
        for node in list(code.filter_templates(recursive=False)):
            try:
                code.remove(node)
            except ValueError:
                pass
        for node in list(code.filter_tags(recursive=True)):
            if str(node.tag).lower() in _DROP_TAGS:
                try:
                    code.remove(node)
                except ValueError:
                    pass
        for node in list(code.filter_wikilinks(recursive=True)):
            t = str(node.title).strip()
            if _FILE_LINK.match(t) or _INTERWIKI.match(t):
                try:
                    code.remove(node)
                except ValueError:
                    pass
        text = code.strip_code(normalize=True, collapse=True)
    except Exception:  # parser gagal pada wikitext rusak → buang markup kasar
        text = re.sub(r"\{\{.*?\}\}|\[\[(?:[^|\]]*\|)?([^\]]*)\]\]|<[^>]+>|'{2,}", r"\1", raw, flags=re.S)
    lines = []
    for ln in text.split("\n"):
        ln = ln.strip()
        if not ln or _FOLIO.match(ln):
            continue
        if _HEADING_ONLY.match(ln):
            ln = ln.strip("= ")
        lines.append(ln)
    return "\n".join(lines)


def categories(raw: str) -> list[str]:
    return [c.strip() for c in CAT_RE.findall(raw)]
