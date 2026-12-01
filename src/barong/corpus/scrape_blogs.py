"""Scraper blog/majalah berbahasa Bali lewat feed resmi platformnya → data/raw/blogs/<domain>.jsonl.gz.

    .venv/bin/python -m barong.corpus.scrape_blogs
    .venv/bin/python -m barong.corpus.scrape_blogs --only suarasakingbali.com

Benih domain: situs yang paling sering muncul di FineWeb-2 ban_Latn (Common Crawl hanya menangkap
sebagian halamannya) + Suara Saking Bali. Platform dideteksi otomatis: feed JSON Blogger, WordPress
REST (`/wp-json/wp/v2/posts`), atau API wordpress.com. Feed memberi isi tulisan utuh dalam sedikit
permintaan. robots.txt dihormati (path yang di-Disallow dilewati) dan `Content-Signal` dicatat di
`_sites.json`; jeda 1 detik antar permintaan. Penyaringan bahasa dilakukan di pipeline (GlotLID).
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "blogs"
UA = "Mozilla/5.0 (X11; Linux x86_64) barong-corpus/0.1 (research; 1 req/s)"
DELAY = 1.0
MAX_POSTS = 20000
SITES = [
    "suarasakingbali.com",
    "wimerta.wordpress.com",
    "panbelog.wordpress.com",
    "ibwkeniten.com",
    "ibw-keniten.blogspot.com",
    "alitjoule.blogspot.com",
    "sastrabalimodern.blogspot.com",
    "sastrabali.com",
    "nakbalibelog.wordpress.com",
    "paduarsana.com",
    "rare-angon.blogspot.com",
    "bliyanbelog.blogspot.com",
    "diaribali.com",
    "imadesudiana.wordpress.com",
    "komangputra.com",
    "pustakaekspresi.com",
    "rah-toem.blogspot.com",
    "iwbdenpasar.wordpress.com",
    "cakepane.blogspot.com",
    "iputu-dirga.blogspot.com",
    "julianatamanbali.blogspot.com",
    "isengmanyurat.blogspot.com",
    "wargapande.blogspot.com",
    "parokituka.com",
    "balitopnews.com",
    "singarajafm.com",
]


def fetch(url: str) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return None
    finally:
        time.sleep(DELAY)


def fetch_json(url: str):
    raw = fetch(url)
    if raw is None:
        return None
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        return None


def html_to_text(h: str) -> str:
    soup = BeautifulSoup(h or "", "lxml")
    for t in soup(["script", "style", "noscript", "iframe"]):
        t.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    return soup.get_text("\n")


def robots(domain: str) -> tuple[urllib.robotparser.RobotFileParser, str]:
    rp = urllib.robotparser.RobotFileParser()
    raw = fetch(f"https://{domain}/robots.txt") or b""
    text = raw.decode("utf-8", "replace")
    rp.parse(text.splitlines())
    signal = " ".join(
        ln.split(":", 1)[1].strip() for ln in text.splitlines() if ln.lower().startswith("content-signal")
    )
    return rp, signal


def iter_blogger(domain: str):
    start = 1
    while start <= MAX_POSTS:
        d = fetch_json(f"https://{domain}/feeds/posts/default?alt=json&max-results=150&start-index={start}")
        entries = (d or {}).get("feed", {}).get("entry", [])
        if not entries:
            return
        for e in entries:
            link = next((lk["href"] for lk in e.get("link", []) if lk.get("rel") == "alternate"), "")
            yield {
                "url": link,
                "title": e.get("title", {}).get("$t", ""),
                "date": e.get("published", {}).get("$t", ""),
                "html": e.get("content", {}).get("$t", "") or e.get("summary", {}).get("$t", ""),
            }
        start += len(entries)


def iter_wp(base: str):
    page = 1
    while page * 100 <= MAX_POSTS + 100:
        d = fetch_json(f"{base}?per_page=100&page={page}&_fields=link,date,title,content")
        if not isinstance(d, list) or not d:
            return
        for p in d:
            yield {
                "url": p.get("link", ""),
                "title": html_to_text(p.get("title", {}).get("rendered", "")).strip(),
                "date": p.get("date", ""),
                "html": p.get("content", {}).get("rendered", ""),
            }
        page += 1


def detect(domain: str, rp) -> tuple[str, object] | None:
    if rp.can_fetch(UA, f"https://{domain}/feeds/posts/default"):
        d = fetch_json(f"https://{domain}/feeds/posts/default?alt=json&max-results=1")
        if d and "feed" in d:
            return "blogger", iter_blogger(domain)
    base = f"https://{domain}/wp-json/wp/v2/posts"
    if rp.can_fetch(UA, base):
        d = fetch_json(base + "?per_page=1&_fields=link")
        if isinstance(d, list) and d:
            return "wordpress", iter_wp(base)
    if domain.endswith(".wordpress.com"):
        base = f"https://public-api.wordpress.com/wp/v2/sites/{domain}/posts"
        d = fetch_json(base + "?per_page=1&_fields=link")
        if isinstance(d, list) and d:
            return "wordpress.com", iter_wp(base)
    return None


def scrape(domain: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rp, signal = robots(domain)
    info = {"domain": domain, "content_signal": signal, "platform": None, "posts": 0}
    found = detect(domain, rp)
    if not found:
        info["platform"] = "tidak terdeteksi / diblokir robots.txt"
        return info
    info["platform"], it = found
    seen = set()
    with gzip.open(OUT / f"{domain}.jsonl.gz", "wt", encoding="utf-8") as out:
        for p in it:
            if p["url"] in seen:
                continue
            seen.add(p["url"])
            text = html_to_text(p["html"])
            out.write(
                json.dumps(
                    {**{k: p[k] for k in ("url", "title", "date")}, "text": text, "domain": domain}, ensure_ascii=False
                )
                + "\n"
            )
            info["posts"] += 1
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(SITES))
    args = ap.parse_args()
    meta_p = OUT / "_sites.json"
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    for dom in args.only.split(","):
        info = scrape(dom)
        meta[dom] = info
        meta_p.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
