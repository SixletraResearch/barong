"""Pembaruan inkremental wiki sejak tanggal dump → data/raw/<src>/update.jsonl.gz.

    .venv/bin/python -m barong.corpus.wiki_update --since 2026-10-31T00:00:00Z

Mengambil judul yang dibuat/diubah sejak `since` (API recentchanges), lalu wikitext terbarunya (50 per
permintaan, jeda 2 detik, mengikuti Retry-After). `extract.py` memakai versi ini menggantikan versi dump untuk judul yang sama.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
UA = "Mozilla/5.0 (X11; Linux x86_64) barong-corpus/0.1 (research)"
SITES = {"banwikisource": ("ban.wikisource.org", "0|250|252"), "banwiki": ("ban.wikipedia.org", "0")}


def api(site: str, tries: int = 6, **params) -> dict:
    url = f"https://{site}/w/api.php?" + urllib.parse.urlencode(
        {**params, "format": "json", "formatversion": "2", "maxlag": 5}
    )
    for i in range(tries):
        time.sleep(2.0)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:  # 429/503: ikuti Retry-After, lalu mundur bertahap
            wait = int(e.headers.get("Retry-After") or 10 * 2**i)
            print(f"  HTTP {e.code}; tunggu {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gagal: {url}")


def changed_titles(site: str, ns: str, since: str) -> list[str]:
    titles, cont = set(), {}
    while True:
        d = api(
            site,
            action="query",
            list="recentchanges",
            rcend=since,
            rcnamespace=ns,
            rctype="new|edit",
            rcprop="title",
            rclimit=500,
            **cont,
        )
        titles |= {r["title"] for r in d["query"]["recentchanges"]}
        if "continue" not in d:
            return sorted(titles)
        cont = d["continue"]


def fetch(src: str, since: str) -> int:
    site, ns = SITES[src]
    titles = changed_titles(site, ns, since)
    out_p = RAW / src / "update.jsonl.gz"
    n = 0
    with gzip.open(out_p, "wt", encoding="utf-8") as out:
        for i in range(0, len(titles), 50):
            d = api(
                site,
                action="query",
                titles="|".join(titles[i : i + 50]),
                prop="revisions",
                rvprop="content|ids|timestamp",
                rvslots="main",
            )
            for p in d["query"]["pages"]:
                if p.get("missing") or "revisions" not in p:
                    continue
                rev = p["revisions"][0]
                out.write(
                    json.dumps(
                        {
                            "ns": str(p["ns"]),
                            "title": p["title"],
                            "id": str(p["pageid"]),
                            "text": rev["slots"]["main"]["content"],
                            "timestamp": rev["timestamp"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n += 1
    (RAW / src / "update_meta.json").write_text(json.dumps({"since": since, "titles": len(titles), "pages": n}))
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-10-31T00:00:00Z")
    ap.add_argument("--only", default="banwikisource,banwiki")
    args = ap.parse_args()
    for src in args.only.split(","):
        print(src, fetch(src, args.since), "halaman", flush=True)


if __name__ == "__main__":
    main()
