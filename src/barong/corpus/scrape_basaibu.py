"""Scraper BASAibu Wiki (basaibubali.org) lewat MediaWiki API → data/raw/basaibu/ns<N>.jsonl.gz.

    .venv/bin/python -m barong.corpus.scrape_basaibu            # semua namespace konten
    .venv/bin/python -m barong.corpus.scrape_basaibu --ns 5552  # hanya tanggapan Wikithon

Mengambil wikitext mentah 50 halaman per permintaan (generator=allpages), jeda 1 detik antar
permintaan, dan bisa dilanjutkan (token `continue` disimpan per namespace). Wikitext lebih ringan
bagi server daripada HTML dan memuat field terstruktur (andap/kasar/halus/aksara, ban/id/en).

Catatan lisensi: robots.txt situs memuat `Content-Signal: search=yes, ai-train=no, use=reference`
(per 2026-11-23). Pengambilan ini atas instruksi pemilik proyek; status pemakaian untuk pelatihan
dicatat di data/manifest.csv dan DECISIONS.md §15.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "basaibu"
API = "https://basaibubali.org/w/api.php"
UA = "Mozilla/5.0 (X11; Linux x86_64) barong-corpus/0.1 (research; 1 req/s)"
# 0 = kata kamus + halaman komunitas (biografi, tempat, buku, ...); sisanya namespace konten khusus.
NAMESPACES = {
    0: "utama",
    5550: "Wikithon",
    5552: "WikithonResponse",
    5566: "MiniWikithon",
    5568: "MiniWikithonResponse",
    5554: "PolicyPaper",
    5556: "Implementation",
    5558: "FDG",
    5560: "Official",
    5562: "Issue",
    5564: "Official topic",
    5120: "Suggested word",
    5322: "Service",
}
DELAY = 1.0


def get(params: dict, tries: int = 5) -> dict:
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # jaringan/5xx → tunggu bertahap
            wait = 5 * 2**i
            print(f"  gagal ({e}); coba lagi {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gagal permanen: {url}")


def scrape_ns(ns: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    state_p = OUT / f"ns{ns}.state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {"continue": {}, "done": False, "n": 0}
    if state["done"]:
        return state["n"]
    params = {
        "action": "query",
        "generator": "allpages",
        "gapnamespace": ns,
        "gaplimit": 50,
        "gapfilterredir": "nonredirects",
        "prop": "revisions",
        "rvprop": "content|ids|timestamp",
        "rvslots": "main",
    }
    with gzip.open(OUT / f"ns{ns}.jsonl.gz", "at", encoding="utf-8") as out:
        while True:
            d = get({**params, **state["continue"]})
            for p in d.get("query", {}).get("pages", []):
                rev = (p.get("revisions") or [{}])[0]
                out.write(
                    json.dumps(
                        {
                            "pageid": p["pageid"],
                            "ns": ns,
                            "title": p["title"],
                            "revid": rev.get("revid"),
                            "timestamp": rev.get("timestamp"),
                            "wikitext": rev.get("slots", {}).get("main", {}).get("content", ""),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                state["n"] += 1
            out.flush()
            if "continue" in d:
                state["continue"] = d["continue"]
            else:
                state["done"] = True
            state_p.write_text(json.dumps(state))
            if state["done"]:
                break
            if state["n"] % 2000 < 50:
                print(f"  ns{ns}: {state['n']} halaman", flush=True)
            time.sleep(DELAY)
    return state["n"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ns", default=",".join(str(n) for n in NAMESPACES))
    args = ap.parse_args()
    for ns in map(int, args.ns.split(",")):
        print(f"[basaibu] ns{ns} ({NAMESPACES.get(ns, '?')})", flush=True)
        print(f"  selesai: {scrape_ns(ns)} halaman", flush=True)


if __name__ == "__main__":
    main()
