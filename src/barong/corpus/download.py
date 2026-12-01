"""Unduh sumber mentah ke data/raw/<id>/ dan tulis data/manifest.csv.

    .venv/bin/python -m barong.corpus.download                 # semua sumber berperan latih/eval/alat
    .venv/bin/python -m barong.corpus.download --only banwiki,flores200
    .venv/bin/python -m barong.corpus.download --manifest-only

Setiap unduhan dicatat di data/raw/<id>/_fetch.json (url, ukuran, sha256, Last-Modified).
File yang sudah ada dengan ukuran sama tidak diunduh ulang.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from barong.corpus.sources import SOURCES

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.csv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def head(url: str) -> dict[str, str]:
    out = subprocess.run(["curl", "-sIL", "-m", "60", url], capture_output=True, text=True).stdout
    hdr: dict[str, str] = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            hdr[k.strip().lower()] = v.strip()
    return hdr


def fetch(src_id: str, url: str, name: str) -> dict:
    d = RAW / src_id
    d.mkdir(parents=True, exist_ok=True)
    dest = d / name
    hdr = head(url)
    size = int(hdr.get("content-length", -1))
    if not (dest.exists() and dest.stat().st_size == size):
        tmp = dest.with_suffix(dest.suffix + ".part")
        subprocess.run(["curl", "-sSL", "--fail", "-C", "-", "-o", str(tmp), url], check=True)
        tmp.rename(dest)
    return {
        "url": url,
        "file": name,
        "bytes": dest.stat().st_size,
        "sha256": sha256(dest),
        "last_modified": hdr.get("last-modified", ""),
        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_manifest() -> None:
    rows = []
    for s in SOURCES:
        fetch_info = RAW / s.id / "_fetch.json"
        info = json.loads(fetch_info.read_text()) if fetch_info.exists() else []
        rows.append(
            {
                "id": s.id,
                "nama": s.nama,
                "bahasa": s.bahasa,
                "skrip": s.skrip,
                "peran": s.peran,
                "lisensi": s.lisensi,
                "url_lisensi": s.url_lisensi,
                "url": " ".join(u for u, _ in s.files),
                "versi": " ".join(i.get("last_modified", "") for i in info),
                "sha256": " ".join(i["sha256"][:16] for i in info),
                "bytes_mentah": sum(i["bytes"] for i in info),
                "status": (
                    "diunduh"
                    if info or (ROOT / "data" / "interim" / f"{s.id}.jsonl.gz").exists()
                    else ("tidak tersedia/diblokir" if s.peran == "diblokir" else "belum")
                ),
                "catatan": s.catatan,
            }
        )
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"ditulis: {MANIFEST} ({len(rows)} sumber)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()
    if not args.manifest_only:
        only = set(filter(None, args.only.split(",")))
        for s in SOURCES:
            if s.peran == "diblokir" or (only and s.id not in only):
                continue
            infos = []
            for url, name in s.files:
                print(f"[{s.id}] {url}", flush=True)
                infos.append(fetch(s.id, url, name))
            (RAW / s.id / "_fetch.json").write_text(json.dumps(infos, indent=1))
    write_manifest()


if __name__ == "__main__":
    main()
