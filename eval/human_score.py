"""Skor lembar penilaian penutur asli yang sudah diisi (pasangan `eval/human_sheet.py`).

    .venv/bin/python eval/human_score.py reports/penilaian/kunci_JANGAN_DIKIRIM.json isian/*.xlsx
        # → reports/penilaian/hasil.md

Per bagian dan sistem: rata-rata tiap skala 1–5 (nilai antar-penilai dirata-rata dulu per soal) dengan interval 95%
bootstrap atas soal (1000 sampel ulang), selisih berpasangan Barong − sistem lain per soal dengan interval yang sama,
sebaran register, dan kesepakatan antar-penilai (Spearman dan persen selisih ≤1, rata-rata semua pasangan penilai).
Teks yang diubah penilai dilaporkan, tetapi nilainya tetap dipakai (kunci dicocokkan lewat soal + label).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_sheet import FIELDS, LABELS, RATER, REGISTER, SHEETS

N_BOOT = 1000


def read_filled(path: Path) -> tuple[dict, list[dict]]:
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    info = {label: wb["Petunjuk"][cell].value for cell, label in RATER}
    rows = []
    for part, name in SHEETS.items():
        if name not in wb.sheetnames:
            continue
        keys = [f[0] for f in FIELDS[part]]
        for r in wb[name].iter_rows(min_row=2, values_only=True):
            if not r or r[1] not in tuple(LABELS):
                continue
            row = {"soal": r[0], "label": r[1], "teks": r[2], "bagian": part}
            for k, v in zip(keys, r[3 : 3 + len(keys)], strict=True):
                try:
                    row[k] = int(float(v)) if v not in (None, "") else None
                except (TypeError, ValueError):
                    row[k] = None
            reg = r[3 + len(keys)]
            row["register"] = reg if reg in REGISTER else None
            row["catatan"] = r[4 + len(keys)] if len(r) > 4 + len(keys) else None
            rows.append(row)
    return info, rows


def boot(values: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    rnd, n = random.Random(seed), len(values)
    means = sorted(float(values[[rnd.randrange(n) for _ in range(n)]].mean()) for _ in range(N_BOOT))
    return float(values.mean()), means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def agreement(per_rater: dict[str, dict[tuple, int]]) -> tuple[float, float, int] | None:
    from scipy.stats import spearmanr

    rhos, within, n = [], [], 0
    for a, b in itertools.combinations(per_rater, 2):
        common = sorted(set(per_rater[a]) & set(per_rater[b]))
        if len(common) < 5:
            continue
        x = [per_rater[a][k] for k in common]
        y = [per_rater[b][k] for k in common]
        rhos.append(spearmanr(x, y).statistic)
        within.append(np.mean([abs(p - q) <= 1 for p, q in zip(x, y, strict=True)]))
        n += 1
    return (float(np.nanmean(rhos)), float(np.mean(within)), n) if n else None


def score(key: dict, files: list[Path]) -> str:
    soal = key["soal"]
    filled = [(f, *read_filled(f)) for f in files]
    L = ["# Hasil penilaian penutur asli\n", (__doc__ or "").split("\n\n", 2)[2].strip() + "\n"]
    L += ["## Penilai\n", "| Berkas | " + " | ".join(label for _, label in RATER) + " | Sel terisi | Teks berubah |"]
    L.append("|---|" + "---|" * (len(RATER) + 2))
    for f, info, rows in filled:
        n_filled = sum(any(r.get(k) is not None for k, *_ in FIELDS[r["bagian"]]) for r in rows)
        changed = sum(
            1
            for r in rows
            if r["soal"] in soal and (r["teks"] or "") != soal[r["soal"]]["kandidat"][r["label"]]["teks"]
        )
        L.append(f"| {f.name} | " + " | ".join(str(v or "") for v in info.values()) + f" | {n_filled} | {changed} |")

    for part in "AB":
        ids = [i for i, s in soal.items() if s["bagian"] == part]
        if not ids:
            continue
        systems = sorted({c["sistem"] for i in ids for c in soal[i]["kandidat"].values()})
        main = next((s for s in systems if s.startswith("Barong")), systems[0])
        L += ["", f"## Bagian {part} ({len(ids)} soal)\n"]
        # nilai[field][sistem][soal] = daftar nilai antar-penilai
        nilai: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        reg: dict = defaultdict(Counter)
        per_rater: dict = defaultdict(dict)
        for f, _info, rows in filled:
            for r in rows:
                if r["bagian"] != part or r["soal"] not in soal:
                    continue
                s = soal[r["soal"]]["kandidat"][r["label"]]["sistem"]
                for k, *_ in FIELDS[part]:
                    if r.get(k) is not None:
                        nilai[k][s][r["soal"]].append(r[k])
                        per_rater[f.name][(r["soal"], r["label"], k)] = r[k]
                if r["register"]:
                    reg[s][r["register"]] += 1
        for k, title, _ in FIELDS[part]:
            L += [f"### {title}\n", f"| Sistem | Rata-rata (CI95) | Soal | Selisih {main} − sistem (CI95) |"]
            L.append("|---|---:|---:|---:|")
            for s in sorted(systems, key=lambda s: s != main):
                items = nilai[k][s]
                if not items:
                    L.append(f"| {s} | – | 0 | |")
                    continue
                m, lo, hi = boot(np.array([np.mean(v) for v in items.values()]))
                diff = ""
                common = sorted(set(items) & set(nilai[k][main]))
                if s != main and common:
                    d = np.array([np.mean(nilai[k][main][i]) - np.mean(items[i]) for i in common])
                    dm, dlo, dhi = boot(d)
                    diff = f"{dm:+.2f} ({dlo:+.2f} … {dhi:+.2f})"
                L.append(f"| {s} | {m:.2f} ({lo:.2f}–{hi:.2f}) | {len(items)} | {diff} |")
            L.append("")
        L += ["### Register (jumlah penilaian)\n", "| Sistem | " + " | ".join(REGISTER) + " |"]
        L.append("|---|" + "---:|" * len(REGISTER))
        for s in sorted(systems, key=lambda s: s != main):
            tot = sum(reg[s].values()) or 1
            L.append(f"| {s} | " + " | ".join(f"{reg[s][x]} ({100 * reg[s][x] / tot:.0f}%)" for x in REGISTER) + " |")
        ag = agreement(per_rater)
        L.append(
            f"\nKesepakatan antar-penilai: Spearman {ag[0]:.2f}, selisih ≤1 pada {100 * ag[1]:.0f}% pasangan nilai "
            f"({ag[2]} pasangan penilai)."
            if ag
            else "\nKesepakatan antar-penilai: butuh ≥2 penilai."
        )
    notes = [
        f"- {r['soal']}{r['label']} ({soal[r['soal']]['kandidat'][r['label']]['sistem']}): {r['catatan']}"
        for _f, _i, rows in filled
        for r in rows
        if r.get("catatan") and r["soal"] in soal
    ]
    if notes:
        L += ["", "## Catatan penilai\n", *notes]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key", type=Path)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "reports/penilaian/hasil.md")
    a = ap.parse_args()
    a.out.write_text(score(json.loads(a.key.read_text()), a.files))
    print(f"ditulis: {a.out}")


if __name__ == "__main__":
    main()
