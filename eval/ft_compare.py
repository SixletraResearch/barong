"""Bandingkan keluaran fine-tuning antar-putaran dari `reports/finetune_hyps-<export>.json`.

    .venv/bin/python eval/ft_compare.py barong-uji-50m-tahap2 barong-uji-50m-p2-s1 barong-uji-50m-p2-s2 \\
        --out reports/finetune_putaran2.md
    .venv/bin/python eval/ft_compare.py barong-uji-50m-p2-s1,barong-uji-50m-p2-s2 \\
        barong-uji-50m-p3-s1 barong-uji-50m-p3-s2 --out reports/finetune_putaran3.md --title "putaran 3 vs putaran 2"

Argumen pertama: rujukan (satu export, atau beberapa seed dipisah koma); sisanya seed varian baru. Terjemahan: chrF++
per sistem; selisih tiap pasangan varian–rujukan dengan interval 95% bootstrap berpasangan (noise set uji); rentang
antar-seed dalam kelompok (noise pelatihan). Perbaikan dianggap nyata bila |selisih rata-rata| lebih besar dari
rentang antar-seed terbesar dan interval semua pasangan di sisi yang sama dari nol.
Pembanding Salin sumber / Qwen3 / Gemma3 diambil dari `reports/finetune.json` (set uji dan decoding sama).
Transliterasi: akurasi persis / CER sesudah normalisasi `ft_diagnose.norm` (tanda baca akhir, é → e).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ft_diagnose import chrf, norm, paired_ci
from run_ft_eval import ROOT, cer

REP = ROOT / "reports"


def short(n: str) -> str:
    return n.removeprefix("barong-uji-50m-")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="export rujukan; beberapa seed dipisah koma")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, default=REP / "finetune_putaran2.md")
    ap.add_argument("--title", default="putaran 2 vs putaran 1")
    a = ap.parse_args()
    bases = a.base.split(",")
    names = [*bases, *a.runs]
    hyps = {n: json.loads((REP / f"finetune_hyps-{n}.json").read_text()) for n in names}
    ref_sys = json.loads((REP / "finetune.json").read_text())["terjemahan"]
    others = ["Salin sumber", "Qwen3-0.6B-Base (5-shot)", "Gemma3-1B-pt (5-shot)"]

    L = [f"# Fine-tuning {a.title}\n", (__doc__ or "").split("\n\n", 2)[2].strip() + "\n"]
    L += [f"Rujukan: {', '.join(f'`{b}`' for b in bases)}. Varian: {', '.join(f'`{r}`' for r in a.runs)}.\n"]
    head = ["Set · arah", *[o.split(" (")[0] for o in others], *map(short, names)]
    head += ["Δ rata-rata", "rentang seed", "Δ per pasangan (CI95)", "rasio panjang"]
    L += ["## Terjemahan (chrF++)\n", "| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    summary = {}
    for key in hyps[bases[0]]:
        if key == "transliterasi":
            continue
        rows = {n: hyps[n][key] for n in names}
        refs = [x["rujukan"] for x in rows[bases[0]]]
        out = {n: [x["barong"] for x in rows[n]] for n in names}
        scores = {n: chrf(out[n], refs) for n in names}
        cis = []
        for r in a.runs:
            for b in bases:
                d, lo, hi = paired_ci(out[r], out[b], refs)
                cis.append(f"{d:+.1f} ({lo:+.1f} … {hi:+.1f})")
                summary.setdefault(key, []).append({"varian": r, "rujukan": b, "d": d, "lo": lo, "hi": hi})
        delta = statistics.mean(scores[r] for r in a.runs) - statistics.mean(scores[b] for b in bases)
        spread = max(max(scores[n] for n in g) - min(scores[n] for n in g) for g in (bases, a.runs))
        ratio = "/".join(f"{sum(map(len, out[n])) / sum(map(len, refs)):.2f}" for n in names)
        cells = [key, *[f"{ref_sys[key][o]['chrF++']:.1f}" for o in others], *[f"{scores[n]:.1f}" for n in names]]
        cells += [f"{delta:+.1f}", f"{spread:.1f}", "; ".join(cis), ratio]
        L.append("| " + " | ".join(cells) + " |")
        print(key, json.dumps({short(n): round(s, 2) for n, s in scores.items()}), cis, flush=True)

    L += ["", "## Transliterasi (1000 kata uji, akurasi persis / CER, ternormalisasi)\n"]
    L += ["| Arah | Konverter aturan | " + " | ".join(map(short, names)) + " |", "|---|" + "---:|" * (len(names) + 1)]
    for task in ("lat2aks", "aks2lat"):
        cells = [task]
        for col, n in [("Konverter aturan", bases[0]), *(("Barong 50M tahap 2", n) for n in names)]:
            xs = hyps[n]["transliterasi"][task]
            h = [norm(x[col], task, 2) for x in xs]
            r = [norm(x["rujukan"], task, 2) for x in xs]
            acc = 100 * sum(p == q for p, q in zip(h, r, strict=True)) / len(r)
            c = 100 * sum(cer(p, q) for p, q in zip(h, r, strict=True)) / len(r)
            cells.append(f"{acc:.1f}% / {c:.1f}%")
        L.append("| " + " | ".join(cells) + " |")
    a.out.write_text("\n".join(L) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"ditulis: {a.out}", flush=True)


if __name__ == "__main__":
    main()
