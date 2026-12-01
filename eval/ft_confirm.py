"""Uji konfirmasi model tahap 2 di kalimat FLORES-200 devtest yang belum pernah dipakai untuk memilih apa pun.

    .venv/bin/python eval/ft_confirm.py exports/barong-uji-50m-p3-s2 exports/barong-uji-50m-p2-s2
        # → reports/finetune_konfirmasi.md

Resep fine-tuning putaran 2 dan 3 dipilih dengan NusaX-MT test dan FLORES devtest kalimat 1–300 (DECISIONS §15). Uji ini
memakai kalimat 301–1012 (712 kalimat), dua arah, dengan sistem dan decoding yang sama dengan `run_ft_eval.py`:
Barong (export pertama = model terkunci; export berikutnya pembanding), Salin sumber, Qwen3-0.6B-Base dan Gemma3-1B-pt
5-shot (hanya pembanding; keluarannya tidak dipakai untuk melatih, DECISIONS §4). chrF++ dan BLEU corpus (sacrebleu);
selisih chrF++ model terkunci vs tiap sistem dengan interval 95% bootstrap berpasangan (1000 sampel ulang kalimat).
Keluaran semua sistem disimpan di `reports/finetune_konfirmasi_hyps.json`.

    .venv/bin/python eval/ft_confirm.py --barong-saja --out finetune_putaran4_konfirmasi \\
        exports/barong-uji-50m-p4-s1 exports/barong-uji-50m-p4-s2 exports/barong-uji-50m-p3-s1 exports/barong-uji-50m-p3-s2

`--barong-saja` melewati Qwen3/Gemma3 dan menambah tabel selisih untuk setiap pasangan model Barong (cek ulang antar-
putaran; kalimat 301–1012 sudah sekali dipakai untuk mengonfirmasi putaran 3, jadi bukan lagi data yang benar-benar baru).
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ft_diagnose import paired_ci
from run_ft_eval import BASELINES, LOCKED, ROOT, barong_translate, baseline_translate, few_shot, score

START, END = 300, 1012


def main() -> None:
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exports", type=Path, nargs="+")
    ap.add_argument("--barong-saja", action="store_true", help="tanpa Qwen3/Gemma3; CI untuk setiap pasangan Barong")
    ap.add_argument("--out", default="finetune_konfirmasi", help="nama dasar laporan di reports/")
    a = ap.parse_args()
    exports = a.exports
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def lines(f: str) -> list[str]:
        return [unicodedata.normalize("NFC", x.strip()) for x in (LOCKED / f).read_text().splitlines()][START:END]

    ban, ind = lines("flores200.ban_Latn.devtest.txt"), lines("flores200.ind_Latn.devtest.txt")
    assert len(ban) == len(ind) == END - START
    data = {"ban2id": (ban, ind), "id2ban": (ind, ban)}
    hyps: dict[str, dict[str, list[str]]] = {d: {} for d in data}

    def run(system: str, fn) -> None:
        for d, (src, ref) in data.items():
            hyps[d][system] = [fn(d, s) for s in src]
            print(system, d, score(hyps[d][system], ref), flush=True)

    run("Salin sumber", lambda d, s: s)
    for exp in exports:
        tok = Tokenizer.from_file(str(exp / "tokenizer.json"))
        model = AutoModelForCausalLM.from_pretrained(exp, trust_remote_code=True).to(dev).eval()
        run(
            f"Barong {exp.name.removeprefix('barong-uji-50m-')}",
            lambda d, s, m=model, t=tok: barong_translate(m, t, d, s, dev),
        )
        model = None
        torch.cuda.empty_cache()
    for name, repo in ({} if a.barong_saja else BASELINES).items():
        btok = AutoTokenizer.from_pretrained(repo)
        bmodel = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(dev).eval()
        prefixes = {d: few_shot(d) for d in data}
        run(f"{name} (5-shot)", lambda d, s, m=bmodel, t=btok, p=prefixes: baseline_translate(m, t, p[d], d, s, dev))
        bmodel = None
        torch.cuda.empty_cache()

    (ROOT / "reports" / f"{a.out}_hyps.json").write_text(
        json.dumps({"kalimat": [START + 1, END], "sumber_rujukan": data, "keluaran": hyps}, ensure_ascii=False)
    )
    main_sys = f"Barong {exports[0].name.removeprefix('barong-uji-50m-')}"
    systems = list(hyps["ban2id"])
    L = [
        "# Uji konfirmasi model tahap 2 (FLORES-200 devtest 301–1012)\n",
        (__doc__ or "").split("\n\n", 2)[2].strip() + "\n",
    ]
    L += ["## chrF++ / BLEU\n", "| Arah | " + " | ".join(systems) + " |", "|---|" + "---:|" * len(systems)]
    for d, (_src, ref) in data.items():
        s = {k: score(v, ref) for k, v in hyps[d].items()}
        best = max(x["chrF++"] for x in s.values())
        L.append(
            f"| {d} | "
            + " | ".join(
                (f"**{s[k]['chrF++']:.1f}**" if s[k]["chrF++"] == best else f"{s[k]['chrF++']:.1f}")
                + f" / {s[k]['BLEU']:.1f}"
                for k in systems
            )
            + " |"
        )
    L += ["", f"## Selisih chrF++ {main_sys} − sistem lain (CI95 bootstrap berpasangan)\n"]
    L += ["| Arah | " + " | ".join(k for k in systems if k != main_sys) + " |", "|---|" + "---:|" * (len(systems) - 1)]
    for d, (_src, ref) in data.items():
        cells = []
        for k in systems:
            if k == main_sys:
                continue
            diff, lo, hi = paired_ci(hyps[d][main_sys], hyps[d][k], ref)
            cells.append(f"{diff:+.1f} ({lo:+.1f} … {hi:+.1f})")
        L.append(f"| {d} | " + " | ".join(cells) + " |")
    if a.barong_saja:
        barongs = [k for k in systems if k.startswith("Barong")]
        L += ["", "## Selisih chrF++ antar-model Barong (kiri − kanan, CI95 bootstrap berpasangan)\n"]
        L += ["| Pasangan | " + " | ".join(data) + " |", "|---|" + "---:|" * len(data)]
        for i, x in enumerate(barongs):
            for y in barongs[i + 1 :]:
                cells = []
                for d, (_src, ref) in data.items():
                    diff, lo, hi = paired_ci(hyps[d][x], hyps[d][y], ref)
                    cells.append(f"{diff:+.1f} ({lo:+.1f} … {hi:+.1f})")
                L.append(f"| {x} − {y} | " + " | ".join(cells) + " |")
    (ROOT / "reports" / f"{a.out}.md").write_text("\n".join(L) + "\n")
    print(f"ditulis: reports/{a.out}.md", flush=True)


if __name__ == "__main__":
    main()
