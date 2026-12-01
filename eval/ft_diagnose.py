"""Diagnosa terjemahan Barong tahap 2: kenapa FLORES jatuh, dan apakah selisih vs "Salin sumber" melampaui noise.

    .venv/bin/python eval/ft_diagnose.py exports/barong-uji-50m-tahap2 runs/ft__50m-tahap2   # → reports/finetune_diagnosa-<export>.md

Hanya Barong (cepat); pembanding Qwen3/Gemma3 ada di `reports/finetune.md`. Decoding sama dengan `run_ft_eval.py`.
- Interval 95% bootstrap berpasangan (1000 sampel ulang kalimat) untuk selisih chrF++ Barong − Salin sumber.
  Ini noise set uji saja; fine-tuning baru 1 seed.
- Panjang: rasio karakter keluaran/rujukan, % keluaran yang berhenti karena batas token (tanpa </s>), % keluaran
  dengan 3-gram kata berulang, dan panjang sumber dibanding data latih fine-tuning.
- Transliterasi dinilai ulang dengan dua normalisasi, karena kamus BASAibu tidak konsisten: sebagian entri aksara
  diakhiri carik (᭟/᭞) dan sisi Latinnya menulis taling (é) sebagai e. (a) tanda baca akhir dibuang dari keluaran dan
  rujukan; (b) untuk aks2lat juga é → e. Ambiguitas sungguhan (h awal yang tak dibaca, pepet vs taling, ai vs a+hi)
  tidak dinormalisasi.
- Keluaran disimpan di `reports/finetune_hyps-<export>.json` (dipakai `eval/ft_compare.py`).
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import unicodedata
from pathlib import Path

import numpy as np
import sacrebleu
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ft_eval import ROOT, barong_translate, cer, first_line, gen, test_sets

N_BOOT = 1000


def chrf(h: list[str], r: list[str]) -> float:
    return sacrebleu.corpus_chrf(h, [r], word_order=2).score


def paired_ci(a: list[str], b: list[str], refs: list[str], seed: int = 0) -> tuple[float, float, float]:
    """Selisih chrF++ (a − b) dan interval 95% bootstrap berpasangan.

    Statistik n-gram per kalimat dihitung sekali lalu dijumlahkan per sampel ulang; hasilnya identik dengan
    `corpus_chrf` pada daftar yang disampel ulang (corpus chrF = skor dari jumlah statistik kalimat), ±50× lebih cepat.
    """
    m = sacrebleu.metrics.CHRF(word_order=2)
    sa = np.array(m._extract_corpus_statistics(a, [refs]))
    sb = np.array(m._extract_corpus_statistics(b, [refs]))

    def score(s: np.ndarray) -> float:
        return m._compute_score_from_stats(s.sum(0).tolist()).score

    rnd, n, diffs = random.Random(seed), len(refs), []
    for _ in range(N_BOOT):
        idx = [rnd.randrange(n) for _ in range(n)]
        diffs.append(score(sa[idx]) - score(sb[idx]))
    diffs.sort()
    return score(sa) - score(sb), diffs[int(0.025 * N_BOOT)], diffs[int(0.975 * N_BOOT) - 1]


def repeats(s: str) -> bool:
    w = s.split()
    grams = [tuple(w[i : i + 3]) for i in range(len(w) - 2)]
    return len(grams) != len(set(grams))


def norm(s: str, task: str, level: int) -> str:
    s = unicodedata.normalize("NFC", s).strip().lower()
    if level >= 1:
        s = s.rstrip("᭟᭞.,; ")
    if level >= 2 and task == "aks2lat":
        s = s.replace("é", "e")
    return s


def translit(model, tok, run: Path, dev) -> tuple[list[dict], dict]:
    from barong.aksara.latin2bali import word_to_bali
    from barong.aksara.translit import to_latin

    test = json.loads((run / "splits.json").read_text())["test_translit"]
    rows, out = [], {}
    for task, rule in (("lat2aks", word_to_bali), ("aks2lat", to_latin)):
        pairs = [(s, g) for t, s, g in test if t == task]
        hyp = {
            "Konverter aturan": [rule(s) for s, _ in pairs],
            "Barong 50M tahap 2": [barong_translate(model, tok, task, s, dev) for s, _ in pairs],
        }
        out[task] = [{"sumber": s, "rujukan": g} | {k: v[i] for k, v in hyp.items()} for i, (s, g) in enumerate(pairs)]
        gold_punct = sum(g.strip().endswith(("᭟", "᭞", ".")) for _, g in pairs)
        for system, hs in hyp.items():
            row = {"arah": task, "sistem": system, "rujukan bertanda baca akhir": f"{gold_punct}/{len(pairs)}"}
            for level, label in ((0, "mentah"), (1, "tanpa tanda baca"), (2, "+ é→e")):
                h = [norm(x, task, level) for x in hs]
                r = [norm(g, task, level) for _, g in pairs]
                acc = 100 * sum(a == b for a, b in zip(h, r, strict=True)) / len(r)
                c = 100 * sum(cer(a, b) for a, b in zip(h, r, strict=True)) / len(r)
                row[label] = f"{acc:.1f}% / {c:.1f}%"
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    return rows, out


def main() -> None:
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    from barong.train.finetune import encode

    export, run = Path(sys.argv[1]), Path(sys.argv[2])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(export / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True).to(dev).eval()

    train = json.loads((run / "splits.json").read_text())["train"]
    train_len = {
        t: statistics.median(len(s.split()) for task, s, _ in train if task == t) for t in ("ban2id", "id2ban")
    }
    rows, hyps_out = [], {}
    for name, pairs in test_sets().items():
        for d in ("ban2id", "id2ban"):
            srcs = [b if d == "ban2id" else i for b, i in pairs]
            refs = [i if d == "ban2id" else b for b, i in pairs]
            hyps, capped = [], 0
            for s in srcs:
                ids, _ = encode(tok, d, s, None)
                out = gen(model, ids, dev, 2, 2 * len(ids) + 20)
                capped += 2 not in out
                hyps.append(first_line(tok.decode([i for i in out if i != 2])))
            hyps_out[f"{name} · {d}"] = [
                {"sumber": s, "barong": h, "rujukan": r} for s, h, r in zip(srcs, hyps, refs, strict=True)
            ]
            diff, lo, hi = paired_ci(hyps, srcs, refs)
            rows.append(
                {
                    "set": f"{name} · {d}",
                    "chrF++ Barong": round(chrf(hyps, refs), 1),
                    "chrF++ Salin": round(chrf(srcs, refs), 1),
                    "selisih": round(diff, 1),
                    "CI95": (round(lo, 1), round(hi, 1)),
                    "kata sumber (median)": statistics.median(len(s.split()) for s in srcs),
                    "kata sumber latih (median)": train_len[d],
                    "rasio panjang": round(sum(map(len, hyps)) / sum(map(len, refs)), 2),
                    "tanpa </s> %": round(100 * capped / len(srcs), 1),
                    "3-gram berulang %": round(100 * sum(map(repeats, hyps)) / len(hyps), 1),
                }
            )
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    trows, hyps_out["transliterasi"] = translit(model, tok, run, dev)
    (ROOT / "reports" / f"finetune_hyps-{export.name}.json").write_text(
        json.dumps(hyps_out, indent=1, ensure_ascii=False)
    )
    L = ["# Diagnosa fine-tuning Barong tahap 2\n", (__doc__ or "").split("\n\n", 1)[1].strip() + "\n"]
    cols = list(rows[0])
    L += ["## Terjemahan\n", "| " + " | ".join(cols) + " |", "|---|" + "---:|" * (len(cols) - 1)]
    for r in rows:
        cells = [f"{r['CI95'][0]:+.1f} … {r['CI95'][1]:+.1f}" if c == "CI95" else str(r[c]) for c in cols]
        L.append("| " + " | ".join(cells) + " |")
    tcols = list(trows[0])
    L += ["", "## Transliterasi (akurasi persis / CER)\n", "| " + " | ".join(tcols) + " |"]
    L += ["|---|---|" + "---:|" * (len(tcols) - 2)] + ["| " + " | ".join(r.values()) + " |" for r in trows]
    (ROOT / "reports" / f"finetune_diagnosa-{export.name}.md").write_text("\n".join(L) + "\n")
    print(f"ditulis: reports/finetune_diagnosa-{export.name}.md", flush=True)


if __name__ == "__main__":
    main()
