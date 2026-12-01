"""Evaluasi fine-tuning tahap 2 (DECISIONS §6): terjemahan Bali ↔ Indonesia dan transliterasi Latin ↔ aksara.

    .venv/bin/python eval/run_ft_eval.py exports/barong-uji-50m-tahap2 runs/ft__50m-tahap2   # → reports/finetune.md

Terjemahan, data uji terkunci (tidak pernah dilatih): NusaX-MT test (400 kalimat) dan 300 kalimat pertama FLORES-200
devtest, dua arah. Metrik corpus chrF++ dan BLEU (sacrebleu). Semua sistem decoding greedy (no_repeat_ngram 4),
keluaran dipotong di baris baru pertama.
  - Barong tahap 2: <s> <ctl> sumber \\n <ctl target> (format fine-tuning).
  - Qwen3-0.6B-Base, Gemma3-1B-pt: 5-shot dari NusaX-MT train ("Bali: …\\nIndonesia: …"); hanya pembanding,
    keluarannya tidak dipakai untuk melatih (DECISIONS §4).
  - Salin sumber: kalimat sumber apa adanya (bahasa Bali dan Indonesia berkerabat, jadi chrF-nya tidak nol).
Transliterasi: 1000 kata uji kamus BASAibu yang tidak dilatih (`splits.json`), akurasi persis dan CER, vs konverter
aturan sendiri (`latin2bali.word_to_bali`, `translit.to_latin`). Keluaran dan rujukan dinormalisasi: tanda baca akhir
(᭟ ᭞ .) dibuang dan, untuk aks2lat, é → e, karena kamus tidak konsisten soal keduanya (`eval/ft_diagnose.py`).
"""

from __future__ import annotations

import csv
import json
import sys
import unicodedata
from pathlib import Path

import sacrebleu
import torch

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "data" / "eval_locked"
N_FLORES = 300
BASELINES = {"Qwen3-0.6B-Base": "Qwen/Qwen3-0.6B-Base", "Gemma3-1B-pt": "unsloth/gemma-3-1b-pt"}
NAMES = {"ban": "Bali", "id": "Indonesia"}


def test_sets() -> dict[str, list[tuple[str, str]]]:
    def lines(f):
        return [unicodedata.normalize("NFC", x.strip()) for x in (LOCKED / f).read_text().splitlines()]

    nb, ni = lines("nusax_mt.test.balinese.txt"), lines("nusax_mt.test.indonesian.txt")
    fb, fi = lines("flores200.ban_Latn.devtest.txt")[:N_FLORES], lines("flores200.ind_Latn.devtest.txt")[:N_FLORES]
    return {
        "NusaX-MT test": list(zip(nb, ni, strict=True)),
        f"FLORES-200 devtest ({N_FLORES})": list(zip(fb, fi, strict=True)),
    }


def few_shot(direction: str) -> str:
    with open(ROOT / "data" / "raw" / "nusax_mt_train" / "train.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if len(r["balinese"].split()) <= 20][:5]
    s, t = ("ban", "id") if direction == "ban2id" else ("id", "ban")
    col = {"ban": "balinese", "id": "indonesian"}
    shots = "".join(f"{NAMES[s]}: {r[col[s]].strip()}\n{NAMES[t]}: {r[col[t]].strip()}\n\n" for r in rows)
    return f"Terjemahkan dari bahasa {NAMES[s]} ke bahasa {NAMES[t]}.\n\n" + shots


@torch.no_grad()
def gen(model, ids: list[int], dev, eos: int | None, max_new: int) -> list[int]:
    x = torch.tensor([ids], device=dev)
    out = model.generate(
        x,
        max_new_tokens=max_new,
        do_sample=False,
        no_repeat_ngram_size=4,
        eos_token_id=eos,
        pad_token_id=0 if eos is None else eos,
    )
    return out[0, len(ids) :].tolist()


def first_line(s: str) -> str:
    return s.strip().split("\n")[0].strip()


def barong_translate(model, tok, task: str, src: str, dev) -> str:
    from barong.train.finetune import encode

    ids, _ = encode(tok, task, src, None)
    out = gen(model, ids, dev, 2, 2 * len(ids) + 20)
    return first_line(tok.decode([i for i in out if i != 2]))


def baseline_translate(model, tok, prefix: str, direction: str, src: str, dev) -> str:
    s, t = ("ban", "id") if direction == "ban2id" else ("id", "ban")
    prompt = prefix + f"{NAMES[s]}: {src}\n{NAMES[t]}:"
    ids = tok(prompt, add_special_tokens=True).input_ids
    out = gen(model, ids, dev, tok.convert_tokens_to_ids("\n") if "\n" in tok.get_vocab() else None, 128)
    return first_line(tok.decode(out, skip_special_tokens=True))


def score(hyps: list[str], refs: list[str]) -> dict:
    return {
        "chrF++": round(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score, 2),
        "BLEU": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
    }


def translit_norm(s: str, task: str) -> str:
    s = unicodedata.normalize("NFC", s).strip().lower().rstrip("᭟᭞.,; ")
    return s.replace("é", "e") if task == "aks2lat" else s


def cer(h: str, r: str) -> float:
    prev = list(range(len(r) + 1))
    for i, a in enumerate(h, 1):
        cur = [i] + [0] * len(r)
        for j, b in enumerate(r, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b))
        prev = cur
    return prev[-1] / max(1, len(r))


def main() -> None:
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    export, run = Path(sys.argv[1]), Path(sys.argv[2])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = test_sets()
    res = {"terjemahan": {}, "transliterasi": {}, "contoh": []}

    def record(system: str, translate) -> None:
        for name, pairs in sets.items():
            for direction in ("ban2id", "id2ban"):
                srcs = [b if direction == "ban2id" else i for b, i in pairs]
                refs = [i if direction == "ban2id" else b for b, i in pairs]
                hyps = [translate(direction, s) for s in srcs]
                res["terjemahan"].setdefault(f"{name} · {direction}", {})[system] = score(hyps, refs)
                print(system, name, direction, res["terjemahan"][f"{name} · {direction}"][system], flush=True)
                if system == "Barong 50M tahap 2" and name == "NusaX-MT test":
                    res["contoh"] += [(direction, s, h, r) for s, h, r in list(zip(srcs, hyps, refs, strict=True))[:3]]

    record("Salin sumber", lambda d, s: s)
    tok = Tokenizer.from_file(str(export / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True).to(dev).eval()
    record("Barong 50M tahap 2", lambda d, s: barong_translate(model, tok, d, s, dev))

    from barong.aksara.latin2bali import word_to_bali
    from barong.aksara.translit import to_latin

    test = json.loads((run / "splits.json").read_text())["test_translit"]
    for task, rule in (("lat2aks", word_to_bali), ("aks2lat", to_latin)):
        pairs = [(s, g) for t, s, g in test if t == task]
        for system, fn in (
            ("Konverter aturan", rule),
            ("Barong 50M tahap 2", lambda s, t=task: barong_translate(model, tok, t, s, dev)),
        ):
            hyps = [translit_norm(fn(s), task) for s, _ in pairs]
            refs = [translit_norm(g, task) for _, g in pairs]
            res["transliterasi"].setdefault(task, {})[system] = {
                "akurasi_%": round(100 * sum(h == r for h, r in zip(hyps, refs, strict=True)) / len(refs), 1),
                "CER_%": round(100 * sum(cer(h, r) for h, r in zip(hyps, refs, strict=True)) / len(refs), 1),
            }
            print(system, task, res["transliterasi"][task][system], flush=True)
    model = None  # lepaskan memori GPU sebelum memuat baseline
    torch.cuda.empty_cache()

    for name, repo in BASELINES.items():
        btok = AutoTokenizer.from_pretrained(repo)
        bmodel = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(dev).eval()
        prefixes = {d: few_shot(d) for d in ("ban2id", "id2ban")}
        record(
            f"{name} (5-shot)",
            lambda d, s, m=bmodel, t=btok, p=prefixes: baseline_translate(m, t, p[d], d, s, dev),
        )
        bmodel = None
        torch.cuda.empty_cache()

    (ROOT / "reports" / "finetune.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    L = ["# Fine-tuning tahap 2: terjemahan dan transliterasi\n", (__doc__ or "").split("\n\n", 1)[1].strip() + "\n"]
    systems = list(next(iter(res["terjemahan"].values())))
    L += ["## Terjemahan (chrF++ / BLEU, lebih tinggi lebih baik)\n", "| Set · arah | " + " | ".join(systems) + " |"]
    L.append("|---|" + "---:|" * len(systems))
    for k, v in res["terjemahan"].items():
        best = max(v[s]["chrF++"] for s in systems)
        cells = [
            (f"**{v[s]['chrF++']:.1f}**" if v[s]["chrF++"] == best else f"{v[s]['chrF++']:.1f}")
            + f" / {v[s]['BLEU']:.1f}"
            for s in systems
        ]
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["", "## Transliterasi (1000 kata uji)\n", "| Arah | Sistem | Akurasi persis | CER |", "|---|---|---:|---:|"]
    for task, v in res["transliterasi"].items():
        L += [f"| {task} | {s} | {m['akurasi_%']}% | {m['CER_%']}% |" for s, m in v.items()]
    L += [
        "",
        "## Contoh (NusaX-MT test, Barong tahap 2)\n",
        "| Arah | Sumber | Barong | Rujukan |",
        "|---|---|---|---|",
    ]
    L += [f"| {d} | {s} | {h} | {r} |" for d, s, h, r in res["contoh"]]
    (ROOT / "reports" / "finetune.md").write_text("\n".join(L) + "\n")
    print("ditulis: reports/finetune.md", flush=True)


if __name__ == "__main__":
    main()
