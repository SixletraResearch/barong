"""Back-translation untuk fine-tuning putaran 3 (DECISIONS §15; Sennrich dkk. 2016, "Improving Neural Machine
Translation Models with Monolingual Data", ACL).

    .venv/bin/python -m barong.train.backtranslate exports/barong-uji-50m-p2-s2 --n 12000
        # → data/clean/bt/banwiki_bt.jsonl

Kalimat Bali tulisan manusia dari Wikipedia bahasa Bali (bagian latih korpus, bukan held-out) diterjemahkan ke bahasa
Indonesia oleh Barong tahap 2 sendiri (greedy, no_repeat_ngram 4, sama dengan evaluasi). Pasangan hanya dipakai untuk
arah Indonesia → Bali: sumber sintetis, target tulisan manusia. Tidak ada keluaran Qwen3/Gemma3 (DECISIONS §4).
Pemilihan kalimat: 8–35 kata, huruf Latin, memuat kata tugas Bali (ring, sané, punika, …) dan bukan kalimat Inggris,
tanpa markup dan angka berlebih, maks 2 kalimat per artikel, maks 3 kalimat
per kerangka (kata berhuruf besar → X, angka → 0; membuang artikel rintisan bertemplat), tanpa 8-gram data terkunci.
Saringan keluaran (`ok`): berhenti dengan </s>, rasio jumlah kata 0,5–2,0, tanpa 3-gram berulang, beda dari sumber,
dan tanpa 8-gram data terkunci.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
import re
import unicodedata
from pathlib import Path

import torch

from barong.train.finetune import EOS, ROOT, _grams, encode, locked_grams

SEED = 20261201
OUT = ROOT / "data" / "clean" / "bt" / "banwiki_bt.jsonl"
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")
_BAD = set("|[]{}<>=*#_\\") | {chr(c) for c in range(0x1B00, 0x1B80)}
_EN = {"the", "of", "and", "was", "is", "by", "to", "for", "with", "from", "were", "which"}
_BAN = {
    "ring",
    "sane",
    "sané",
    "punika",
    "puniki",
    "inggih",
    "miwah",
    "antuk",
    "olih",
    "taler",
    "warsa",
    "tur",
    "utawi",
    "saking",
    "ipun",
    "ané",
    "ane",
    "pinaka",
    "mangda",
    "sakadi",
    "sekadi",
    "nenten",
    "tusing",
    "lan",
    "ento",
    "uli",
    "teken",
    "sareng",
    "ngantos",
    "magenah",
    "kaping",
    "ngawit",
    "wawengkon",
}


def sentences(n: int) -> list[dict]:
    """Kalimat Wikipedia Bali yang lolos saringan, beragam artikel dan kerangka."""
    docs = []
    with gzip.open(ROOT / "data" / "clean" / "ban" / "train.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            if d["source"] == "banwiki":
                docs.append((d["id"], unicodedata.normalize("NFC", d["text"])))
    rnd = random.Random(SEED)
    rnd.shuffle(docs)
    lg, seen, skel = locked_grams(), set(), collections.Counter()
    out = []
    for doc_id, text in docs:
        cand = []
        for s in _SPLIT.split(" ".join(text.split())):
            w = s.split()
            if not (8 <= len(w) <= 35 and s[0].isupper() and s.endswith(".")):
                continue
            if _BAD & set(s) or "http" in s or sum(any(c.isdigit() for c in x) for x in w) > 0.2 * len(w):
                continue
            low = {x.lower().strip(',.;:()"“”') for x in w}
            if len(low & _EN) >= 2 or not low & _BAN:  # kalimat Inggris, atau tanpa kata tugas Bali
                continue
            key = re.sub(r"\d+", "0", " ".join("X" if x[0].isupper() else x.lower() for x in w))
            if s.lower() in seen or skel[key] >= 3 or _grams(s) & lg:
                continue
            cand.append((s, key))
        for s, key in rnd.sample(cand, min(2, len(cand))):
            seen.add(s.lower())
            skel[key] += 1
            out.append({"doc": doc_id, "ban": s})
        if len(out) >= n:
            break
    return out[:n]


@torch.no_grad()
def translate(model, tok, srcs: list[str], dev, bs: int) -> list[tuple[str, bool]]:
    """Greedy ban → id dalam batch berpadding kiri. Kembali (teks, berhenti dengan </s>)."""
    prompts = [encode(tok, "ban2id", s, None)[0] for s in srcs]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    res: list[tuple[str, bool]] = [("", False)] * len(prompts)
    for k in range(0, len(order), bs):
        idx = order[k : k + bs]
        t = max(len(prompts[i]) for i in idx)
        x = torch.zeros(len(idx), t, dtype=torch.long)
        m = torch.zeros(len(idx), t, dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, t - len(prompts[i]) :] = torch.tensor(prompts[i])
            m[r, t - len(prompts[i]) :] = 1
        out = model.generate(
            x.to(dev),
            attention_mask=m.to(dev),
            max_new_tokens=2 * t + 20,
            do_sample=False,
            no_repeat_ngram_size=4,
            eos_token_id=EOS,
            pad_token_id=0,
        )
        for r, i in enumerate(idx):
            gen = out[r, t:].tolist()
            stop = EOS in gen
            gen = gen[: gen.index(EOS)] if stop else gen
            res[i] = (tok.decode(gen).strip().split("\n")[0].strip(), stop)
    return res


def keep(src: str, hyp: str, stop: bool, lg: set) -> str:
    """'' bila lolos, selain itu alasan dibuang."""
    a, b = src.split(), hyp.split()
    grams = [tuple(b[i : i + 3]) for i in range(len(b) - 2)]
    if not stop:
        return "tanpa </s>"
    if not 0.5 <= len(b) / len(a) <= 2.0:
        return "rasio panjang"
    if len(grams) != len(set(grams)):
        return "3-gram berulang"
    if hyp.lower() == src.lower():
        return "sama dengan sumber"
    if _grams(hyp) & lg:
        return "8-gram terkunci"
    return ""


def main() -> None:
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(a.export / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(a.export, trust_remote_code=True).to(dev).eval()

    rows = sentences(a.n)
    print(f"{len(rows)} kalimat dari {len({r['doc'] for r in rows})} artikel", flush=True)
    # Batch berpadding harus sama dengan generasi satu per satu (yang dipakai evaluasi).
    probe = [r["ban"] for r in rows[:48]]
    single = [translate(model, tok, [s], dev, 1)[0] for s in probe]
    same = sum(p == q for p, q in zip(single, translate(model, tok, probe, dev, a.bs), strict=True))
    print(f"batch = satu per satu: {same}/{len(probe)}", flush=True)
    bs = a.bs if same >= 0.95 * len(probe) else 1

    lg = locked_grams()
    for r, (hyp, stop) in zip(rows, translate(model, tok, [r["ban"] for r in rows], dev, bs), strict=True):
        r |= {"id": hyp, "ok": not (why := keep(r["ban"], hyp, stop, lg)), "alasan": why, "model": a.export.name}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = collections.Counter(r["alasan"] or "lolos" for r in rows)
    print(json.dumps({"batch": bs, "batch_sama": f"{same}/{len(probe)}", **stats}, ensure_ascii=False), flush=True)
    print(f"ditulis: {a.out}", flush=True)


if __name__ == "__main__":
    main()
