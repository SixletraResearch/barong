"""Fine-tuning tahap 2 (DECISIONS §6): terjemahan Bali ↔ Indonesia dan transliterasi Latin ↔ aksara.

    .venv/bin/python -m barong.train.finetune --base runs/final__50m__s1 --name ft__50m-tahap2

Format satu contoh (id token): <s> <ctl sumber> sumber \\n <ctl target> target </s>. Loss hanya pada target dan </s>;
token kontrol target memilih tugasnya (DECISIONS §7):
    Bali → Indonesia   <latin> … \\n <id> …        Indonesia → Bali   <id> … \\n <latin> …
    Latin → aksara     <latin> … \\n <aksara> …    aksara → Latin     <aksara> … \\n <latin> …
Data (semuanya tulisan manusia; tidak ada keluaran Qwen3/Gemma3, DECISIONS §4):
    contoh kalimat kamus BASAibu (ban, id) dan NusaX-MT train → terjemahan;
    kata kamus BASAibu yang aksaranya lolos round-trip konversi Bali Simbar → transliterasi.
Pembagian dengan seed tetap: validasi (pemilihan checkpoint) 500 contoh BASAibu + NusaX-MT valid + 500 kata; uji
transliterasi 1000 kata yang tidak pernah dilatih. Uji terjemahan memakai data terkunci (NusaX-MT test, FLORES-200
devtest) di `eval/run_ft_eval.py`. Pasangan yang berbagi 8-gram dengan data terkunci dibuang.
Replay: tiap langkah ditambah loss LM (bobot 0,2) pada 2 × 512 token data pralatih, supaya kemampuan dasar tetap.
Putaran 2 (`--concat 4 --nusax-repeat 4`): contoh kamus juga digabung 2–4 kalimat dan NusaX-MT train diulang 4×, supaya
panjang contoh latih mendekati kalimat uji (DECISIONS §15).
Putaran 3 (`--bt data/clean/bt/banwiki_bt.jsonl`): ditambah back-translation (`barong.train.backtranslate`), hanya
arah Indonesia → Bali: sumber Indonesia keluaran Barong sendiri, target kalimat Wikipedia Bali tulisan manusia.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import re
import time
import unicodedata
from pathlib import Path

import torch
from tokenizers import Tokenizer

from barong.model.core import BarongConfig, BarongLM
from barong.train.data import MixSampler, build_shards

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
LOCKED = ROOT / "data" / "eval_locked"
LEXICON = ROOT / "data" / "lexicon" / "basaibu_dictionary.jsonl.gz"
NUSAX = ROOT / "data" / "raw" / "nusax_mt_train"
BOS, EOS, NL = 1, 2, 20  # <s>, </s>, <0x0A>
TASKS = {
    "ban2id": ("<latin>", "<id>"),
    "id2ban": ("<id>", "<latin>"),
    "lat2aks": ("<latin>", "<aksara>"),
    "aks2lat": ("<aksara>", "<latin>"),
}
SPLIT_SEED = 20261130


def _clean(t: str) -> str:
    return " ".join(unicodedata.normalize("NFC", t).split())


def _grams(t: str, n: int = 8) -> set:
    w = re.findall(r"\w+", t.lower())
    return {tuple(w[k : k + n]) for k in range(len(w) - n + 1)}


def locked_grams() -> set:
    out = set()
    for f in LOCKED.glob("*.txt"):
        for line in f.read_text().splitlines():
            out |= _grams(unicodedata.normalize("NFC", line))
    return out


def load_pairs() -> dict[str, list[tuple[str, str]]]:
    """Pasangan mentah per sumber: mt_basaibu, mt_nusax_train, mt_nusax_valid (ban, id); translit (latin, aksara)."""
    mt, words = set(), set()
    with gzip.open(LEXICON, "rt") as fh:
        for line in fh:
            d = json.loads(line)
            for e in d.get("examples", []):
                b, i = _clean(e.get("ban") or ""), _clean(e.get("id") or "")
                if b and i and len(b) < 600 and len(i) < 600:
                    mt.add((b.strip('"“” '), i))
            if d.get("aksara_roundtrip_ok") and d.get("aksara") and " " not in d["word"].strip():
                words.add((_clean(d["word"]).lower(), unicodedata.normalize("NFC", d["aksara"])))
    nusax = {}
    for split in ("train", "valid"):
        with open(NUSAX / f"{split}.csv", newline="") as fh:
            nusax[split] = [(_clean(r["balinese"]), _clean(r["indonesian"])) for r in csv.DictReader(fh)]
    lg = locked_grams()
    keep = [p for p in sorted(mt) if not (_grams(p[0]) & lg or _grams(p[1]) & lg)]
    return {
        "mt_basaibu": keep,
        "mt_nusax_train": [p for p in nusax["train"] if not (_grams(p[0]) & lg or _grams(p[1]) & lg)],
        "mt_nusax_valid": nusax["valid"],
        "translit": sorted(words),
    }


def concat_pairs(pairs: list[tuple[str, str]], max_k: int, rnd: random.Random) -> list[tuple[str, str]]:
    """Gabungan 2..max_k pasangan acak, tiap pasangan dipakai sekali (augmentasi konkatenasi, Kondo dkk. 2021).

    Contoh kamus BASAibu rata-rata 6–7 kata, kalimat uji 18–20 kata; tanpa contoh panjang model memotong keluaran.
    """
    idx = list(range(len(pairs)))
    rnd.shuffle(idx)
    out, k = [], 0
    while k < len(idx):
        g = [pairs[i] for i in idx[k : k + rnd.randint(2, max_k)]]
        k += len(g)
        if len(g) >= 2:
            out.append((" ".join(b for b, _ in g), " ".join(i for _, i in g)))
    return out


def make_splits(pairs: dict, concat: int = 0, nusax_repeat: int = 1) -> dict[str, list[tuple[str, str, str]]]:
    """→ {'train', 'valid', 'test_translit'}: daftar (tugas, sumber, target).

    `concat`/`nusax_repeat` hanya menambah data latih; validasi dan uji tetap sama dengan putaran 1.
    """
    rnd = random.Random(SPLIT_SEED)
    mt = list(pairs["mt_basaibu"])
    rnd.shuffle(mt)
    words = list(pairs["translit"])
    rnd.shuffle(words)
    mt_val, mt_train = mt[:500] + pairs["mt_nusax_valid"], mt[500:] + pairs["mt_nusax_train"] * nusax_repeat
    if concat:
        mt_train += concat_pairs(mt[500:], concat, random.Random(SPLIT_SEED + 1))
    w_test, w_val, w_train = words[:1000], words[1000:1500], words[1500:]

    def both(mtp, wp):
        out = [("ban2id", b, i) for b, i in mtp] + [("id2ban", i, b) for b, i in mtp]
        return out + [("lat2aks", la, ak) for la, ak in wp] + [("aks2lat", ak, la) for la, ak in wp]

    return {"train": both(mt_train, w_train), "valid": both(mt_val, w_val), "test_translit": both([], w_test)}


def encode(
    tok: Tokenizer, task: str, src: str, tgt: str | None, max_len: int = 192
) -> tuple[list[int], list[int]] | None:
    """(input_ids, labels) untuk melatih; tgt None → hanya prompt (untuk generasi), labels kosong."""
    s_ctl, t_ctl = (tok.token_to_id(c) for c in TASKS[task])
    prompt = [BOS, s_ctl, *tok.encode(src, add_special_tokens=False).ids, NL, t_ctl]
    if tgt is None:
        return prompt, []
    target = [*tok.encode(tgt, add_special_tokens=False).ids, EOS]
    ids = prompt + target
    if len(ids) > max_len:
        return None
    labels = [-100] * len(prompt) + target
    return ids, labels


def batches(examples: list[tuple[list[int], list[int]]], bs: int, rnd: random.Random | None):
    """Batch berpadding; contoh diurutkan per ember panjang supaya padding sedikit."""
    idx = list(range(len(examples)))
    if rnd:
        rnd.shuffle(idx)
    chunks = [sorted(idx[k : k + bs * 50], key=lambda i: len(examples[i][0])) for k in range(0, len(idx), bs * 50)]
    groups = [c[k : k + bs] for c in chunks for k in range(0, len(c), bs)]
    if rnd:
        rnd.shuffle(groups)
    for g in groups:
        t = max(len(examples[i][0]) for i in g)
        x = torch.zeros(len(g), t, dtype=torch.long)
        y = torch.full((len(g), t), -100, dtype=torch.long)
        for r, i in enumerate(g):
            ids, lab = examples[i]
            x[r, : len(ids)] = torch.tensor(ids)
            y[r, : len(lab) - 1] = torch.tensor(lab[1:])  # geser: posisi t memprediksi token t+1
        yield x, y


def target_loss(model, x: torch.Tensor, y: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy hanya di posisi target: lm_head dihitung untuk baris yang dinilai saja (hemat memori GPU)."""
    h = model.hidden_states(x)
    m = y != -100
    logits = model.lm_head(h[m])
    if model.cfg.mup_base_width:
        logits = logits * (1.0 / model.width_mult)
    return torch.nn.functional.cross_entropy(logits.float(), y[m], reduction=reduction)


@torch.no_grad()
def val_loss(model, examples, dev) -> dict[str, float]:
    model.eval()
    out = {}
    for task in TASKS:
        ex = [e for t, e in examples if t == task]
        tot, n = 0.0, 0
        for x, y in batches(ex, 16, None):  # logit 16 × ≤192 × 32k tetap muat di GPU 4 GB
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = target_loss(model, x.to(dev), y.to(dev), reduction="sum")
            tot += float(loss)
            n += int((y != -100).sum())
        out[task] = round(tot / max(1, n), 4)
    model.train()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="run pralatih (model.pt + meta.json)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--replay", type=float, default=0.2, help="bobot loss LM data pralatih (0 = tanpa replay)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="untuk uji cepat")
    ap.add_argument("--concat", type=int, default=0, help="tambah gabungan 2..N contoh BASAibu (0 = tidak)")
    ap.add_argument("--nusax-repeat", type=int, default=1, help="NusaX-MT train diulang N kali")
    ap.add_argument("--bt", type=Path, help="jsonl back-translation (ban, id, ok) → contoh id2ban tambahan")
    ap.add_argument(
        "--pilih",
        choices=("terbaik", "akhir"),
        default="terbaik",
        help="checkpoint yang disimpan: val loss rata-rata 4 tugas terendah, atau langkah terakhir",
    )
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rnd = random.Random(a.seed)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    meta_base = json.loads((a.base / "meta.json").read_text())
    tok_name = meta_base["args"]["tokenizer"]
    tok = Tokenizer.from_file(str(ROOT / "data" / "tokenizers" / tok_name / "tokenizer.json"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = make_splits(load_pairs(), a.concat, a.nusax_repeat)
    if a.bt:  # back-translation hanya arah id → ban: target (Bali) tulisan manusia, sumber sintetis
        rows = [json.loads(x) for x in a.bt.read_text().splitlines()]
        splits["train"] += [("id2ban", r["id"], r["ban"]) for r in rows if r["ok"]]
    enc = {k: [(t, e) for t, s, g in v if (e := encode(tok, t, s, g)) is not None] for k, v in splits.items()}
    train = [e for _, e in enc["train"]]
    stats = {k: len(v) for k, v in enc.items()} | {"dibuang_terlalu_panjang": len(splits["train"]) - len(train)}
    print(json.dumps(stats), flush=True)
    (out / "splits.json").write_text(json.dumps(splits, ensure_ascii=False))

    cfg = BarongConfig(**meta_base["config"])
    model = BarongLM(cfg).to(dev)
    model.load_state_dict(torch.load(a.base / "model.pt", map_location=dev, weights_only=True))
    named = list(model.named_parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [p for _, p in named if p.dim() >= 2], "weight_decay": 0.1},
            {"params": [p for _, p in named if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=a.lr,
        betas=(0.9, 0.95),
        fused=dev.type == "cuda",
    )
    steps_per_epoch = math.ceil(len(train) / a.bs)
    total = a.max_steps or int(a.epochs * steps_per_epoch)
    warm = max(1, int(0.03 * total))
    replay = None
    if a.replay:
        from barong.train.variants import build_variant

        shard = build_variant(tok_name, meta_base["args"].get("data_variant", "base"))
        replay = MixSampler(
            shard if shard.exists() else build_shards(tok_name), meta_base["args"]["bali_ratio"], a.seed
        )

    best, best_state, step, t0 = math.inf, None, 0, time.time()
    hist = [{"step": 0, "val": val_loss(model, enc["valid"], dev)}]
    print(hist[-1], flush=True)
    model.train()
    while step < total:
        for x, y in batches(train, a.bs, rnd):
            lr = a.lr * min(1.0, (step + 1) / warm) * max(0.1, 1 - max(0, step - warm) / max(1, total - warm))
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                loss = target_loss(model, x.to(dev), y.to(dev))
                if replay is not None:
                    rx, ry = replay.batch(2, 512, dev)
                    _, lm = model(rx, ry)
                    loss = loss + a.replay * lm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.eval_every == 0 or step == total:
                v = val_loss(model, enc["valid"], dev)
                score = sum(v.values()) / len(v)
                rec = {
                    "step": step,
                    "lr": lr,
                    "loss": round(float(loss), 4),
                    "val": v,
                    "detik": round(time.time() - t0),
                }
                hist.append(rec)
                with (out / "log.jsonl").open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(rec, flush=True)
                if score < best:
                    best, best_state = score, {k: t.detach().clone() for k, t in model.state_dict().items()}
            if step >= total:
                break
    best_step = min(hist[1:], key=lambda r: sum(r["val"].values()))["step"]
    if a.pilih == "akhir":
        best_state = model.state_dict()
    torch.save(best_state, out / "model.pt")
    meta = {
        **meta_base,
        "name": a.name,
        "base": str(a.base),
        "finetune": vars(a) | {"base": str(a.base)},
        "steps": total,
        "best_step": best_step,
        "langkah_disimpan": best_step if a.pilih == "terbaik" else step,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    (out / "result.json").write_text(
        json.dumps(
            {
                **meta,
                "val_awal": hist[0]["val"],
                "val_terbaik": min((r["val"] for r in hist[1:]), key=lambda v: sum(v.values())),
                "data": stats,
                "bpb": meta_base.get("bpb"),
            },
            indent=1,
            default=str,
        )
    )
    print(
        f"selesai: {out} (checkpoint terbaik di langkah {best_step}; disimpan: {meta['langkah_disimpan']})", flush=True
    )


if __name__ == "__main__":
    main()
