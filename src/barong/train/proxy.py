"""Latih satu model proxy dan ukur bpb held-out → runs/<nama>/result.json.

    .venv/bin/python -m barong.train.proxy --name tok-bpe32k-s1 --tokenizer bpe-32k --seed 1
    .venv/bin/python -m barong.train.proxy --name x --config '{"activation": "geglu"}' --tokens 3e8

Jadwal LR WSD (warmup–stable–decay; Zhai et al. 2022, Hu et al. 2024), AdamW (β=0.9/0.95, wd 0,1 hanya
untuk matriks), bf16 autocast, clipping 1,0. Checkpoint tiap --ckpt-min menit; menjalankan ulang perintah yang
sama melanjutkan dari checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from barong.model.core import BarongConfig, BarongLM
from barong.train.data import EVAL_SETS, MixSampler, build_shards, evaluate_bpb

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
DEFAULT_MODEL = dict(d_model=384, n_layers=8, n_heads=6, n_kv_heads=3)


_STOP = {"flag": False}


def _request_stop(signum, frame) -> None:
    """SIGTERM/SIGINT: selesaikan langkah berjalan, simpan checkpoint, lalu keluar (kode 143)."""
    _STOP["flag"] = True


def wsd_lr(step: int, total: int, peak: float, warmup: float, decay: float, schedule: str = "wsd") -> float:
    w, d = int(warmup * total), int(decay * total)
    if step < w:
        return peak * (step + 1) / w
    if schedule == "cosine":  # Loshchilov & Hutter 2017, turun ke 10% puncak
        prog = (step - w) / max(1, total - w)
        return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
    if step < total - d:
        return peak
    return peak * max(0.0, (total - step) / d)


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokenizer", default="bpe-32k")
    ap.add_argument("--config", default="{}", help="override BarongConfig (JSON)")
    ap.add_argument("--tokens", type=float, default=3e8)
    ap.add_argument("--bali-ratio", type=float, default=0.5, help="porsi token Bali (DECISIONS §2)")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch-tokens", type=int, default=65536)
    ap.add_argument("--micro", type=int, default=4, help="sekuens per micro-batch (GPU 4 GB)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=float, default=0.02)
    ap.add_argument("--decay", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--schedule", default="wsd", choices=["wsd", "cosine"])
    ap.add_argument("--data-variant", default="base", help="base | ctl | nokawi | dwiskrip | bali50 | bali25")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ckpt-min", type=float, default=20.0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument(
        "--eval-every", type=float, default=0.0, help="fraksi langkah antar-evaluasi held-out (0 = hanya di akhir)"
    )
    return ap.parse_args()


def main() -> None:
    a = parse()
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print(f"{a.name}: sudah selesai")
        return
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    shard_dir = build_shards(a.tokenizer)
    if a.data_variant != "base":
        from barong.train.variants import build_variant

        shard_dir = build_variant(a.tokenizer, a.data_variant)
    from tokenizers import Tokenizer

    vocab = Tokenizer.from_file(str(ROOT / "data" / "tokenizers" / a.tokenizer / "tokenizer.json")).get_vocab_size()
    cfg = BarongConfig(vocab_size=vocab, max_seq_len=a.seq, **{**DEFAULT_MODEL, **json.loads(a.config)})
    model = BarongLM(cfg).to(dev)
    n_params, n_nonemb = model.num_params(False), model.num_params(True)
    # Grup parameter. Tanpa muP: persis 2 grup seperti versi awal (matriks dengan wd, vektor tanpa wd), supaya
    # checkpoint lama tetap bisa dilanjutkan. muP (Yang et al. 2022): LR matriks tersembunyi × 1/width_mult,
    # embedding dan vektor tetap.
    wm = model.width_mult
    named = list(model.named_parameters())
    if cfg.mup_base_width:
        param_groups = [
            {
                "params": [p for n, p in named if p.dim() >= 2 and not n.startswith("embed.")],
                "weight_decay": a.wd,
                "lr_scale": 1.0 / wm,
            },
            {
                "params": [p for n, p in named if p.dim() >= 2 and n.startswith("embed.")],
                "weight_decay": a.wd,
                "lr_scale": 1.0,
            },
            {"params": [p for n, p in named if p.dim() < 2], "weight_decay": 0.0, "lr_scale": 1.0},
        ]
    else:
        param_groups = [
            {"params": [p for _, p in named if p.dim() >= 2], "weight_decay": a.wd},
            {"params": [p for _, p in named if p.dim() < 2], "weight_decay": 0.0},
        ]
    opt = torch.optim.AdamW(param_groups, lr=a.lr, betas=(0.9, 0.95), eps=1e-8, fused=dev.type == "cuda")
    accum = max(1, a.batch_tokens // (a.micro * a.seq))
    total_steps = int(a.tokens // (accum * a.micro * a.seq))
    sampler = MixSampler(shard_dir, a.bali_ratio, a.seed)
    step, t_train = 0, 0.0
    ckpt = out / "ckpt.pt"
    if ckpt.exists():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        step, t_train = st["step"], st["t_train"]
        sampler.rng = st["sampler_rng"]
        print(f"lanjut dari langkah {step}", flush=True)
    fwd = torch.compile(model) if (a.compile and dev.type == "cuda") else model
    meta = {
        "name": a.name,
        "args": vars(a),
        "config": cfg.to_dict(),
        "params": n_params,
        "params_nonemb": n_nonemb,
        "steps": total_steps,
        "tokens_per_step": accum * a.micro * a.seq,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(
        f"{a.name}: {n_params / 1e6:.1f}M param ({n_nonemb / 1e6:.1f}M non-emb), {total_steps} langkah × "
        f"{accum * a.micro * a.seq:,} token",
        flush=True,
    )
    log = open(out / "log.jsonl", "a")
    # evaluasi berkala (uji ukuran, DECISIONS §5): memperlihatkan kalau model mulai menghafal data Bali yang diulang
    eval_docs = (
        {n: torch.load(shard_dir / f"eval_{n}.pt", weights_only=False) for n in EVAL_SETS} if a.eval_every else {}
    )
    eval_gap = max(1, int(a.eval_every * total_steps)) if a.eval_every else 0
    last_ckpt = time.time()
    model.train()
    while step < total_steps:
        t0 = time.time()
        lr = wsd_lr(step, total_steps, a.lr, a.warmup, a.decay, a.schedule)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)
        loss_acc = 0.0
        for _ in range(accum):
            x, y = sampler.batch(a.micro, a.seq, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                _, loss = fwd(x, y)
            (loss / accum).backward()
            loss_acc += float(loss) / accum
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        dt = time.time() - t0
        t_train += dt
        if not math.isfinite(loss_acc):
            raise RuntimeError(f"loss tidak hingga di langkah {step}")
        if step % a.log_every == 0 or step == total_steps:
            rec = {
                "step": step,
                "loss": round(loss_acc, 4),
                "lr": lr,
                "grad_norm": round(gn, 3),
                "tok_s": int(accum * a.micro * a.seq / dt),
                "t_train_s": round(t_train),
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if eval_gap and step % eval_gap == 0 and step < total_steps:
            ev = {
                "step": step,
                "eval_bpb": {n: round(evaluate_bpb(model, d, a.seq, dev), 5) for n, d in eval_docs.items()},
            }
            log.write(json.dumps(ev) + "\n")
            log.flush()
            print(ev, flush=True)
        stopping = _STOP["flag"] and step < total_steps
        if stopping or (time.time() - last_ckpt > a.ckpt_min * 60 and step < total_steps):
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "step": step,
                    "t_train": t_train,
                    "sampler_rng": sampler.rng,
                },
                str(ckpt) + ".tmp",
            )
            os.replace(str(ckpt) + ".tmp", ckpt)
            last_ckpt = time.time()
            if stopping:
                print(
                    f"dihentikan di langkah {step}/{total_steps}; checkpoint disimpan, jalankan ulang untuk lanjut",
                    flush=True,
                )
                sys.exit(143)
    bpb = {}
    for name in EVAL_SETS:
        docs = torch.load(shard_dir / f"eval_{name}.pt", weights_only=False)
        bpb[name] = round(evaluate_bpb(model, docs, a.seq, dev), 5)
    result = {
        **meta,
        "bpb": bpb,
        "train_hours": round(t_train / 3600, 3),
        "final_loss": loss_acc,
        "bali_tokens_seen": int(a.bali_ratio * total_steps * meta["tokens_per_step"]),
    }
    (out / "result.json").write_text(json.dumps(result, indent=1))
    torch.save(model.state_dict(), out / "model.pt")
    if ckpt.exists():
        ckpt.unlink()
    print(json.dumps({"name": a.name, "bpb": bpb, "jam": result["train_hours"]}), flush=True)


if __name__ == "__main__":
    main()
