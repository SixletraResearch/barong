"""Uji asap model uji coba (DECISIONS §13): memori puncak dan token/detik nyata di GPU laptop.

    .venv/bin/python -m barong.train.smoke                    # 50m dan 100m × micro 4/2/1, konteks 1024
    .venv/bin/python -m barong.train.smoke --sizes 100m --seq 2048

Setiap kombinasi dijalankan di proses terpisah (OOM atau sisa kompilasi tidak menular), dengan langkah latih
yang sama seperti `barong.train.proxy`: torch.compile, bf16 autocast, AdamW fused, batch 65.536 token lewat
akumulasi gradien, data asli dari shard. Hasil: runs/_smoke.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from barong.train.ablate import ROOT, RUNS

OUT = RUNS / "_smoke.json"
BATCH_TOKENS = 65536


def measure(size: str, micro: int, seq: int, steps: int, warm: int) -> dict:
    import torch

    from barong.model.core import BarongConfig, BarongLM
    from barong.train.data import MixSampler, build_shards
    from barong.train.sizes import size_config, winner_spec

    spec = winner_spec()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = BarongConfig(vocab_size=32000, max_seq_len=seq, **size_config(spec["config"], size))
    model = BarongLM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), fused=True)
    fwd = torch.compile(model)
    sampler = MixSampler(build_shards(spec["tokenizer"]), spec["bali_ratio"], 1)
    accum = max(1, BATCH_TOKENS // (micro * seq))
    rec = {"size": size, "micro": micro, "seq": seq, "params": model.num_params(False), "accum": accum}
    try:
        for i in range(warm + steps):
            if i == warm:
                torch.cuda.synchronize()
                t0 = time.time()
            for _ in range(accum):
                x, y = sampler.batch(micro, seq, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = fwd(x, y)
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        _, total = torch.cuda.mem_get_info()
        rec |= {
            "ok": True,
            "tok_s": int(steps * accum * micro * seq / dt),
            "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            "gpu_total_gb": round(total / 1e9, 2),
            "loss": round(float(loss), 3),
        }
    except torch.OutOfMemoryError:
        rec |= {"ok": False, "error": "OOM"}
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", default="50m,100m")
    ap.add_argument("--micros", default="4,2,1")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8, help="langkah terukur (setelah --warm langkah pemanasan)")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="ukur ulang walau sudah ada hasil yang lolos")
    ap.add_argument("--one", help=argparse.SUPPRESS)  # "size,micro": satu pengukuran di proses ini
    a = ap.parse_args()
    if a.one:
        size, micro = a.one.split(",")
        print(json.dumps(measure(size, int(micro), a.seq, a.steps, a.warm)), flush=True)
        return
    results = json.loads(OUT.read_text()) if OUT.exists() else []
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    for size in a.sizes.split(","):
        if not a.force and any(r["size"] == size and r["seq"] == a.seq and r.get("ok") for r in results):
            print(f"[uji asap] {size} konteks {a.seq}: sudah diukur (runs/_smoke.json), dilewati", flush=True)
            continue
        for micro in map(int, a.micros.split(",")):
            cmd = [sys.executable, "-m", "barong.train.smoke", "--one", f"{size},{micro}", "--seq", str(a.seq)]
            cmd += ["--steps", str(a.steps), "--warm", str(a.warm)]
            p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
            lines = [line for line in p.stdout.splitlines() if line.startswith("{")]
            rec = json.loads(lines[-1]) if lines else {"size": size, "micro": micro, "seq": a.seq, "ok": False}
            if not lines:
                rec["error"] = (p.stderr.strip().splitlines() or ["?"])[-1][:200]
            rec["at"] = time.strftime("%Y-%m-%d %H:%M")
            results = [r for r in results if (r["size"], r["micro"], r["seq"]) != (size, micro, a.seq)] + [rec]
            OUT.write_text(json.dumps(results, indent=1))
            print(json.dumps(rec), flush=True)
            if rec.get("ok"):  # micro terbesar yang muat sudah ketemu; micro lebih kecil hanya lebih lambat
                break


if __name__ == "__main__":
    main()
