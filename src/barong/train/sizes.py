"""Model uji coba (DECISIONS §5): uji ukuran 25M / 50M / 100M dengan resep pemenang ablasi.

    .venv/bin/python -m barong.train.sizes --list        # config, FLOP/token, perkiraan token/detik
    .venv/bin/python -m barong.train.sizes --transfer    # keputusan transfer LR dari sapuan lr-transfer
    .venv/bin/python -m barong.train.sizes --run         # 3 ukuran × 2 seed (setelah barong.train.smoke)
    .venv/bin/python -m barong.train.sizes --report      # tulis reports/sizes.md saja
    .venv/bin/python -m barong.train.sizes --final       # model uji coba final: pemenang + token kontrol + dedup

Bentuk mengikuti pemenang tahap `shape` (d384-L8, head_dim 64) dan rasio attention pemenang tahap `kv-heads`
(n_kv_heads diturunkan dengan `ablate.kv_heads_for`). Field arsitektur lain, tokenizer, rasio data, jadwal, dan
token (300M) diambil dari spesifikasi pemenang tahap terakhir di `runs/_decisions.json`.

Aturan keputusan, ditetapkan sebelum hasil ada (2026-11-29):
- Transfer LR (dari docstring `ablate.run_lr_sweep`): muP lolos kalau LR optimum (argmin skor) sama di ketiga
  lebar sedangkan optimum SP bergeser. muP lolos → semua ukuran memakai muP (lebar dasar 256) dengan LR itu.
  Tidak lolos → parametrisasi standar; LR tiap ukuran = optimum SP pada lebar terukur yang sama, dan untuk lebar
  di luar sapuan diskalakan ∝ 1/lebar dari optimum lebar terbesar (aturan SP untuk Adam).
- Ukuran: skor = rata-rata bpb Bali Latin + aksara (2 seed). Pemenang = skor terendah; kalau ada ukuran yang
  lebih kecil dengan skor dalam 2σ (2 × simpangan antar-seed terbesar) dari pemenang, pakai ukuran terkecil
  tersebut (lebih ringan di HP, risiko menghafal lebih kecil).
"""

from __future__ import annotations

import argparse
import json
import statistics

from barong.train.ablate import DECIDED, LR, LR_SWEEP, PLAN, RUNS, SEEDS, kv_heads_for, run_one, score

# lebar × kedalaman; head_dim 64 seperti pemenang shape (d384 / 6 head)
SIZES: dict[str, dict] = {
    "25m": {"d_model": 384, "n_layers": 8, "n_heads": 6},
    "50m": {"d_model": 512, "n_layers": 12, "n_heads": 8},
    "100m": {"d_model": 768, "n_layers": 12, "n_heads": 12},
}
VOCAB = 32000
PROXY_TOK_S = 50_000  # terukur: proxy 25M di RTX 3050 Ti Laptop, konteks 1024 (reports/ablations.md)
SMOKE = RUNS / "_smoke.json"
REPORT = RUNS.parent / "reports" / "sizes.md"
EVAL_EVERY = 0.1  # evaluasi held-out tiap 10% langkah: memperlihatkan kalau model besar mulai menghafal
# keputusan pemilik 2026-11-30 (DECISIONS §15): ukuran pemenang uji ukuran, dengan token kontrol dan tanpa templat
FINAL = {"size": "50m", "data": ("ctl", "dedup")}


def winner_spec() -> dict:
    """Spesifikasi pemenang tahap terakhir rencana ablasi (tokenizer, rasio data, config, varian data)."""
    decided = json.loads(DECIDED.read_text())
    return decided[PLAN[-1][0]]["spec"]


def size_config(base_cfg: dict, size: str) -> dict:
    shape = SIZES[size]
    return {**base_cfg, **shape, "n_kv_heads": kv_heads_for(base_cfg, shape["n_heads"])}


def flops_per_token(cfg: dict, seq: int = 1024) -> float:
    """6·N (matriks non-embedding + head keluaran) + 12·L·d·T untuk attention (Kaplan et al. 2020, §2.1)."""
    import torch

    from barong.model.core import BarongConfig, BarongLM

    c = BarongConfig(vocab_size=VOCAB, max_seq_len=seq, **cfg)
    with torch.device("meta"):
        m = BarongLM(c)
    return 6 * (m.num_params(True) + c.d_model * VOCAB) + 12 * c.n_layers * c.d_model * seq


def sweep_scores() -> dict[str, dict[int, dict[float, float]]]:
    out: dict[str, dict[int, dict[float, float]]] = {}
    for param in LR_SWEEP["params"]:
        for w in LR_SWEEP["widths"]:
            for lr in LR_SWEEP["lrs"]:
                p = RUNS / f"lr-transfer__{param}-w{w}-lr{lr:g}__s1" / "result.json"
                if p.exists():
                    out.setdefault(param, {}).setdefault(w, {})[lr] = score(json.loads(p.read_text()))
    return out


def decide_transfer(scores: dict[str, dict[int, dict[float, float]]] | None = None) -> dict:
    """Aturan transfer LR (lihat docstring modul). Mengembalikan parametrisasi, LR per ukuran, dan alasannya."""
    scores = sweep_scores() if scores is None else scores
    n_lr = len(LR_SWEEP["lrs"])
    for param in LR_SWEEP["params"]:
        widths = scores.get(param, {})
        if len(widths) < len(LR_SWEEP["widths"]) or any(len(v) < n_lr for v in widths.values()):
            raise RuntimeError(f"sapuan lr-transfer {param} belum lengkap")
    opt = {p: {w: min(v, key=v.get) for w, v in scores[p].items()} for p in LR_SWEEP["params"]}
    mup_same, sp_same = len(set(opt["mup"].values())) == 1, len(set(opt["sp"].values())) == 1
    fmt = {p: ", ".join(f"{w}:{lr:g}" for w, lr in sorted(o.items())) for p, o in opt.items()}
    if mup_same and not sp_same:
        lr = next(iter(opt["mup"].values()))
        return {
            "param": "mup",
            "lr": dict.fromkeys(SIZES, lr),
            "reason": f"muP lolos: optimum sama di semua lebar ({fmt['mup']}), SP bergeser ({fmt['sp']})",
        }
    widest = max(opt["sp"])
    lrs = {k: opt["sp"].get(s["d_model"], opt["sp"][widest] * widest / s["d_model"]) for k, s in SIZES.items()}
    why = "muP tidak lolos" if not mup_same else "SP juga tidak bergeser, pakai standar"
    return {"param": "sp", "lr": lrs, "reason": f"{why}: optimum muP ({fmt['mup']}), SP ({fmt['sp']})"}


def micro_for(size: str) -> int:
    """Micro-batch terbesar yang lolos uji asap (konteks 1024). 25M: 4, sama dengan proxy ablasi."""
    if size == "25m":
        return 4
    recs = [r for r in json.loads(SMOKE.read_text()) if r["size"] == size and r["seq"] == 1024 and r.get("ok")]
    if not recs:
        raise RuntimeError(f"belum ada uji asap yang lolos untuk {size}: jalankan `python -m barong.train.smoke`")
    return max(r["micro"] for r in recs)


def size_spec(size: str, transfer: dict, extra_data: tuple[str, ...] = ()) -> dict:
    spec = winner_spec()
    cfg = size_config(spec["config"], size)
    if transfer["param"] == "mup":
        cfg["mup_base_width"] = LR_SWEEP["mup_base"]
    spec = {**spec, "config": cfg}
    if extra_data:
        spec["data"] = sorted(set(spec.get("data", [])) | set(extra_data))
    if transfer["lr"][size] != LR:
        spec["lr"] = transfer["lr"][size]
    return spec


def decide_size(results: dict[str, list[dict]]) -> tuple[str, str]:
    """Aturan ukuran (lihat docstring modul). results: ukuran → daftar result.json per seed."""
    mean = {k: statistics.mean(score(r) for r in rs) for k, rs in results.items()}
    sd = max(statistics.stdev([score(r) for r in rs]) if len(rs) > 1 else 0.0 for rs in results.values())
    best = min(mean, key=mean.get)
    order = list(SIZES)
    for k in order[: order.index(best)]:
        if k in mean and mean[k] - mean[best] <= 2 * sd:
            return k, f"{best} terbaik, tapi {k} hanya {mean[k] - mean[best]:.4f} bpb lebih buruk ≤ 2σ {2 * sd:.4f}"
    return best, f"{best} terbaik (2σ {2 * sd:.4f})"


def write_report(transfer: dict | None = None) -> None:
    L = ["# Uji ukuran model uji coba (DECISIONS §5)\n"]
    L.append(
        "Dibangkitkan oleh `python -m barong.train.sizes`. Resep pemenang ablasi (`reports/ablations.md`), 300M token, "
        "konteks 1024, 2 seed. bpb held-out; **Skor** = rata-rata bpb Bali Latin dan aksara. Aturan keputusan ada di "
        "docstring `src/barong/train/sizes.py` (ditetapkan sebelum hasil ada).\n"
    )
    if transfer:
        L.append(f"**Transfer LR:** {transfer['param']} — {transfer['reason']}.\n")
    L.append("| Ukuran | Param | Seed | bpb Bali Latin | bpb Bali aksara | bpb Indonesia | Skor | Jam/run |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    results = {}
    for k in SIZES:
        rs = [json.loads(p.read_text()) for s in SEEDS if (p := RUNS / f"size__{k}__s{s}" / "result.json").exists()]
        if not rs:
            continue
        results[k] = rs

        def ms(xs):
            return f"{statistics.mean(xs):.4f}" + (f" ± {statistics.stdev(xs):.4f}" if len(xs) > 1 else "")

        L.append(
            f"| {k} | {rs[0]['params'] / 1e6:.1f}M | {len(rs)} | {ms([r['bpb']['ban_latin'] for r in rs])} | "
            f"{ms([r['bpb']['ban_aksara'] for r in rs])} | {ms([r['bpb']['ind'] for r in rs])} | "
            f"{ms([score(r) for r in rs])} | {statistics.mean(r['train_hours'] for r in rs):.2f} |"
        )
    if len(results) == len(SIZES) and all(len(v) == len(SEEDS) for v in results.values()):
        winner, why = decide_size(results)
        L.append(f"\n**Keputusan:** {winner} — {why}.")
    fin = [
        json.loads(p.read_text())
        for s in SEEDS
        if (p := RUNS / f"final__{FINAL['size']}__s{s}" / "result.json").exists()
    ]
    if fin:
        sc = [score(r) for r in fin]
        L.append(f"\n## Model final: {FINAL['size']} + {' + '.join(FINAL['data'])}\n")
        L.append(
            f"{len(fin)} seed, skor {statistics.mean(sc):.4f}"
            + (f" ± {statistics.stdev(sc):.4f}" if len(sc) > 1 else "")
            + f"; bpb Latin {statistics.mean(r['bpb']['ban_latin'] for r in fin):.4f}, aksara "
            f"{statistics.mean(r['bpb']['ban_aksara'] for r in fin):.4f}, Indonesia "
            f"{statistics.mean(r['bpb']['ind'] for r in fin):.4f}. Held-out dinilai dengan prefiks token kontrol sebagai "
            "konteks (tidak ikut dinilai), sama seperti tahap `control-tokens` ablasi; set held-out tidak dibersihkan dari "
            "templat, jadi model tanpa templat sedikit dirugikan. Pembanding yang adil: data uji terkunci "
            "(`reports/evaluasi-barong-uji-50m-final.md`, `reports/baselines_bpb.md`)."
        )
    REPORT.write_text("\n".join(L) + "\n")


def run_sweep(extra_data: tuple[str, ...] = ()) -> None:
    transfer = decide_transfer()
    print(f"[ukuran] transfer LR: {transfer}", flush=True)
    for seed in SEEDS:  # seed dulu: setelah putaran pertama ketiga ukuran sudah punya satu angka
        for k in SIZES:
            run_one(f"size__{k}__s{seed}", size_spec(k, transfer, extra_data), seed, micro_for(k), EVAL_EVERY)
            write_report(transfer)
    print(f"[ukuran] selesai: {REPORT}", flush=True)


def run_final() -> None:
    transfer = decide_transfer()
    k = FINAL["size"]
    for seed in SEEDS:
        run_one(f"final__{k}__s{seed}", size_spec(k, transfer, FINAL["data"]), seed, micro_for(k), EVAL_EVERY)
        write_report(transfer)
    print(f"[final] selesai: {REPORT}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--transfer", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--with-ctl", action="store_true", help="latih dengan token kontrol (DECISIONS §15 butir 9)")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.list:
        base = winner_spec()["config"]
        ref = flops_per_token(size_config(base, "25m"))
        for k in SIZES:
            cfg = size_config(base, k)
            f = flops_per_token(cfg)
            print(f"{k:5s} {json.dumps(cfg)}  FLOP/token {f / 1e6:.0f}M  ±{PROXY_TOK_S * ref / f / 1e3:.0f}k token/s")
    if a.transfer:
        print(json.dumps(decide_transfer(), indent=1, ensure_ascii=False))
    if a.run:
        run_sweep(("ctl",) if a.with_ctl else ())
    if a.final:
        run_final()
    if a.report:
        write_report()


if __name__ == "__main__":
    main()
