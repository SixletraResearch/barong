"""Runner ablasi Fase 3 (DECISIONS §14): satu faktor per run, ≥2 seed, anggaran token tetap.

    .venv/bin/python -m barong.train.ablate --plan                  # semua tahap berurutan, tanpa ditunggui
    .venv/bin/python -m barong.train.ablate --sweep lr-transfer     # SP vs muP di 3 lebar (setelah --plan)
    .venv/bin/python -m barong.train.ablate --report                # tulis reports/ablations.md saja

Pencarian koordinat bertahap: faktor diurutkan dari dampak terbesar (tokenizer dan data dulu, PROMPT.md).
Pemenang tiap tahap menjadi baseline tahap berikutnya. Aturan keputusan yang ditetapkan sebelum melihat hasil:
skor = rata-rata bpb Bali Latin dan Bali aksara (keduanya juga dilaporkan terpisah; untuk tahap Kawi dihitung
pada held-out tanpa dokumen Kawi, §9); opsi lain mengalahkan opsi standar hanya kalau skornya lebih rendah
> 2× simpangan antar-seed terbesar; kalau tidak, opsi standar dipakai (lebih mudah diekspor ke GGUF, §13).

Setiap run adalah proses terpisah (`barong.train.proxy`), bisa dilanjutkan dari checkpoint, dan run dengan
spesifikasi identik (tokenizer, rasio, config, varian data, LR, jadwal, token, seed) dipakai ulang lintas tahap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
REPORT = ROOT / "reports" / "ablations.md"
DECIDED = RUNS / "_decisions.json"
SEEDS = [1, 2]
TOKENS = 3e8
LR = 2e-3
BASE = {"tokenizer": "bpe-32k", "bali_ratio": 0.3, "schedule": "wsd", "config": {}}
# (tahap, opsi standar, {opsi: override}). "tokenizer" "@type-…" diganti jenis pemenang; "data_add" menambah
# komponen varian data (barong.train.variants) ke baseline.
PLAN: list[tuple[str, str, dict[str, dict]]] = [
    ("tokenizer-type", "bpe-32k", {"bpe-32k": {"tokenizer": "bpe-32k"}, "unigram-32k": {"tokenizer": "unigram-32k"}}),
    (
        "vocab-size",
        "32k",
        {
            "16k": {"tokenizer": "@type-16k"},
            "32k": {"tokenizer": "@type-32k"},
            "48k": {"tokenizer": "@type-48k"},
            "64k": {"tokenizer": "@type-64k"},
        },
    ),
    (
        "data-ratio",
        "30:70",
        {"30:70": {"bali_ratio": 0.3}, "50:50": {"bali_ratio": 0.5}, "70:30": {"bali_ratio": 0.7}},
    ),
    (
        "kv-heads",
        "gqa-2:1",
        {
            "gqa-2:1": {"config": {"n_kv_heads": 3}},
            "mha": {"config": {"n_kv_heads": 6}},
            "mqa": {"config": {"n_kv_heads": 1}},
        },
    ),
    (
        "activation",
        "swiglu",
        {"swiglu": {"config": {"activation": "swiglu"}}, "geglu": {"config": {"activation": "geglu"}}},
    ),
    (
        "norm",
        "pre+qk",
        {
            "pre+qk": {"config": {"norm_position": "pre", "qk_norm": True}},
            "sandwich+qk": {"config": {"norm_position": "sandwich", "qk_norm": True}},
            "pre-tanpa-qk": {"config": {"norm_position": "pre", "qk_norm": False}},
        },
    ),
    (
        "attention",
        "full",
        {
            "full": {"config": {"local_window": 0, "local_global_ratio": 0}},
            "lokal3:1-w256": {"config": {"local_window": 256, "local_global_ratio": 3}},
            "lokal5:1-w256": {"config": {"local_window": 256, "local_global_ratio": 5}},
        },
    ),
    # bentuk: parameter non-embedding ≈ sama (±10%); embedding ikut berubah dengan d. Jumlah head genap agar
    # rasio GQA pemenang tahap kv-heads tetap berlaku (head_dim 80 / 64 / 56); n_kv_heads diturunkan otomatis.
    (
        "shape",
        "d384-L8",
        {
            "d384-L8": {"config": {"d_model": 384, "n_layers": 8, "n_heads": 6}},
            "d320-L12": {"config": {"d_model": 320, "n_layers": 12, "n_heads": 4}},
            "d448-L6": {"config": {"d_model": 448, "n_layers": 6, "n_heads": 8}},
        },
    ),
    ("lr-schedule", "wsd", {"wsd": {"schedule": "wsd"}, "cosine": {"schedule": "cosine"}}),
    # faktor data (§3, §9, §4.4, §2)
    ("control-tokens", "tanpa", {"tanpa": {}, "dengan": {"data_add": "ctl"}}),
    ("kawi", "dengan", {"dengan": {}, "tanpa": {"data_add": "nokawi"}}),
    ("dwiskrip", "tanpa", {"tanpa": {}, "dengan": {"data_add": "dwiskrip"}}),
    ("bali-epochs", "penuh", {"penuh": {}, "50%-unik": {"data_add": "bali50"}, "25%-unik": {"data_add": "bali25"}}),
]
METRIC = {"kawi": ("ban_latin_nk", "ban_aksara_nk")}  # tahap dengan metrik khusus (bpb_extra)
LR_SWEEP = {
    "widths": [256, 384, 512],
    "lrs": [1e-3, 2e-3, 4e-3, 8e-3],
    "params": ["sp", "mup"],
    "tokens": 1e8,
    "mup_base": 256,
}


def kv_heads_for(base_cfg: dict, n_heads: int) -> int:
    """n_kv_heads untuk jumlah head baru dengan jenis attention pemenang tahap kv-heads: MQA tetap 1 KV head,
    MHA tetap = n_heads, GQA mempertahankan rasio head per KV head."""
    h0, kv0 = base_cfg.get("n_heads", 6), base_cfg.get("n_kv_heads", 3)
    if kv0 == 1:
        return 1
    if (n_heads * kv0) % h0 or n_heads % (n_heads * kv0 // h0):
        raise ValueError(f"{n_heads} head tidak bisa mempertahankan rasio attention {h0}:{kv0}")
    return n_heads * kv0 // h0


def sweep_config(base_cfg: dict, width: int) -> dict:
    heads = width // 64
    return {**base_cfg, "d_model": width, "n_heads": heads, "n_kv_heads": kv_heads_for(base_cfg, heads)}


def merge_spec(base: dict, ov: dict, tok_type: str) -> dict:
    spec = {
        **base,
        **{k: v for k, v in ov.items() if k not in ("config", "data_add")},
        "config": {**base["config"], **ov.get("config", {})},
    }
    oc = ov.get("config", {})
    if "n_heads" in oc and "n_kv_heads" not in oc:
        spec["config"]["n_kv_heads"] = kv_heads_for(base["config"], oc["n_heads"])
    if spec["tokenizer"].startswith("@type"):
        spec["tokenizer"] = spec["tokenizer"].replace("@type", tok_type)
    data = set(base.get("data", [])) | ({ov["data_add"]} if ov.get("data_add") else set())
    spec.pop("data", None)
    if data:
        spec["data"] = sorted(data)
    for k, default in (("lr", LR), ("tokens", TOKENS)):  # nilai default tidak disimpan → kunci run lama tetap sama
        if spec.get(k) == default:
            spec.pop(k)
    return spec


def spec_key(spec: dict, seed: int) -> str:
    payload = {**spec, "seed": seed, "tokens": spec.get("tokens", TOKENS)}
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def run_one(name: str, spec: dict, seed: int, micro: int = 4, eval_every: float = 0.0) -> dict:
    """`micro` (sekuens per micro-batch) dan `eval_every` (fraksi langkah antar-evaluasi held-out) tidak masuk
    spesifikasi: batch efektif tetap 65.536 token, jadi kunci pakai-ulang run lama tidak berubah."""
    out = RUNS / name / "result.json"
    if out.exists():
        return json.loads(out.read_text())
    key = spec_key(spec, seed)
    for p in RUNS.glob("*__*__s*/result.json"):  # pakai ulang run identik dari tahap lain
        r = json.loads(p.read_text())
        if r.get("spec_key") == key:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({**r, "reused_from": r.get("reused_from") or p.parent.name}, indent=1))
            return r
    cmd = [
        sys.executable,
        "-m",
        "barong.train.proxy",
        "--name",
        name,
        "--tokenizer",
        spec["tokenizer"],
        "--bali-ratio",
        str(spec["bali_ratio"]),
        "--config",
        json.dumps(spec["config"]),
        "--schedule",
        spec["schedule"],
        "--tokens",
        str(spec.get("tokens", TOKENS)),
        "--lr",
        str(spec.get("lr", LR)),
        "--data-variant",
        "+".join(spec.get("data", [])) or "base",
        "--seed",
        str(seed),
        "--log-every",
        "200",
    ]
    if micro != 4:
        cmd += ["--micro", str(micro)]
    if eval_every:
        cmd += ["--eval-every", str(eval_every)]
    print(f"[ablasi] {name}", flush=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    try:
        subprocess.run(cmd, check=True, env=env, cwd=ROOT)
    except subprocess.CalledProcessError as e:
        if e.returncode == 143:  # dihentikan rapi (scripts/ablasi.sh stop); checkpoint sudah disimpan
            print("[ablasi] dihentikan; jalankan `scripts/ablasi.sh start` untuk melanjutkan", flush=True)
            sys.exit(143)
        raise
    r = json.loads(out.read_text())
    r["spec_key"], r["spec"] = key, spec
    out.write_text(json.dumps(r, indent=1))
    return r


def score(r: dict, keys: tuple[str, str] = ("ban_latin", "ban_aksara")) -> float:
    b = {**r["bpb"], **r.get("bpb_extra", {})}
    return (b[keys[0]] + b[keys[1]]) / 2


def decide(stage: str, standard: str, results: dict[str, list[dict]]) -> tuple[str, str]:
    keys = METRIC.get(stage, ("ban_latin", "ban_aksara"))
    sc = {o: [score(r, keys) for r in rs] for o, rs in results.items()}
    mean = {o: statistics.mean(v) for o, v in sc.items()}
    sd = {o: (statistics.stdev(v) if len(v) > 1 else 0.0) for o, v in sc.items()}
    best = min(mean, key=mean.get)
    if best == standard:
        return standard, f"{standard} terbaik"
    gap = mean[standard] - mean[best]
    thr = 2 * max(sd[best], sd[standard])
    if gap > thr:
        return best, f"{best} lebih baik {gap:.4f} bpb > 2σ {thr:.4f}"
    return standard, f"{best} lebih baik {gap:.4f} bpb ≤ 2σ {thr:.4f} → dalam noise, pakai standar {standard}"


def run_plan() -> dict:
    decided = json.loads(DECIDED.read_text()) if DECIDED.exists() else {}
    base, tok_type = dict(BASE), "bpe"
    for stage, standard, options in PLAN:
        results = {}
        for opt, ov in options.items():
            spec = merge_spec(base, ov, tok_type)
            results[opt] = [run_one(f"{stage}__{opt}__s{s}", spec, s) for s in SEEDS]
            write_report(decided)
        if stage in METRIC:  # metrik tambahan (mis. bpb tanpa Kawi) dihitung dari model.pt
            from barong.train.evalx import extra_eval

            for opt in options:
                for s in SEEDS:
                    extra_eval(RUNS / f"{stage}__{opt}__s{s}", device="cuda")
            results = {
                o: [json.loads((RUNS / f"{stage}__{o}__s{s}" / "result.json").read_text()) for s in SEEDS]
                for o in options
            }
        winner, why = decide(stage, standard, results)
        decided[stage] = {"winner": winner, "reason": why, "spec": merge_spec(base, options[winner], tok_type)}
        DECIDED.write_text(json.dumps(decided, indent=1, ensure_ascii=False))
        base = decided[stage]["spec"]
        if stage == "tokenizer-type":
            tok_type = base["tokenizer"].split("-")[0]
        write_report(decided)
        print(f"[ablasi] {stage}: {why}", flush=True)
    return base


def run_lr_sweep() -> None:
    """Transfer LR (§13/§14): sapuan LR di 3 lebar, parametrisasi standar vs muP. Satu seed, 100M token.
    muP lolos kalau LR optimum sama di ketiga lebar sedangkan SP bergeser."""
    decided = json.loads(DECIDED.read_text()) if DECIDED.exists() else {}
    base = decided[PLAN[-1][0]]["spec"] if PLAN[-1][0] in decided else dict(BASE)
    for param in LR_SWEEP["params"]:
        for w in LR_SWEEP["widths"]:
            cfg = sweep_config(base["config"], w)
            if param == "mup":
                cfg["mup_base_width"] = LR_SWEEP["mup_base"]
            for lr in LR_SWEEP["lrs"]:
                spec = {**base, "config": cfg, "lr": lr, "tokens": LR_SWEEP["tokens"]}
                run_one(f"lr-transfer__{param}-w{w}-lr{lr:g}__s1", spec, 1)
                write_report()


def _ms(xs: list[float]) -> str:
    m = statistics.mean(xs)
    return f"{m:.4f} ± {statistics.stdev(xs):.4f}" if len(xs) > 1 else f"{m:.4f}"


def write_report(decided: dict | None = None) -> None:
    decided = decided if decided is not None else (json.loads(DECIDED.read_text()) if DECIDED.exists() else {})
    L = [
        "# Fase 3 — Ablasi proxy\n",
        (
            "Dibangkitkan oleh `python -m barong.train.ablate`. Proxy ±25M parameter (baseline: d 384, 8 layer, 6/3 head, "
            "SwiGLU, pre-norm + QK-norm, full attention, BPE-32k), konteks 1024, **300M token per run**, rasio "
            "Bali:Indonesia 30:70 (≈3,4 epoch Bali), LR puncak 2e-3 WSD (warmup 2%, decay 20%), AdamW β 0,9/0,95, wd 0,1, "
            "bf16, RTX 3050 Ti Laptop 4 GB, ±1,7 jam/run. bpb = bits per byte pada held-out Barong (lebih rendah lebih "
            "baik). **Skor** = rata-rata bpb Bali Latin dan Bali aksara (tahap Kawi: held-out tanpa dokumen Kawi). Opsi "
            "menggantikan standar hanya bila skornya lebih rendah > 2× simpangan antar-seed terbesar. Pemenang tiap tahap "
            "menjadi baseline tahap berikutnya.\n"
        ),
    ]
    for stage, standard, options in PLAN:
        rows = []
        for opt in options:
            rs = [json.loads(p.read_text()) for p in sorted(RUNS.glob(f"{stage}__{opt}__s*/result.json"))]
            if rs:
                rows.append((opt, rs))
        if not rows:
            continue
        keys = METRIC.get(stage, ("ban_latin", "ban_aksara"))
        L.append(f"## {stage} (standar: {standard})\n")
        L.append("| Opsi | Seed | bpb Bali Latin | bpb Bali aksara | bpb Indonesia | Skor | Param | Jam/run |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for opt, rs in rows:
            sc = [score(r, keys) for r in rs if all(k in {**r["bpb"], **r.get("bpb_extra", {})} for k in keys)]
            L.append(
                f"| {opt} | {len(rs)} | {_ms([r['bpb']['ban_latin'] for r in rs])} | "
                f"{_ms([r['bpb']['ban_aksara'] for r in rs])} | {_ms([r['bpb']['ind'] for r in rs])} | "
                f"{_ms(sc) if sc else '—'} | {rs[0]['params'] / 1e6:.1f}M | "
                f"{statistics.mean(r['train_hours'] for r in rs):.2f} |"
            )
        if stage in decided:
            L.append(f"\n**Keputusan:** {decided[stage]['winner']} — {decided[stage]['reason']}.")
        L.append("")
    sweep = sorted(RUNS.glob("lr-transfer__*__s1/result.json"))
    if sweep:
        L.append("## lr-transfer (SP vs muP, 100M token, 1 seed)\n")
        L.append("| Parametrisasi | Lebar | " + " | ".join(f"LR {lr:g}" for lr in LR_SWEEP["lrs"]) + " | LR optimum |")
        L.append("|---|---:|" + "---:|" * (len(LR_SWEEP["lrs"]) + 1))
        for param in LR_SWEEP["params"]:
            for w in LR_SWEEP["widths"]:
                scores = {}
                for lr in LR_SWEEP["lrs"]:
                    p = RUNS / f"lr-transfer__{param}-w{w}-lr{lr:g}__s1" / "result.json"
                    if p.exists():
                        scores[lr] = score(json.loads(p.read_text()))
                cells = [f"{scores[lr]:.4f}" if lr in scores else "—" for lr in LR_SWEEP["lrs"]]
                best = f"{min(scores, key=scores.get):g}" if scores else "—"
                L.append(f"| {param} | {w} | " + " | ".join(cells) + f" | {best} |")
        L.append("")
    L.append("## Belum dijadwalkan\n")
    L.append(
        "Panjang konteks (2048 vs 4096 relevan di skala final; proxy 4 GB terbatas 1024) dan constrained decoding "
        "aksara (dinilai di Fase 5). Epoch Bali 1 dan 2 tidak bisa diuji di anggaran proxy ini karena 300M token × 30% "
        "sudah ≈3,4 epoch dari seluruh data Bali; tahap `bali-epochs` menguji arah sebaliknya (lebih banyak "
        "pengulangan dengan subset unik 50%/25%).\n"
    )
    REPORT.write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--sweep", default="")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.plan:
        run_plan()
    if a.sweep == "lr-transfer":
        run_lr_sweep()
    write_report()
    print(f"ditulis: {REPORT}")


if __name__ == "__main__":
    main()
