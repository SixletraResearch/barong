"""Fase 0 — tabel pembanding Qwen3-0.6B / Qwen3-1.7B / Gemma3-1B.

Model diinstansiasi dari config Hub (disimpan di configs/baselines/) dengan bobot acak:
meta device untuk hitung parameter, bobot acak bf16 nyata untuk verifikasi FLOPs dan
KV-cache secara empiris. Tidak ada bobot Qwen3/Gemma3 yang diunduh.

    .venv/bin/python -m barong.phase0.baselines            # semua, termasuk verifikasi empiris
    .venv/bin/python -m barong.phase0.baselines --no-empirical
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from barong.phase0.provenance import PROVENANCE

ROOT = Path(__file__).resolve().parents[3]
TF_ROOT = ROOT.parent / "transformers"
TF_MODELS = TF_ROOT / "src" / "transformers" / "models"
CONFIG_DIR = ROOT / "configs" / "baselines"
REPORT = ROOT / "reports" / "baselines.md"
REPORT_JSON = ROOT / "reports" / "data" / "baselines.json"

MODELS = {
    "Qwen3-0.6B": ("Qwen3-0.6B.config.json", "Qwen/Qwen3-0.6B @c1899de"),
    "Qwen3-1.7B": ("Qwen3-1.7B.config.json", "Qwen/Qwen3-1.7B @70d244c"),
    "Gemma3-1B": (
        "gemma-3-1b-pt.config.json",
        "google/gemma-3-1b-pt (gated) → salinan config dari unsloth/gemma-3-1b-pt @34a98bf",
    ),
}
CONTEXTS = [2048, 8192, 32768]
BYTES_BF16 = 2


@dataclass
class Spec:
    name: str
    n_layers: int
    d_model: int
    n_q: int
    n_kv: int
    head_dim: int
    d_ff: int
    vocab: int
    tied: bool
    norms_per_layer: int
    layer_types: list[str]
    window: int | None
    act: str
    embed_scale: bool

    @property
    def attn_proj_params(self) -> int:
        q = self.d_model * self.n_q * self.head_dim
        kv = 2 * self.d_model * self.n_kv * self.head_dim
        o = self.n_q * self.head_dim * self.d_model
        return q + kv + o

    @property
    def mlp_params(self) -> int:
        return 3 * self.d_model * self.d_ff  # gate, up, down (GLU)


def load_config(fname: str):
    raw = json.loads((CONFIG_DIR / fname).read_text())
    return AutoConfig.for_model(raw.pop("model_type"), **raw)


def spec_from_config(name: str, cfg) -> Spec:
    is_gemma = cfg.model_type.startswith("gemma3")
    layer_types = list(getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers)
    window = cfg.sliding_window if "sliding_attention" in layer_types else None
    return Spec(
        name=name,
        n_layers=cfg.num_hidden_layers,
        d_model=cfg.hidden_size,
        n_q=cfg.num_attention_heads,
        n_kv=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        d_ff=cfg.intermediate_size,
        vocab=cfg.vocab_size,
        tied=bool(cfg.tie_word_embeddings),
        norms_per_layer=4 if is_gemma else 2,
        layer_types=layer_types,
        window=window,
        act=getattr(cfg, "hidden_activation", None) or cfg.hidden_act,
        embed_scale=is_gemma,
    )


# ---------------------------------------------------------------- parameter
def analytic_params(s: Spec) -> dict[str, int]:
    out = {
        "embedding": s.vocab * s.d_model,
        "attention (q,k,v,o)": s.n_layers * s.attn_proj_params,
        "qk-norm": s.n_layers * 2 * s.head_dim,
        "mlp (gate,up,down)": s.n_layers * s.mlp_params,
        "norm layer": s.n_layers * s.norms_per_layer * s.d_model,
        "norm akhir": s.d_model,
        "lm_head (tak di-tie)": 0 if s.tied else s.vocab * s.d_model,
    }
    out["total"] = sum(out.values())
    out["non-embedding"] = out["total"] - out["embedding"] - out["lm_head (tak di-tie)"]
    return out


def bucket(name: str) -> str:
    if "embed_tokens" in name:
        return "embedding"
    if re.search(r"self_attn\.(q|k|v|o)_proj", name):
        return "attention (q,k,v,o)"
    if re.search(r"self_attn\.(q|k)_norm", name):
        return "qk-norm"
    if ".mlp." in name:
        return "mlp (gate,up,down)"
    if "layernorm" in name:
        return "norm layer"
    if name.endswith("model.norm.weight"):
        return "norm akhir"
    if name.startswith("lm_head"):
        return "lm_head (tak di-tie)"
    return "lainnya"


def meta_params(cfg) -> tuple[dict[str, int], bool]:
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    counts: dict[str, int] = {}
    for n, p in model.named_parameters():  # remove_duplicate=True → bobot ter-tie dihitung sekali
        counts[bucket(n)] = counts.get(bucket(n), 0) + p.numel()
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    counts["total"] = sum(v for k, v in counts.items())
    return counts, tied


# ---------------------------------------------------------------- FLOPs & KV
def mean_attended(L: int, window: int | None) -> float:
    """Rata-rata panjang konteks yang di-attend per token pada sekuens latih panjang L (kausal)."""
    if window is None or window >= L:
        return (L + 1) / 2
    w = window
    return (w * (w + 1) / 2 + (L - w) * w) / L


def flops_per_token(s: Spec, L: int, mode: str) -> dict[str, float]:
    """FLOPs forward per token. mode='train' (rata-rata sekuens panjang L) atau 'decode' (token ke-L)."""
    linear = 2 * (s.n_layers * (s.attn_proj_params + s.mlp_params) + s.vocab * s.d_model)
    attn = 0.0
    for lt in s.layer_types:
        w = s.window if lt == "sliding_attention" else None
        c = mean_attended(L, w) if mode == "train" else (min(L, w) if w else L)
        attn += 4 * s.n_q * s.head_dim * c  # QK^T + AV
    return {"linear": linear, "attention": attn, "forward": linear + attn}


def kv_bytes(s: Spec, L: int, sliding_cache: bool = True) -> int:
    total = 0
    for lt in s.layer_types:
        cached = L
        if sliding_cache and lt == "sliding_attention" and s.window:
            cached = min(L, s.window - 1)  # transformers DynamicSlidingWindowLayer menyimpan W-1 token
        total += 2 * s.n_kv * s.head_dim * cached * BYTES_BF16
    return total


# ---------------------------------------------------------------- verifikasi empiris
def empirical(cfg, s: Spec, T_flops: int = 128, T_kv: int = 1024) -> dict:
    from torch.utils.flop_counter import FlopCounterMode

    torch.manual_seed(0)
    t0 = time.time()
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="eager").eval()
    n_real = sum(p.numel() for p in model.parameters())
    ids = torch.randint(0, s.vocab, (1, T_flops))
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(input_ids=ids, use_cache=False)
    by_op = {str(k): v for k, v in fc.get_flop_counts()["Global"].items()}
    lin = sum(v for k, v in by_op.items() if k in ("aten.mm", "aten.addmm"))
    att = sum(v for k, v in by_op.items() if k in ("aten.bmm", "aten.baddbmm"))
    exp_lin = flops_per_token(s, T_flops, "train")["linear"] * T_flops
    exp_att = s.n_layers * 4 * s.n_q * s.head_dim * T_flops * T_flops  # eager menghitung matriks penuh T×T

    model.config._attn_implementation = "sdpa"
    model.set_attn_implementation("sdpa")
    ids = torch.randint(0, s.vocab, (1, T_kv))
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    kv_real = sum(
        layer.keys.numel() * layer.keys.element_size() + layer.values.numel() * layer.values.element_size()
        for layer in cache.layers
    )
    res = {
        "params_real_bf16": n_real,
        "flops_T": T_flops,
        "flops_linear_counted": lin,
        "flops_linear_expected": exp_lin,
        "flops_attn_counted": att,
        "flops_attn_expected_full_square": exp_att,
        "kv_T": T_kv,
        "kv_bytes_counted": kv_real,
        "kv_bytes_expected": kv_bytes(s, T_kv),
        "seconds": round(time.time() - t0, 1),
    }
    del model, out, cache
    gc.collect()
    return res


# ---------------------------------------------------------------- bukti dari kode
EVIDENCE = [
    # (id, file relatif ke models/, regex, keterangan)
    ("q_rms_w", "qwen3/modeling_qwen3.py", r"return self\.weight \* hidden_states", "Qwen3 RMSNorm: w·x̂"),
    (
        "q_rms_init",
        "qwen3/modeling_qwen3.py",
        r"nn\.Parameter\(torch\.ones\(hidden_size\)\)",
        "Qwen3 RMSNorm w init 1",
    ),
    (
        "g_rms_w",
        "gemma3/modeling_gemma3.py",
        r"output \* \(1\.0 \+ self\.weight\.float\(\)\)",
        "Gemma3 RMSNorm: (1+w)·x̂ di fp32",
    ),
    ("g_rms_init", "gemma3/modeling_gemma3.py", r"nn\.Parameter\(torch\.zeros\(dim\)\)", "Gemma3 RMSNorm w init 0"),
    (
        "q_prenorm",
        "qwen3/modeling_qwen3.py",
        r"self\.post_attention_layernorm = Qwen3RMSNorm",
        "Qwen3: 2 norm/layer (pre-attn, pre-MLP)",
    ),
    (
        "q_no_sandwich",
        "qwen3/modeling_qwen3.py",
        r"pre_feedforward_layernorm",
        "Qwen3 tidak punya norm sandwich (harus TIDAK ditemukan)",
    ),
    (
        "g_sandwich",
        "gemma3/modeling_gemma3.py",
        r"self\.post_feedforward_layernorm = Gemma3RMSNorm",
        "Gemma3: 4 norm/layer (sandwich)",
    ),
    (
        "g_postattn",
        "gemma3/modeling_gemma3.py",
        r"hidden_states = self\.post_attention_layernorm\(hidden_states\)\n\s*hidden_states = residual \+ hidden_states",
        "Gemma3: norm pada keluaran attention sebelum residual",
    ),
    (
        "q_qknorm",
        "qwen3/modeling_qwen3.py",
        r"self\.q_norm = Qwen3RMSNorm\(self\.head_dim",
        "Qwen3 QK-norm per head (head_dim)",
    ),
    ("q_qknorm_rope", "qwen3/modeling_qwen3.py", r"query_states = self\.q_norm\(", "Qwen3 QK-norm sebelum RoPE"),
    (
        "g_qknorm",
        "gemma3/modeling_gemma3.py",
        r"self\.q_norm = Gemma3RMSNorm\(dim=config\.head_dim",
        "Gemma3 QK-norm per head (head_dim)",
    ),
    (
        "g_qknorm_rope",
        "gemma3/modeling_gemma3.py",
        r"query_states = self\.q_norm\(query_states\)",
        "Gemma3 QK-norm sebelum RoPE",
    ),
    (
        "q_scale",
        "qwen3/modeling_qwen3.py",
        r"self\.scaling = self\.head_dim\*\*-0\.5",
        "Qwen3 skala attention head_dim^-0.5",
    ),
    (
        "g_scale",
        "gemma3/modeling_gemma3.py",
        r"self\.scaling = config\.query_pre_attn_scalar\*\*-0\.5",
        "Gemma3 skala query_pre_attn_scalar^-0.5",
    ),
    (
        "q_mlp",
        "qwen3/modeling_qwen3.py",
        r"self\.down_proj\(self\.act_fn\(self\.gate_proj\(x\)\) \* self\.up_proj\(x\)\)",
        "Qwen3 MLP ber-gate (GLU)",
    ),
    (
        "g_mlp",
        "gemma3/modeling_gemma3.py",
        r"self\.down_proj\(self\.act_fn\(self\.gate_proj\(x\)\) \* self\.up_proj\(x\)\)",
        "Gemma3 MLP ber-gate (GLU)",
    ),
    (
        "g_embscale",
        "gemma3/modeling_gemma3.py",
        r"embed_scale=self\.config\.hidden_size\*\*0\.5",
        "Gemma3 embedding ×√d",
    ),
    (
        "q_no_embscale",
        "qwen3/modeling_qwen3.py",
        r"embed_scale",
        "Qwen3 tanpa skala embedding (harus TIDAK ditemukan)",
    ),
    (
        "q_tied",
        "qwen3/modeling_qwen3.py",
        r'_tied_weights_keys = \{"lm_head\.weight": "model\.embed_tokens\.weight"\}',
        "Qwen3 lm_head dapat di-tie",
    ),
    (
        "g_tied",
        "gemma3/modeling_gemma3.py",
        r'_tied_weights_keys = \{"lm_head\.weight": "model\.embed_tokens\.weight"\}',
        "Gemma3 lm_head dapat di-tie",
    ),
    (
        "q_swa_off",
        "qwen3/configuration_qwen3.py",
        r"use_sliding_window: bool = False",
        "Qwen3 sliding window mati secara default",
    ),
    (
        "g_pattern",
        "gemma3/configuration_gemma3.py",
        r'"sliding_attention" if bool\(\(i \+ 1\) % self\._sliding_window_pattern\) else "full_attention"',
        "Gemma3 pola lokal:global",
    ),
    (
        "g_dualrope",
        "gemma3/configuration_gemma3.py",
        r'default_theta = \{"global": 1_000_000\.0, "local": 10_000\.0\}',
        "Gemma3 basis RoPE ganda",
    ),
    (
        "g_softcap",
        "gemma3/modeling_gemma3.py",
        r"if self\.config\.final_logit_softcapping is not None",
        "Gemma3 soft-capping logit (opsional)",
    ),
    (
        "swa_cache",
        "../cache_utils.py",
        r"Only cache the last `self\.sliding_window - 1` tokens",
        "Cache sliding menyimpan W-1 token",
    ),
]


def gather_evidence() -> dict[str, str]:
    commit = (TF_ROOT / ".git" / "HEAD").read_text().strip()
    try:
        import subprocess

        commit = subprocess.run(
            ["git", "-C", str(TF_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        pass
    ev = {"_commit": commit}
    for key, rel, pat, _ in EVIDENCE:
        path = TF_MODELS / rel
        text = path.read_text()
        m = re.search(pat, text)
        short = str(path.resolve().relative_to(TF_ROOT / "src" / "transformers"))
        ev[key] = f"`{short}:{text.count(chr(10), 0, m.start()) + 1}`" if m else "TIDAK DITEMUKAN"
    return ev


# ---------------------------------------------------------------- laporan
def fmt_m(n: float) -> str:
    return f"{n / 1e6:,.1f}M" if n >= 1e6 or n == 0 else f"{n / 1e3:,.1f}K"


def mib(b: float) -> str:
    return f"{b / 2**20:,.0f} MiB" if b < 2**30 else f"{b / 2**30:,.2f} GiB"


def build_report(specs, params, metas, emp, ev) -> str:
    names = list(specs)
    L = []
    w = L.append
    w("# Fase 0 — Baseline Qwen3 / Gemma3: parameter, FLOPs, KV-cache, perbedaan komponen, provenance\n")
    w(f"Dibuat oleh `python -m barong.phase0.baselines`. Kode transformers: commit `{ev['_commit']}` (clone lokal).")
    w("Model diinstansiasi dari config Hub dengan bobot acak; **tidak ada bobot Qwen3/Gemma3 yang diunduh**.\n")
    w("| Model | Sumber config |\n|---|---|")
    for n in names:
        w(f"| {n} | {MODELS[n][1]} |")
    w(
        "\nCatatan: repo resmi `google/gemma-3-1b-pt` gated (HTTP 401 tanpa persetujuan lisensi). Config diambil dari "
        "salinan tak-gated `unsloth/gemma-3-1b-pt`; nilainya cocok dengan Gemma 3 Technical Report (26 layer, d=1152, "
        "4 head q / 1 head KV, head_dim 256, window 512, vocab 262k). Untuk verifikasi mandiri, terima lisensi Gemma "
        "di Hub lalu bandingkan `config.json`.\n"
    )

    w("## 1. Bentuk arsitektur\n")
    w("| | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    rows = [
        ("Layer", lambda s: s.n_layers),
        ("d_model", lambda s: s.d_model),
        ("Head q / KV", lambda s: f"{s.n_q} / {s.n_kv}"),
        ("head_dim", lambda s: s.head_dim),
        ("Lebar attention (n_q·head_dim)", lambda s: s.n_q * s.head_dim),
        ("d_ff (rasio ke d)", lambda s: f"{s.d_ff} ({s.d_ff / s.d_model:.1f}×)"),
        ("Vocab", lambda s: f"{s.vocab:,}"),
        ("Aktivasi MLP", lambda s: s.act),
        (
            "Pola attention",
            lambda s: (
                "full semua layer"
                if not s.window
                else f"{s.layer_types.count('sliding_attention')} lokal (W={s.window}) : {s.layer_types.count('full_attention')} global"
            ),
        ),
        ("Embedding di-tie", lambda s: "ya" if s.tied else "tidak"),
    ]
    for label, f in rows:
        w(f"| {label} | " + " | ".join(str(f(specs[n])) for n in names) + " |")

    w("\n## 2. Parameter per komponen\n")
    w(
        'Analitik dari config; kolom "meta" = hitungan `named_parameters()` model meta-device (bobot ter-tie dihitung sekali).\n'
    )
    keys = [k for k in params[names[0]] if k not in ("total", "non-embedding")]
    w("| Komponen | " + " | ".join(f"{n} | % " for n in names) + "|\n|---|" + "---:|---:|" * len(names))
    for k in keys + ["total", "non-embedding"]:
        cells = []
        for n in names:
            v = params[n][k]
            cells.append(f"{fmt_m(v)} | {100 * v / params[n]['total']:.1f}%")
        w(f"| {k} | " + " | ".join(cells) + " |")
    w(
        "| **cek meta = analitik** | "
        + " | ".join(
            f"{'✔' if metas[n][0]['total'] == params[n]['total'] else '✘ ' + fmt_m(metas[n][0]['total'])} | "
            for n in names
        )
        + " |"
    )
    w("| lm_head ter-tie (meta) | " + " | ".join(f"{'ya' if metas[n][1] else 'tidak'} | " for n in names) + " |")
    w(
        "\nPorsi embedding Gemma3-1B ~30% dan Qwen3-0.6B ~26% dari total parameter. Sebagai ilustrasi untuk Barong "
        "(bukan keputusan): pada d=1024, vocab 32k = 33,6M parameter embedding, vocab 64k = 67,1M.\n"
    )

    w("## 3. FLOPs per token (forward)\n")
    w(
        "Rumus: linear = 2·(parameter matmul per layer × layer + V·d untuk lm_head); attention = Σ_layer 4·n_q·head_dim·c, "
        "dengan c = rata-rata panjang konteks yang di-attend (kausal; dibatasi W di layer lokal). "
        "Pelatihan ≈ 3× forward. Norm, softmax, RoPE diabaikan (<1%).\n"
    )
    w(
        "| Model | linear (GFLOP) | attn @2k | attn @8k | attn @32k | forward @2k | @8k | @32k | latih @2k | 6·N_nonemb |"
    )
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in names:
        s = specs[n]
        f = {c: flops_per_token(s, c, "train") for c in CONTEXTS}
        w(
            f"| {n} | {f[2048]['linear'] / 1e9:.2f} | "
            + " | ".join(f"{f[c]['attention'] / 1e9:.2f}" for c in CONTEXTS)
            + " | "
            + " | ".join(f"{f[c]['forward'] / 1e9:.2f}" for c in CONTEXTS)
            + f" | {3 * f[2048]['forward'] / 1e9:.2f} | {6 * params[n]['non-embedding'] / 1e9:.2f} |"
        )
    w("\nDecode (membangkitkan token ke-L, satuan GFLOP/token):\n")
    w("| Model | @2k | @8k | @32k |\n|---|---:|---:|---:|")
    for n in names:
        w(
            f"| {n} | "
            + " | ".join(f"{flops_per_token(specs[n], c, 'decode')['forward'] / 1e9:.2f}" for c in CONTEXTS)
            + " |"
        )

    w("\n## 4. KV-cache per sekuens (bf16)\n")
    w(
        "Rumus: Σ_layer 2·n_kv·head_dim·panjang_cache·2 byte; layer lokal hanya menyimpan W−1 token "
        "(perilaku `DynamicSlidingWindowLayer` transformers).\n"
    )
    w("| Model | KV per token (layer global) | @2k | @8k | @32k | @32k tanpa cache sliding |")
    w("|---|---:|---:|---:|---:|---:|")
    for n in names:
        s = specs[n]
        per_tok = 2 * s.n_kv * s.head_dim * BYTES_BF16 * s.layer_types.count("full_attention")
        w(
            f"| {n} | {per_tok / 1024:.0f} KiB | "
            + " | ".join(mib(kv_bytes(s, c)) for c in CONTEXTS)
            + f" | {mib(kv_bytes(s, 32768, sliding_cache=False))} |"
        )

    if emp:
        w("\n## 5. Verifikasi empiris (bobot acak bf16, CPU)\n")
        w(
            "FLOPs dihitung `torch.utils.flop_counter.FlopCounterMode` (attention eager → matriks T×T penuh). "
            "KV diukur dari tensor `cache.layers[*].keys/values` setelah forward T token (SDPA).\n"
        )
        w(
            "| Model | param nyata | FLOPs linear: terhitung / rumus | FLOPs attn: terhitung / rumus | KV @T: terukur / rumus | waktu |"
        )
        w("|---|---:|---:|---:|---:|---:|")
        for n, e in emp.items():
            w(
                f"| {n} | {fmt_m(e['params_real_bf16'])} | {e['flops_linear_counted'] / 1e9:.2f} / "
                f"{e['flops_linear_expected'] / 1e9:.2f} G (T={e['flops_T']}) | {e['flops_attn_counted'] / 1e9:.3f} / "
                f"{e['flops_attn_expected_full_square'] / 1e9:.3f} G | {mib(e['kv_bytes_counted'])} / "
                f"{mib(e['kv_bytes_expected'])} (T={e['kv_T']}) | {e['seconds']} s |"
            )
        skipped = [n for n in names if n not in emp]
        if skipped:
            w(
                f"\n{', '.join(skipped)}: hanya meta-device (RAM laptop tidak cukup untuk bobot nyata bersamaan); "
                "rumusnya sama dengan model lain yang sudah terverifikasi."
            )

    w("\n## 6. Perbedaan komponen (terverifikasi dari kode)\n")
    w(
        "Kolom bukti menunjuk baris di `transformers/src/transformers/` (dicari ulang dengan regex setiap skrip "
        'dijalankan; "TIDAK DITEMUKAN" pada baris *harus tidak ada* adalah hasil yang diharapkan).\n'
    )
    q, g = specs["Qwen3-0.6B"], specs["Gemma3-1B"]
    diff = [
        (
            "Norm",
            "RMSNorm, w·x̂ (w init 1)",
            "RMSNorm, (1+w)·x̂ di fp32 (w init 0)",
            f"{ev['q_rms_w']}, {ev['q_rms_init']}; {ev['g_rms_w']}, {ev['g_rms_init']}",
            "—  (detail numerik; pilih satu, tidak diablasi)",
        ),
        (
            "Posisi norm",
            "pre-norm (2/layer)",
            "sandwich: pre+post attention & MLP (4/layer)",
            f"{ev['q_prenorm']}, sandwich Qwen3: {ev['q_no_sandwich']}; {ev['g_sandwich']}, {ev['g_postattn']}",
            "§14 Posisi norm",
        ),
        (
            "QK-norm",
            "ya, RMSNorm per head, sebelum RoPE",
            "ya, RMSNorm per head, sebelum RoPE",
            f"{ev['q_qknorm']}, {ev['q_qknorm_rope']}; {ev['g_qknorm']}, {ev['g_qknorm_rope']}",
            "§14 Posisi norm (QK-norm ya/tidak)",
        ),
        (
            "Skala attention",
            "1/√head_dim",
            "1/√query_pre_attn_scalar (=256=head_dim di 1B)",
            f"{ev['q_scale']}; {ev['g_scale']}",
            "— (setara di 1B)",
        ),
        (
            "Pola attention",
            "full di semua layer (SWA mati)",
            f"5 lokal (W={g.window}) : 1 global",
            f"{ev['q_swa_off']}; {ev['g_pattern']}",
            "§14 Attention",
        ),
        (
            "RoPE",
            "satu basis θ=1e6",
            "θ global 1e6, θ lokal 1e4",
            f"{ev['g_dualrope']}",
            "ikut §14 Attention (kalau lokal:global menang)",
        ),
        ("Head KV", f"GQA {q.n_q}:{q.n_kv} (0.6B & 1.7B)", f"MQA {g.n_q}:{g.n_kv}", "config", "§14 Head KV"),
        (
            "head_dim vs d",
            f"128; n_q·hd = {q.n_q * q.head_dim} > d={q.d_model} (0.6B)",
            f"256; n_q·hd = {g.n_q * g.head_dim} < d={g.d_model}",
            "config",
            "§14 Bentuk",
        ),
        (
            "MLP",
            f"SwiGLU, d_ff = {q.d_ff / q.d_model:.0f}·d",
            f"GeGLU (gelu tanh), d_ff = {g.d_ff / g.d_model:.0f}·d",
            f"{ev['q_mlp']}; {ev['g_mlp']}",
            "§14 Aktivasi MLP, §14 Bentuk",
        ),
        (
            "Skala embedding",
            "tidak ada",
            "×√d",
            f"{ev['g_embscale']}; Qwen3: {ev['q_no_embscale']}",
            "— (terkait init/muP)",
        ),
        (
            "Tie embedding",
            "ya (config checkpoint)",
            "ya",
            f"{ev['q_tied']}; {ev['g_tied']}",
            "— (tie; wajar di model kecil)",
        ),
        (
            "Soft-capping logit",
            "tidak ada",
            "kode ada, `null` di config 1B → nonaktif",
            f"{ev['g_softcap']}",
            "— (tidak dipakai di kedua baseline)",
        ),
        ("Bias linear", "tidak", "tidak", "config `attention_bias: false`", "—"),
        ("Vocab", f"{q.vocab:,}", f"{g.vocab:,}", "config", "§14 Ukuran vocab (16k–64k)"),
        ("Cache KV lokal", "—", "W−1 token per layer lokal", f"{ev['swa_cache']}", "—"),
    ]
    w("| Komponen | Qwen3 | Gemma3-1B | Bukti | Baris ablasi Barong |\n|---|---|---|---|---|")
    for r in diff:
        w("| " + " | ".join(r) + " |")
    w(
        "\n**Ruang kandidat ablasi yang diturunkan dari tabel ini** (semuanya blok standar yang didukung llama.cpp/GGUF, §11):\n"
    )
    w("- Posisi norm: pre-norm (Qwen3) vs sandwich (Gemma3); QK-norm ya/tidak (keduanya memakai *ya*).")
    w("- Attention: full (Qwen3) vs lokal:global 5:1, W=512 (Gemma3); kandidat tambahan 3:1 dan W=256/1024.")
    w("- Head KV: GQA 2:1 (Qwen3) vs MQA (Gemma3-1B); kandidat tambahan GQA 4:1 dan MHA.")
    w("- Aktivasi MLP: SwiGLU (Qwen3) vs GeGLU (Gemma3).")
    w("- Bentuk: dalam-sempit (Qwen3-0.6B: 28×1024, attention 2×d) vs dangkal-lebar MLP (Gemma3: 26×1152, d_ff 6×).")
    w("- Vocab: 151k/262k baseline terlalu besar untuk 500M (embedding 26–30%); Barong menguji 16k–64k.\n")

    w("## 7. Provenance komponen\n")
    w(
        "Setiap komponen yang mungkin dipakai Barong dirujuk ke publikasi aslinya. Kolom terakhir: apakah sumber asli "
        "terbit sebelum Qwen3 (Apr 2025) dan Gemma 3 (Mar 2025).\n"
    )
    w("| Komponen | Sumber asli | Tahun | Rujukan | Dipakai di | Sebelum Qwen3/Gemma3 |\n|---|---|---:|---|---|:---:|")
    for comp, src, yr, ref, used, pre in PROVENANCE:
        w(f"| {comp} | {src} | {yr} | {ref} | {used} | {'ya' if pre else '**tidak**'} |")
    w(
        "\nSatu-satunya komponen yang sumber aslinya adalah laporan Gemma 3 adalah *basis RoPE berbeda untuk layer "
        "lokal vs global*. Sebagai ide/metode ia tidak dilindungi hak cipta (DECISIONS.md §4), tetapi kalau Barong "
        "memakai attention lokal:global, default yang lebih bersih secara provenance adalah satu basis RoPE untuk "
        "semua layer; basis ganda hanya diambil kalau ablasi menunjukkan keuntungan di luar noise.\n"
    )
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-empirical", action="store_true", help="lewati verifikasi dengan bobot acak nyata")
    ap.add_argument("--empirical-models", default="Qwen3-0.6B,Gemma3-1B")
    args = ap.parse_args()
    torch.set_num_threads(max(1, (torch.get_num_threads() or 8)))

    cfgs = {n: load_config(f) for n, (f, _) in MODELS.items()}
    specs = {n: spec_from_config(n, c) for n, c in cfgs.items()}
    params = {n: analytic_params(s) for n, s in specs.items()}
    metas = {n: meta_params(c) for n, c in cfgs.items()}
    emp = {}
    if not args.no_empirical:
        for n in args.empirical_models.split(","):
            print(f"[empiris] {n} ...", flush=True)
            emp[n] = empirical(cfgs[n], specs[n])
            print(json.dumps(emp[n]), flush=True)
    ev = gather_evidence()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(build_report(specs, params, metas, emp, ev))
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(
            {
                "specs": {n: asdict(s) for n, s in specs.items()},
                "params": params,
                "meta_params": {n: m[0] for n, m in metas.items()},
                "empirical": emp,
                "evidence": ev,
                "flops": {n: {c: flops_per_token(s, c, "train") for c in CONTEXTS} for n, s in specs.items()},
                "kv_bytes": {n: {c: kv_bytes(s, c) for c in CONTEXTS} for n, s in specs.items()},
            },
            indent=1,
        )
    )
    print(f"ditulis: {REPORT}")


if __name__ == "__main__":
    main()
