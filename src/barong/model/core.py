"""Model Barong: transformer decoder-only, PyTorch murni, ditulis sendiri.

Semua pilihan arsitektur yang diablasi di DECISIONS §14 adalah field `BarongConfig`. Komponen dan sumber
aslinya ada di tabel provenance (reports/baselines.md §7). Modul ini dipakai untuk model proxy Fase 3 dan
menjadi inti `modeling_barong.py` di Fase 4.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class BarongConfig:
    vocab_size: int = 32000
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 3  # = n_heads → MHA; 1 → MQA; di antaranya → GQA
    head_dim: int | None = None  # default d_model // n_heads
    d_ff: int | None = None  # default ≈ 8/3·d (anggaran parameter setara MLP 4·d tanpa gate), kelipatan 64
    activation: str = "swiglu"  # "swiglu" | "geglu"
    norm_position: str = "pre"  # "pre" | "sandwich"
    qk_norm: bool = True
    rope_theta: float = 10000.0
    local_window: int = 0  # 0 → semua layer full attention
    local_global_ratio: int = 0  # mis. 3 → pola [lokal, lokal, lokal, global] berulang
    max_seq_len: int = 1024
    tie_embeddings: bool = True
    norm_eps: float = 1e-6
    init_std: float = 0.02
    pad_token_id: int = 0
    mup_base_width: int = 0  # >0 → muP (Yang et al. 2022) relatif terhadap lebar dasar ini; 0 → parametrisasi standar
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.d_model // self.n_heads
        if self.d_ff is None:
            self.d_ff = int(round(8 * self.d_model / 3 / 64)) * 64
        assert self.n_heads % self.n_kv_heads == 0, "n_heads harus kelipatan n_kv_heads"
        assert self.activation in ("swiglu", "geglu") and self.norm_position in ("pre", "sandwich")

    def is_local(self, layer: int) -> bool:
        if not self.local_window or not self.local_global_ratio:
            return False
        return (layer + 1) % (self.local_global_ratio + 1) != 0

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    """Zhang & Sennrich 2019. Dihitung di float32, skala w (init 1)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.scale.float()).to(x.dtype)


def rope_tables(seq_len: int, dim: int, theta: float, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Su et al. 2021. Frekuensi per pasangan dimensi; dikembalikan cos/sin [seq, dim/2]."""
    inv = theta ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    ang = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv)
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]. Pasangan (paruh pertama, paruh kedua) dirotasi sebesar sudut posisi."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2].float(), x[..., d2:].float()
    c, s = cos[None, None], sin[None, None]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: BarongConfig, local: bool):
        super().__init__()
        self.cfg, self.local = cfg, local
        h, kv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, h * hd, bias=False)
        self.wkv = nn.Linear(cfg.d_model, 2 * kv * hd, bias=False)
        self.wo = nn.Linear(h * hd, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(hd, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(hd, cfg.norm_eps) if cfg.qk_norm else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor | None):
        b, t, _ = x.shape
        cfg = self.cfg
        q = self.wq(x).view(b, t, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        k, v = self.wkv(x).view(b, t, 2, cfg.n_kv_heads, cfg.head_dim).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        gqa = cfg.n_heads != cfg.n_kv_heads
        if self.local and mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))


class GatedMLP(nn.Module):
    """GLU (Dauphin et al. 2017) dengan SiLU/GELU-tanh (Shazeer 2020): down(act(gate·x) ⊙ up·x)."""

    def __init__(self, cfg: BarongConfig):
        super().__init__()
        self.w_in = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)  # [gate | up] dalam satu matriks
        self.w_out = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.act = F.silu if cfg.activation == "swiglu" else (lambda z: F.gelu(z, approximate="tanh"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(self.act(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: BarongConfig, layer: int):
        super().__init__()
        self.cfg = cfg
        self.attn = Attention(cfg, cfg.is_local(layer))
        self.mlp = GatedMLP(cfg)
        self.norm_attn_in = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.norm_mlp_in = RMSNorm(cfg.d_model, cfg.norm_eps)
        sandwich = cfg.norm_position == "sandwich"  # Ding et al. 2021
        self.norm_attn_out = RMSNorm(cfg.d_model, cfg.norm_eps) if sandwich else None
        self.norm_mlp_out = RMSNorm(cfg.d_model, cfg.norm_eps) if sandwich else None

    def forward(self, x, cos, sin, mask):
        a = self.attn(self.norm_attn_in(x), cos, sin, mask)
        x = x + (self.norm_attn_out(a) if self.norm_attn_out is not None else a)
        m = self.mlp(self.norm_mlp_in(x))
        return x + (self.norm_mlp_out(m) if self.norm_mlp_out is not None else m)


class BarongLM(nn.Module):
    def __init__(self, cfg: BarongConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm_out = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:  # Press & Wolf 2017
            self.lm_head.weight = self.embed.weight
        cos, sin = rope_tables(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._masks: dict[tuple[int, str], torch.Tensor] = {}
        self.reset_parameters()

    def reset_parameters(self):
        std = self.cfg.init_std
        for name, p in self.named_parameters():
            if p.dim() == 2:
                # proyeksi keluaran residual diskalakan 1/√(2L) supaya varians residual stabil (GPT-2)
                s = std / math.sqrt(2 * self.cfg.n_layers) if name.endswith(("wo.weight", "w_out.weight")) else std
                if self.cfg.mup_base_width and not name.startswith("embed."):
                    s = s / math.sqrt(self.width_mult)  # muP: matriks tersembunyi ∝ 1/√lebar
                nn.init.normal_(p, mean=0.0, std=s)

    @property
    def width_mult(self) -> float:
        return self.cfg.d_model / self.cfg.mup_base_width if self.cfg.mup_base_width else 1.0

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n - self.embed.weight.numel() if non_embedding else n

    def _local_mask(self, t: int, device) -> torch.Tensor:
        key = (t, str(device))
        if key not in self._masks:
            i = torch.arange(t, device=device)
            d = i[:, None] - i[None, :]
            self._masks[key] = (d >= 0) & (d < self.cfg.local_window)
        return self._masks[key]

    def hidden_states(self, idx: torch.Tensor) -> torch.Tensor:
        """Keadaan tersembunyi akhir (sesudah norm_out), sebelum lm_head. Dipakai fine-tuning untuk menghitung logit
        hanya di posisi yang dinilai."""
        t = idx.shape[1]
        x = self.embed(idx)
        cos, sin = self.rope_cos[:t], self.rope_sin[:t]
        mask = self._local_mask(t, idx.device) if self.cfg.local_window else None
        for blk in self.blocks:
            x = blk(x, cos, sin, mask)
        return self.norm_out(x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, reduction: str = "mean"):
        logits = self.lm_head(self.hidden_states(idx))
        if self.cfg.mup_base_width:  # muP: pengali keluaran 1/width_mult (embedding ter-tie)
            logits = logits * (1.0 / self.width_mult)
        if targets is None:
            return logits
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100, reduction=reduction
        )
        return logits, loss
