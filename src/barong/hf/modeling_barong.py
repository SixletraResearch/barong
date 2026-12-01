"""Barong untuk transformers (trust_remote_code): decoder-only, PyTorch murni, ditulis sendiri untuk Barong.

Nama parameter sama persis dengan `barong.model.core.BarongLM`, jadi `model.pt` dari pipeline latih Barong dimuat
tanpa pemetaan (`barong.hf.export`). Tambahan dibanding core: KV-cache (`transformers.Cache`), position_ids, dan
mask padding untuk `generate()`. Komponen dan paper aslinya: reports/baselines.md §7 (provenance).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers import initialization as init
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_barong import BarongConfig

# transformers 5 mengganti nama `past_key_values` → `cache` (masih menerima nama lama dengan peringatan)
_CACHE_FIELD = "cache" if "cache" in getattr(CausalLMOutputWithPast, "__dataclass_fields__", {}) else "past_key_values"


class BarongRMSNorm(nn.Module):
    """RMSNorm (Zhang & Sennrich 2019), dihitung di float32, skala dikalikan langsung (init 1)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * self.scale.float()).to(x.dtype)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE (Su et al. 2021), pasangan (paruh pertama, paruh kedua). x [B, H, T, D]; cos/sin [B, 1, T, D/2]."""
    half = x.shape[-1] // 2
    a, b = x[..., :half].float(), x[..., half:].float()
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1).to(x.dtype)


class BarongAttention(nn.Module):
    def __init__(self, config: BarongConfig, layer_idx: int):
        super().__init__()
        self.layer_idx, self.local = layer_idx, config.is_local(layer_idx)
        self.n_heads, self.n_kv, self.hd = config.n_heads, config.n_kv_heads, config.head_dim
        self.wq = nn.Linear(config.d_model, self.n_heads * self.hd, bias=False)
        self.wkv = nn.Linear(config.d_model, 2 * self.n_kv * self.hd, bias=False)
        self.wo = nn.Linear(self.n_heads * self.hd, config.d_model, bias=False)
        self.wo._barong_residual_out = True
        self.q_norm = BarongRMSNorm(self.hd, config.norm_eps) if config.qk_norm else None
        self.k_norm = BarongRMSNorm(self.hd, config.norm_eps) if config.qk_norm else None

    def forward(self, x, cos, sin, mask, cache: Cache | None):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.hd).transpose(1, 2)
        k, v = self.wkv(x).view(b, t, 2, self.n_kv, self.hd).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:  # QK-norm per head (Dehghani et al. 2023)
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        gqa = self.n_heads != self.n_kv  # GQA (Ainslie et al. 2023): kelompok head query berbagi satu head KV
        if mask is None:  # prefill tanpa cache, tanpa padding, full attention → kernel kausal
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        return self.wo(y.transpose(1, 2).reshape(b, t, -1))


class BarongMLP(nn.Module):
    """GLU (Dauphin et al. 2017) dengan SiLU atau GELU-tanh (Shazeer 2020): w_out(act(gate) ⊙ up)."""

    def __init__(self, config: BarongConfig):
        super().__init__()
        self.w_in = nn.Linear(config.d_model, 2 * config.d_ff, bias=False)  # [gate | up]
        self.w_out = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.w_out._barong_residual_out = True
        self.geglu = config.activation == "geglu"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_in(x).chunk(2, dim=-1)
        act = F.gelu(gate, approximate="tanh") if self.geglu else F.silu(gate)
        return self.w_out(act * up)


class BarongBlock(nn.Module):
    def __init__(self, config: BarongConfig, layer_idx: int):
        super().__init__()
        self.local = config.is_local(layer_idx)
        self.attn = BarongAttention(config, layer_idx)
        self.mlp = BarongMLP(config)
        self.norm_attn_in = BarongRMSNorm(config.d_model, config.norm_eps)
        self.norm_mlp_in = BarongRMSNorm(config.d_model, config.norm_eps)
        sandwich = config.norm_position == "sandwich"  # Ding et al. 2021
        self.norm_attn_out = BarongRMSNorm(config.d_model, config.norm_eps) if sandwich else None
        self.norm_mlp_out = BarongRMSNorm(config.d_model, config.norm_eps) if sandwich else None

    def forward(self, x, cos, sin, mask, cache):
        a = self.attn(self.norm_attn_in(x), cos, sin, mask, cache)
        x = x + (self.norm_attn_out(a) if self.norm_attn_out is not None else a)
        m = self.mlp(self.norm_mlp_in(x))
        return x + (self.norm_mlp_out(m) if self.norm_mlp_out is not None else m)


class BarongPreTrainedModel(PreTrainedModel):
    config_class = BarongConfig
    base_model_prefix = "barong"
    _no_split_modules = ["BarongBlock"]  # noqa: RUF012 (konvensi transformers)
    _supports_sdpa = True

    def _init_weights(self, module):
        """Normal(0, init_std); proyeksi keluaran residual × 1/√(2L) (GPT-2); muP: matriks tersembunyi
        × 1/√width_mult (Yang et al. 2022). Sama dengan `barong.model.core.BarongLM.reset_parameters`."""
        cfg = self.config
        wm = cfg.d_model / cfg.mup_base_width if cfg.mup_base_width else 1.0
        if isinstance(module, nn.Embedding):
            init.normal_(module.weight, mean=0.0, std=cfg.init_std)
        elif isinstance(module, nn.Linear):
            std = (
                cfg.init_std / math.sqrt(2 * cfg.n_layers)
                if getattr(module, "_barong_residual_out", False)
                else cfg.init_std
            )
            init.normal_(module.weight, mean=0.0, std=std / math.sqrt(wm))
        elif isinstance(module, BarongRMSNorm):
            init.ones_(module.scale)


class BarongForCausalLM(BarongPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "embed.weight"}  # noqa: RUF012 — tie embedding (Press & Wolf 2017)

    def __init__(self, config: BarongConfig):
        super().__init__(config)
        self.embed = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(BarongBlock(config, i) for i in range(config.n_layers))
        self.norm_out = BarongRMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed

    def set_input_embeddings(self, value):
        self.embed = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    @staticmethod
    def _mask(t: int, past: int, attention_mask, window: int, device) -> torch.Tensor | None:
        """Mask boolean [B|1, 1, t, past+t] (True = boleh dilihat). None → pakai kernel kausal SDPA."""
        no_pad = attention_mask is None or bool(attention_mask.all())
        if past == 0 and no_pad and not window:
            return None
        q = torch.arange(t, device=device)[:, None] + past
        k = torch.arange(past + t, device=device)[None, :]
        m = k <= q
        if window:
            m = m & (q - k < window)
        m = m[None, None]
        if not no_pad:
            m = m & attention_mask[:, None, None, : past + t].bool()
        return m | (k == q)[None, None]  # query selalu melihat dirinya (baris padding tidak kosong → tanpa NaN)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int = 0,
        past_key_values: Cache | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        cache = cache if cache is not None else past_key_values
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        cache = cache if use_cache else None
        past = cache.get_seq_length() if cache is not None else 0
        b, t = input_ids.shape
        dev = input_ids.device
        if position_ids is None:
            position_ids = torch.arange(past, past + t, device=dev)[None].expand(b, t)
        # frekuensi RoPE dihitung tiap forward (hd/2 angka), bukan buffer: transformers 5 membangun model di
        # perangkat meta, dan buffer non-persisten tidak ikut terisi saat from_pretrained
        hd = self.config.head_dim
        inv = self.config.rope_theta ** (-torch.arange(0, hd, 2, device=dev, dtype=torch.float32) / hd)
        ang = position_ids[..., None].float() * inv  # [B, T, hd/2]
        cos, sin = ang.cos()[:, None], ang.sin()[:, None]
        full = self._mask(t, past, attention_mask, 0, dev)
        local = (
            self._mask(t, past, attention_mask, self.config.local_window, dev) if self.config.local_window else None
        )
        x = self.embed(input_ids)
        for blk in self.blocks:
            x = blk(x, cos, sin, local if blk.local else full, cache)
        h = self.norm_out(x)
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        logits = self.lm_head(h)
        if self.config.mup_base_width:  # muP: pengali keluaran 1/width_mult
            logits = logits * (self.config.mup_base_width / self.config.d_model)
        loss = None
        if labels is not None:  # konvensi transformers: labels = input_ids, digeser di sini
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits, **{_CACHE_FIELD: cache})


__all__ = ["BarongForCausalLM", "BarongPreTrainedModel"]
