"""Konfigurasi Barong untuk transformers (trust_remote_code). Field sama dengan `barong.model.core.BarongConfig`."""

from __future__ import annotations

from huggingface_hub.dataclasses import strict
from transformers import PreTrainedConfig


@strict
class BarongConfig(PreTrainedConfig):
    """Decoder-only Barong. Pilihan arsitektur dan buktinya: DECISIONS.md §14, reports/ablations.md.

    n_kv_heads = n_heads → MHA, 1 → MQA, di antaranya → GQA. local_window/local_global_ratio > 0 → pola
    [lokal × ratio, global] berulang. mup_base_width > 0 → muP (Yang et al. 2022) relatif lebar dasar itu.
    """

    model_type = "barong"
    keys_to_ignore_at_inference = ["past_key_values"]  # noqa: RUF012 (konvensi transformers)
    attribute_map = {  # noqa: RUF012 (konvensi transformers)
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "num_key_value_heads": "n_kv_heads",
        "intermediate_size": "d_ff",
        "max_position_embeddings": "max_seq_len",
        "initializer_range": "init_std",
    }

    vocab_size: int = 32000
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 3
    head_dim: int | None = None
    d_ff: int | None = None
    activation: str = "swiglu"
    norm_position: str = "pre"
    qk_norm: bool = True
    rope_theta: float = 10000.0
    local_window: int = 0
    local_global_ratio: int = 0
    max_seq_len: int = 1024
    norm_eps: float = 1e-6
    init_std: float = 0.02
    mup_base_width: int = 0
    use_cache: bool = True
    tie_word_embeddings: bool = True
    pad_token_id: int | None = 0
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2

    def __post_init__(self, **kwargs):
        if self.head_dim is None:
            self.head_dim = self.d_model // self.n_heads
        if self.d_ff is None:  # ≈ 8/3·d (anggaran parameter setara MLP 4·d tanpa gate), kelipatan 64
            self.d_ff = round(8 * self.d_model / 3 / 64) * 64
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if self.n_heads % self.n_kv_heads:
            raise ValueError(f"n_heads ({self.n_heads}) harus kelipatan n_kv_heads ({self.n_kv_heads})")
        if self.activation not in ("swiglu", "geglu") or self.norm_position not in ("pre", "sandwich"):
            raise ValueError(f"activation/norm_position tidak dikenal: {self.activation}/{self.norm_position}")

    def is_local(self, layer: int) -> bool:
        if not self.local_window or not self.local_global_ratio:
            return False
        return (layer + 1) % (self.local_global_ratio + 1) != 0


__all__ = ["BarongConfig"]
