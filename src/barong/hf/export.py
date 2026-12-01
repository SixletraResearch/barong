"""Ekspor run Barong (runs/<nama>/model.pt + meta.json) ke folder transformers (trust_remote_code).

    .venv/bin/python -m barong.hf.export runs/size__100m__s1 exports/barong-uji-100m

    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained("exports/barong-uji-100m", trust_remote_code=True)

Isi folder: config.json (dengan auto_map), configuration_barong.py, modeling_barong.py, model.safetensors,
tokenizer.json + tokenizer_config.json. Folder ini juga sumber konversi GGUF (Fase 5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from barong.hf.configuration_barong import BarongConfig
from barong.hf.modeling_barong import BarongForCausalLM

ROOT = Path(__file__).resolve().parents[3]
CONFIG_FIELDS = [
    "vocab_size",
    "d_model",
    "n_layers",
    "n_heads",
    "n_kv_heads",
    "head_dim",
    "d_ff",
    "activation",
    "norm_position",
    "qk_norm",
    "rope_theta",
    "local_window",
    "local_global_ratio",
    "max_seq_len",
    "norm_eps",
    "init_std",
    "mup_base_width",
]


def hf_config(core_cfg: dict) -> BarongConfig:
    return BarongConfig(**{k: core_cfg[k] for k in CONFIG_FIELDS}, tie_word_embeddings=core_cfg["tie_embeddings"])


def load_core_state(model: BarongForCausalLM, state: dict) -> None:
    """Muat state_dict `barong.model.core.BarongLM` apa adanya; hanya lm_head boleh absen (ter-tie ke embed)."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"lm_head.weight"}:
        raise ValueError(f"state_dict tidak cocok: missing={missing} unexpected={unexpected}")
    if model.config.tie_word_embeddings:
        model.tie_weights()


def export(run_dir: Path, out_dir: Path) -> Path:
    meta = json.loads((run_dir / "meta.json").read_text())
    cfg = hf_config(meta["config"])
    BarongConfig.register_for_auto_class()
    BarongForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    model = BarongForCausalLM(cfg)
    load_core_state(model, torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True))
    model.save_pretrained(out_dir)

    from transformers import PreTrainedTokenizerFast

    tok_name = meta["args"]["tokenizer"]
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(ROOT / "data" / "tokenizers" / tok_name / "tokenizer.json"),
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    tok.save_pretrained(out_dir)
    (out_dir / "barong_run.json").write_text(
        json.dumps(
            {
                "run": run_dir.name,
                "tokenizer": tok_name,
                "bpb": json.loads((run_dir / "result.json").read_text()).get("bpb"),
                "ctl": "ctl" in meta["args"].get("data_variant", "base").split("+"),
            },
            indent=1,
        )
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    print(export(a.run_dir, a.out_dir))


if __name__ == "__main__":
    main()
