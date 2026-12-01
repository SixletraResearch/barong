"""modeling_barong.py (transformers) harus identik dengan barong.model.core, termasuk KV-cache dan save/load."""

import json

import pytest
import torch

from barong.hf.export import hf_config, load_core_state
from barong.hf.modeling_barong import BarongForCausalLM
from barong.model.core import BarongConfig as CoreConfig
from barong.model.core import BarongLM

VARIANTS = {
    "pemenang": {},
    "lokal+sandwich+geglu+mup": {
        "local_window": 4,
        "local_global_ratio": 1,
        "norm_position": "sandwich",
        "activation": "geglu",
        "qk_norm": False,
        "mup_base_width": 32,
    },
    "mqa": {"n_kv_heads": 1},
}


def _cache(out):
    return out.cache if "cache" in out else out.past_key_values


def _pair(**over):
    torch.manual_seed(0)
    kw = {"vocab_size": 101, "d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "max_seq_len": 64} | over
    core = BarongLM(CoreConfig(**kw))
    hf = BarongForCausalLM(hf_config(core.cfg.to_dict()))
    load_core_state(hf, core.state_dict())
    return core.eval(), hf.eval()


@pytest.mark.parametrize("variant", VARIANTS)
def test_logits_match_core(variant):
    core, hf = _pair(**VARIANTS[variant])
    ids = torch.randint(0, 101, (2, 17))
    with torch.no_grad():
        ref = core(ids)
        out = hf(ids, use_cache=False).logits
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    assert hf.lm_head.weight.data_ptr() == hf.embed.weight.data_ptr()


@pytest.mark.parametrize("variant", VARIANTS)
def test_kv_cache_matches_full_forward(variant):
    core, hf = _pair(**VARIANTS[variant])
    ids = torch.randint(0, 101, (1, 12))
    with torch.no_grad():
        ref = core(ids)
        out = hf(ids[:, :7], use_cache=True)
        steps = [out.logits]
        cache = _cache(out)
        for i in range(7, 12):  # dekode satu token per langkah
            out = hf(ids[:, i : i + 1], cache=cache, use_cache=True)
            steps.append(out.logits)
            assert _cache(out) is cache
    torch.testing.assert_close(torch.cat(steps, dim=1), ref, atol=1e-5, rtol=1e-5)


def test_left_padding_matches_unpadded():
    _, hf = _pair()
    ids = torch.randint(3, 101, (1, 9))
    padded = torch.cat([torch.zeros(1, 3, dtype=torch.long), ids], dim=1)
    mask = torch.cat([torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 9, dtype=torch.long)], dim=1)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        ref = hf(ids, use_cache=False).logits
        out = hf(padded, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, 3:]
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_save_load_generate_trust_remote_code(tmp_path):
    from transformers import AutoModelForCausalLM

    from barong.hf.configuration_barong import BarongConfig

    _, hf = _pair()
    BarongConfig.register_for_auto_class()
    BarongForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    hf.save_pretrained(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["model_type"] == "barong" and "AutoModelForCausalLM" in cfg["auto_map"]
    assert (tmp_path / "modeling_barong.py").exists() and (tmp_path / "configuration_barong.py").exists()
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path, trust_remote_code=True).eval()
    ids = torch.randint(3, 101, (1, 5))
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids, use_cache=False).logits, hf(ids, use_cache=False).logits)
        gen = loaded.generate(ids, max_new_tokens=6, do_sample=False, eos_token_id=None, pad_token_id=0)
        manual = ids
        for _ in range(6):  # greedy tanpa cache sebagai rujukan
            nxt = hf(manual, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            manual = torch.cat([manual, nxt], dim=1)
    assert gen.tolist() == manual.tolist()


def test_gguf_tensor_map_roundtrip(tmp_path):
    """tensor_map (Barong → nama graf qwen3 llama.cpp) lalu read_back harus mengembalikan state_dict yang sama."""
    import numpy as np

    from barong.hf.to_gguf import read_back, tensor_map

    _, hf = _pair()
    sd = {k: v.detach().numpy() for k, v in hf.state_dict().items()}
    cfg = hf.config.to_dict()
    mapped = tensor_map(cfg, sd)
    assert "output.weight" not in mapped and mapped["blk.1.attn_k.weight"].shape == (2 * 16, 64)
    import gguf

    w = gguf.GGUFWriter(str(tmp_path / "x.gguf"), "qwen3")
    for name, arr in mapped.items():
        w.add_tensor(name, np.ascontiguousarray(arr.astype(np.float32)))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    back = read_back(tmp_path / "x.gguf", cfg)
    for k, v in sd.items():
        np.testing.assert_array_equal(back[k], v, err_msg=k)


def test_gguf_tokenizer_maps_newline_byte_to_char(tmp_path):
    """UGM llama.cpp tanpa byte-fallback: <0x0A> harus ditulis sebagai '\\n' (NORMAL) supaya id-nya sama dengan HF."""
    import shutil
    from pathlib import Path

    import gguf

    from barong.hf.to_gguf import write_gguf

    tokfile = Path(__file__).resolve().parents[1] / "data" / "tokenizers" / "unigram-32k" / "tokenizer.json"
    if not tokfile.exists():
        pytest.skip("tokenizer belum dibangun")
    _, hf = _pair()
    hf.save_pretrained(tmp_path)
    shutil.copy(tokfile, tmp_path / "tokenizer.json")
    (tmp_path / "barong_run.json").write_text(json.dumps({"run": "uji", "ctl": True}))
    out = write_gguf(tmp_path, tmp_path / "x.gguf", "f16")
    r = gguf.GGUFReader(str(out))
    f = r.fields["tokenizer.ggml.tokens"]
    tokens = [bytes(f.parts[i]).decode() for i in f.data]
    types = r.fields["tokenizer.ggml.token_type"]
    ttype = [int(types.parts[i][0]) for i in types.data]
    nl = tokens.index("\n")
    assert nl == 10 + 0x0A and ttype[nl] == gguf.TokenType.NORMAL
    assert tokens[10 + 0xE1] == "<0xE1>" and ttype[10 + 0xE1] == gguf.TokenType.BYTE
    assert ttype[tokens.index("<aksara>")] == gguf.TokenType.USER_DEFINED
