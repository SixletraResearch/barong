"""Ekspor Barong (folder transformers dari `barong.hf.export`) ke GGUF untuk llama.cpp (DECISIONS §11, PROMPT Fase 5).

    .venv/bin/python -m barong.hf.to_gguf exports/barong-uji-50m-final --types f16 q8_0
    .venv/bin/python -m barong.hf.to_gguf exports/barong-uji-50m-final --verify   # baca balik, bandingkan bpb

llama.cpp belum mengenal arsitektur "barong", jadi bobot dipetakan ke graf `qwen3` milik llama.cpp, yang komponennya
sama persis dengan pemenang ablasi Barong: pre-norm RMSNorm, QK-norm per head sebelum RoPE, RoPE gaya NeoX (pasangan
paruh pertama/kedua), GQA, SwiGLU, tanpa bias, embedding diikat (tensor `output` tidak ditulis; llama.cpp memakai
`token_embd`). Hanya label graf yang dipinjam; tidak ada bobot, tokenizer, atau kode Qwen3 yang dipakai.

Tokenizer: Unigram Barong ditulis sebagai `t5` (UGM, Viterbi SentencePiece) dengan normalisasi NFC, `▁` di depan, dan
<s> di awal. Tokenizer UGM llama.cpp tidak punya byte-fallback, jadi token byte untuk karakter ASCII yang tidak punya
token sendiri (spasi putih kontrol, mis. baris baru `\n` = `<0x0A>`) ditulis sebagai karakter itu (tipe NORMAL): Viterbi llama.cpp lalu
memilih id yang sama dengan transformers, dan decoding tetap benar. Karakter non-ASCII yang tidak ada di vocab masih
menjadi <unk> di llama.cpp (transformers: 2–4 token byte); jumlahnya diukur di `reports/gguf.md`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

SUPPORTED = {
    "activation": "swiglu",
    "norm_position": "pre",
    "qk_norm": True,
    "local_window": 0,
    "mup_base_width": 0,
    "tie_word_embeddings": True,
}
CTL_TOKENS = {"<latin>", "<aksara>", "<alus>", "<andap>", "<kawi>", "<id>"}
QTYPES = {"f16": gguf.GGMLQuantizationType.F16, "q8_0": gguf.GGMLQuantizationType.Q8_0}
FTYPES = {"f16": gguf.LlamaFileType.MOSTLY_F16, "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0}


def tensor_map(cfg: dict, sd: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """state_dict Barong → nama tensor GGUF graf qwen3 (wkv dan w_in yang digabung dipecah)."""
    kv, hd, ff = cfg["n_kv_heads"], cfg["head_dim"], cfg["d_ff"]
    out = {"token_embd.weight": sd["embed.weight"], "output_norm.weight": sd["norm_out.scale"]}
    for i in range(cfg["n_layers"]):
        b, g = f"blocks.{i}.", f"blk.{i}."
        wkv = sd[b + "attn.wkv.weight"]  # baris [k (kv·hd) | v (kv·hd)], sesuai view(…, 2, kv, hd)
        w_in = sd[b + "mlp.w_in.weight"]  # baris [gate (d_ff) | up (d_ff)]
        out |= {
            g + "attn_norm.weight": sd[b + "norm_attn_in.scale"],
            g + "attn_q.weight": sd[b + "attn.wq.weight"],
            g + "attn_k.weight": wkv[: kv * hd],
            g + "attn_v.weight": wkv[kv * hd :],
            g + "attn_output.weight": sd[b + "attn.wo.weight"],
            g + "attn_q_norm.weight": sd[b + "attn.q_norm.scale"],
            g + "attn_k_norm.weight": sd[b + "attn.k_norm.scale"],
            g + "ffn_norm.weight": sd[b + "norm_mlp_in.scale"],
            g + "ffn_gate.weight": w_in[:ff],
            g + "ffn_up.weight": w_in[ff:],
            g + "ffn_down.weight": sd[b + "mlp.w_out.weight"],
        }
    return out


def write_gguf(export: Path, out: Path, qtype: str, license: str | None = None) -> Path:
    cfg = json.loads((export / "config.json").read_text())
    for k, v in SUPPORTED.items():
        if cfg.get(k, v) != v:
            raise ValueError(f"{k}={cfg.get(k)} tidak didukung graf qwen3 llama.cpp (butuh {v})")
    run = json.loads((export / "barong_run.json").read_text())
    tok = json.loads((export / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]  # [[potongan, skor log-prob], …]
    specials = {t["content"]: t["id"] for t in tok["added_tokens"]}

    w = gguf.GGUFWriter(str(out), gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.QWEN3])
    w.add_name(f"Barong uji coba {cfg['d_model']}x{cfg['n_layers']} ({run['run']})")
    w.add_description("Barong: LM bahasa Bali dari nol. Graf qwen3 llama.cpp dipakai hanya sebagai graf komputasi.")
    if license:
        w.add_license(license)
    w.add_context_length(cfg["max_seq_len"])
    w.add_embedding_length(cfg["d_model"])
    w.add_block_count(cfg["n_layers"])
    w.add_feed_forward_length(cfg["d_ff"])
    w.add_head_count(cfg["n_heads"])
    w.add_head_count_kv(cfg["n_kv_heads"])
    w.add_key_length(cfg["head_dim"])
    w.add_value_length(cfg["head_dim"])
    w.add_rope_freq_base(cfg["rope_theta"])
    w.add_layer_norm_rms_eps(cfg["norm_eps"])
    w.add_file_type(FTYPES[qtype])

    w.add_tokenizer_model("t5")
    w.add_tokenizer_pre("default")
    pieces_set = {p for p, _ in vocab}
    pieces, types = [], []
    for i, (piece, _) in enumerate(vocab):
        is_byte = piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6
        # hanya spasi putih kontrol (\t \n \v \f \r): spasi biasa sudah jadi ▁, dan NUL/kontrol lain tidak aman di trie
        if is_byte and int(piece[3:5], 16) in range(0x09, 0x0E) and chr(int(piece[3:5], 16)) not in pieces_set:
            pieces.append(chr(int(piece[3:5], 16)))  # ASCII tanpa token sendiri: cocokkan sebagai karakter
            types.append(gguf.TokenType.NORMAL)
            continue
        pieces.append(piece)
        if piece == "<unk>":
            types.append(gguf.TokenType.UNKNOWN)
        elif piece in CTL_TOKENS:
            types.append(gguf.TokenType.USER_DEFINED)  # dikenali sebagai satu token di teks prompt
        elif i in specials.values():
            types.append(gguf.TokenType.CONTROL)
        elif is_byte:
            types.append(gguf.TokenType.BYTE)
        else:
            types.append(gguf.TokenType.NORMAL)
    w.add_token_list(pieces)
    w.add_token_scores([float(s) for _, s in vocab])
    w.add_token_types(types)
    w.add_bos_token_id(specials["<s>"])
    w.add_eos_token_id(specials["</s>"])
    w.add_unk_token_id(specials["<unk>"])
    w.add_pad_token_id(specials["<pad>"])
    w.add_add_bos_token(True)
    w.add_add_eos_token(False)
    w.add_add_space_prefix(True)  # Metaspace prepend_scheme "always"
    w.add_remove_extra_whitespaces(False)
    w.add_bool("tokenizer.ggml.normalizer.nfc", True)

    sd = load_file(export / "model.safetensors")
    for name, arr in tensor_map(cfg, sd).items():
        arr = np.ascontiguousarray(arr.astype(np.float32))
        if arr.ndim == 1:  # skala RMSNorm tetap float32
            w.add_tensor(name, arr)
        else:
            q = QTYPES[qtype]
            w.add_tensor(name, gguf.quants.quantize(arr, q), raw_dtype=q)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out


def read_back(path: Path, cfg: dict) -> dict[str, np.ndarray]:
    """GGUF → state_dict Barong (dekuantisasi), kebalikan dari tensor_map."""
    r = gguf.GGUFReader(str(path))
    t = {}
    for x in r.tensors:
        a = gguf.quants.dequantize(x.data, x.tensor_type)
        t[x.name] = a.reshape([int(d) for d in reversed(x.shape)])
    sd = {"embed.weight": t["token_embd.weight"], "norm_out.scale": t["output_norm.weight"]}
    sd["lm_head.weight"] = sd["embed.weight"]
    for i in range(cfg["n_layers"]):
        b, g = f"blocks.{i}.", f"blk.{i}."
        sd |= {
            b + "norm_attn_in.scale": t[g + "attn_norm.weight"],
            b + "attn.wq.weight": t[g + "attn_q.weight"],
            b + "attn.wkv.weight": np.concatenate([t[g + "attn_k.weight"], t[g + "attn_v.weight"]]),
            b + "attn.wo.weight": t[g + "attn_output.weight"],
            b + "attn.q_norm.scale": t[g + "attn_q_norm.weight"],
            b + "attn.k_norm.scale": t[g + "attn_k_norm.weight"],
            b + "norm_mlp_in.scale": t[g + "ffn_norm.weight"],
            b + "mlp.w_in.weight": np.concatenate([t[g + "ffn_gate.weight"], t[g + "ffn_up.weight"]]),
            b + "mlp.w_out.weight": t[g + "ffn_down.weight"],
        }
    return sd


def verify(export: Path, paths: list[Path], n_lines: int = 200) -> dict:
    """bpb FLORES-200 devtest ban_Latn (n baris pertama) untuk model asli dan tiap GGUF yang dibaca balik."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = Path(__file__).resolve().parents[3]
    lines = (root / "data" / "eval_locked" / "flores200.ban_Latn.devtest.txt").read_text().splitlines()[:n_lines]
    tok = AutoTokenizer.from_pretrained(export, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True).eval()
    ctl = bool(json.loads((export / "barong_run.json").read_text()).get("ctl"))
    pre = [1] + ([tok.convert_tokens_to_ids("<latin>")] if ctl else [])
    batches = [torch.tensor([pre + tok(x, add_special_tokens=False).input_ids]) for x in lines]
    nbytes = sum(len(x.encode()) for x in lines)

    @torch.no_grad()
    def bpb() -> float:
        nll = 0.0
        for ids in batches:
            lg = model(ids, use_cache=False).logits[0].float()
            nll += torch.nn.functional.cross_entropy(lg[len(pre) - 1 : -1], ids[0, len(pre) :], reduction="sum").item()
        return nll / (math.log(2) * nbytes)

    res = {"asli (float32)": round(bpb(), 5)}
    original = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = json.loads((export / "config.json").read_text())
    for p in paths:
        sd = {k: torch.from_numpy(np.ascontiguousarray(v)).float() for k, v in read_back(p, cfg).items()}
        model.load_state_dict(sd, strict=True)
        res[p.name] = round(bpb(), 5)
        model.load_state_dict(original)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("--types", nargs="+", default=["f16", "q8_0"], choices=list(QTYPES))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--license", help="metadata general.license (mis. apache-2.0, untuk berkas rilis)")
    a = ap.parse_args()
    out_dir = a.out_dir or a.export.parent / "gguf"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{a.export.name}-{t}.gguf" for t in a.types]
    if not a.verify:
        for t, p in zip(a.types, paths, strict=True):
            write_gguf(a.export, p, t, a.license)
            print(f"{p}  {p.stat().st_size / 1e6:.1f} MB", flush=True)
    else:
        print(json.dumps(verify(a.export, paths), indent=1), flush=True)


if __name__ == "__main__":
    main()
