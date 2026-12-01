"""Shard token uint16 + sampler campuran Bali:Indonesia + evaluasi bits-per-byte.

    .venv/bin/python -m barong.train.data --tokenizer bpe-32k

Keluaran data/shards/<tokenizer>/: ban_train.bin, ind_train.bin (uint16, dokumen dipisah </s>),
eval_{ban_latin,ban_aksara,ind}.pt (daftar dokumen: id token + jumlah byte UTF-8).
bpb = Σ NLL (nat) / (ln 2 · Σ byte) — adil lintas tokenizer karena dinormalisasi per byte teks.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
CLEAN = ROOT / "data" / "clean"
SHARDS = ROOT / "data" / "shards"
TOKS = ROOT / "data" / "tokenizers"
BOS, EOS = 1, 2  # <s>, </s> (urutan SPECIALS di barong.tokenizer.train)
EVAL_SETS = {"ban_latin": ("ban", "heldout_latin"), "ban_aksara": ("ban", "heldout_aksara"), "ind": ("ind", "heldout")}
EVAL_CAP_BYTES = 1_000_000


def _docs(lang: str, split: str):
    with gzip.open(CLEAN / lang / f"{split}.jsonl.gz", "rt") as fh:
        for line in fh:
            yield unicodedata.normalize("NFC", json.loads(line)["text"])


def build_shards(tok_name: str) -> Path:
    tok = Tokenizer.from_file(str(TOKS / tok_name / "tokenizer.json"))
    assert tok.get_vocab_size() < 65535
    out = SHARDS / tok_name
    out.mkdir(parents=True, exist_ok=True)
    for lang in ("ban", "ind"):
        path = out / f"{lang}_train.bin"
        if path.exists():
            continue
        n = 0
        with open(str(path) + ".part", "wb") as f:
            buf = []
            for d in _docs(lang, "train"):
                buf.append(d)
                if len(buf) == 2000:
                    for e in tok.encode_batch(buf, add_special_tokens=False):
                        arr = np.asarray(e.ids + [EOS], dtype=np.uint16)
                        f.write(arr.tobytes())
                        n += len(arr)
                    buf = []
            for e in tok.encode_batch(buf, add_special_tokens=False):
                arr = np.asarray(e.ids + [EOS], dtype=np.uint16)
                f.write(arr.tobytes())
                n += len(arr)
        Path(str(path) + ".part").rename(path)
        print(f"{tok_name}/{lang}_train.bin: {n:,} token", flush=True)
    for name, (lang, split) in EVAL_SETS.items():
        path = out / f"eval_{name}.pt"
        if path.exists():
            continue
        docs, total = [], 0
        for d in _docs(lang, split):
            ids = tok.encode(d, add_special_tokens=False).ids
            docs.append((torch.tensor(ids, dtype=torch.int32), len(d.encode())))
            total += len(d.encode())
            if total >= EVAL_CAP_BYTES:
                break
        torch.save(docs, path)
        print(f"{tok_name}/eval_{name}: {len(docs)} dok, {total:,} byte", flush=True)
    return out


class MixSampler:
    """Jendela acak (dengan pengembalian) dari aliran token tiap bahasa; bahasa dipilih per sekuens
    dengan peluang = rasio token Bali."""

    def __init__(self, shard_dir: Path, bali_ratio: float, seed: int):
        self.ban = np.memmap(shard_dir / "ban_train.bin", dtype=np.uint16, mode="r")
        self.ind = np.memmap(shard_dir / "ind_train.bin", dtype=np.uint16, mode="r")
        self.ratio = bali_ratio
        self.rng = np.random.default_rng(seed)

    def batch(self, b: int, t: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        rows = []
        for _ in range(b):
            src = self.ban if self.rng.random() < self.ratio else self.ind
            i = int(self.rng.integers(0, len(src) - t - 1))
            rows.append(np.asarray(src[i : i + t + 1], dtype=np.int64))
        x = torch.from_numpy(np.stack(rows))
        x = x.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else x
        return x[:, :-1], x[:, 1:]


@torch.no_grad()
def evaluate_bpb(model, docs, seq_len: int, device, batch: int = 2) -> float:
    """Tiap dokumen diawali <s>; jendela seq_len dengan langkah seq_len/2, sehingga setiap token (kecuali di
    jendela pertama) dinilai dengan ≥ seq_len/2 konteks. Mengembalikan bits per byte."""
    model.eval()
    stride = seq_len // 2
    windows = []  # (input, target dengan -100 untuk token yang tidak dinilai)
    total_bytes = 0
    for item in docs:
        # (ids, n_byte) atau (ids, n_byte, n_prefiks): prefiks token kontrol ikut sebagai konteks, tidak dinilai
        ids, nbytes = item[0], item[1]
        n_prefix = item[2] if len(item) > 2 else 0
        total_bytes += nbytes
        seq = torch.cat([torch.tensor([BOS], dtype=torch.int32), ids]).long()
        n = len(seq)
        start = 0
        while True:
            end = min(start + seq_len + 1, n)
            chunk = seq[start:end]
            tgt = chunk[1:].clone()
            if start > 0:
                tgt[: seq_len - stride] = -100  # sudah dinilai di jendela sebelumnya
            elif n_prefix:
                tgt[:n_prefix] = -100
            windows.append((chunk[:-1], tgt))
            if end >= n:
                break
            start += stride
    nll = 0.0
    for i in range(0, len(windows), batch):
        grp = windows[i : i + batch]
        t = max(len(w[0]) for w in grp)
        x = torch.full((len(grp), t), 0, dtype=torch.long)
        y = torch.full((len(grp), t), -100, dtype=torch.long)
        for j, (a, b) in enumerate(grp):
            x[j, : len(a)] = a
            y[j, : len(b)] = b
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(x.to(device), y.to(device), reduction="sum")
        nll += float(loss)
    model.train()
    return nll / (math.log(2) * total_bytes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    args = ap.parse_args()
    for t in args.tokenizer.split(","):
        build_shards(t)


if __name__ == "__main__":
    main()
