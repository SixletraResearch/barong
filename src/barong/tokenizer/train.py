"""Latih kandidat tokenizer Barong: BPE / Unigram × vocab 16k/32k/48k/64k, sadar-gugus, byte-fallback.

    .venv/bin/python -m barong.tokenizer.train                      # semua kandidat
    .venv/bin/python -m barong.tokenizer.train --only bpe-32k

Sadar-gugus (DECISIONS §3: gugus aksara tidak boleh terpotong) tanpa keluar dari format standar
(tokenizer.json BPE/Unigram ala SentencePiece dengan byte-fallback, bisa dikonversi ke GGUF):

1. Inventaris gugus aksara multi-code-point dari korpus latih (`barong.aksara.cluster`); dipilih gugus
   terbanyak sampai token rantainya ≈ CLUSTER_SHARE × vocab.
2. Korpus dipetakan: tiap gugus inventaris → satu simbol Private Use Area (PUA).
3. BPE / Unigram dilatih di korpus terpetakan, jadi semua merge/piece lintas gugus hanya menggabungkan
   gugus utuh.
4. Dipetakan balik (PUA → gugus). BPE: merge rantai gugus (kiri→kanan) ditaruh PALING AWAL, sehingga saat
   encoding setiap gugus inventaris selesai dibentuk sebelum merge lintas gugus mana pun. Unigram: piece yang
   diawali tanda kombinasi aksara dibuang, dan tanda kombinasi tunggal dikeluarkan dari vocab (jatuh ke
   byte-fallback), sehingga Viterbi hanya bisa menutup tanda lewat piece gugus utuh.
Gugus di luar inventaris (≤0,8% kemunculan) masih bisa terpotong; persentasenya diukur di evaluate.py.

Token khusus (§3): <pad> <s> </s> <unk> <latin> <aksara> <alus> <andap> <kawi> <id>.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from barong.aksara.cluster import CLUSTER_RE, is_bali

ROOT = Path(__file__).resolve().parents[3]
CLEAN = ROOT / "data" / "clean"
WORK = ROOT / "data" / "tokenizer_work"
OUT = ROOT / "data" / "tokenizers"
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>", "<latin>", "<aksara>", "<alus>", "<andap>", "<kawi>", "<id>"]
BYTES = [f"<0x{i:02X}>" for i in range(256)]
SIZES = [16000, 32000, 48000, 64000]
CLUSTER_SHARE = 0.22
IND_BYTES_RATIO = 0.5  # byte Indonesia = 0,5 × byte Bali di korpus latih tokenizer
PUA0 = 0xF0000
COMBINING = set(
    chr(c) for c in list(range(0x1B00, 0x1B05)) + list(range(0x1B34, 0x1B45)) + list(range(0x1B6B, 0x1B74))
)
META = "▁"


# ---------------------------------------------------------------- korpus
def corpus_lines() -> list[str]:
    """Paragraf split train: semua Bali + sampel Indonesia (deterministik)."""
    cache = WORK / "corpus.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8").split("\n")
    WORK.mkdir(parents=True, exist_ok=True)
    lines, ban_bytes = [], 0
    with gzip.open(CLEAN / "ban" / "train.jsonl.gz", "rt") as fh:
        for line in fh:
            for para in json.loads(line)["text"].split("\n"):
                if para.strip():
                    lines.append(para)
                    ban_bytes += len(para.encode())
    budget = IND_BYTES_RATIO * ban_bytes
    rnd = random.Random(0)
    ind_bytes = 0
    with gzip.open(CLEAN / "ind" / "train.jsonl.gz", "rt") as fh:
        for line in fh:
            if ind_bytes >= budget:
                break
            if rnd.random() < 0.15:
                for para in json.loads(line)["text"].split("\n"):
                    if para.strip():
                        lines.append(para)
                        ind_bytes += len(para.encode())
    rnd.shuffle(lines)
    cache.write_text("\n".join(lines), encoding="utf-8")
    print(f"korpus tokenizer: Bali {ban_bytes / 1e6:.0f} MB + Indonesia {ind_bytes / 1e6:.0f} MB", flush=True)
    return lines


def cluster_counts(lines: list[str]) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    for t in lines:
        if any(is_bali(ch) for ch in t):
            for m in CLUSTER_RE.finditer(t):
                s = m.group(0)
                if len(s) > 1 and is_bali(s[0]):
                    c[s] += 1
    return c


def choose_inventory(counts: collections.Counter, vocab: int) -> list[str]:
    """Gugus terbanyak sampai jumlah token rantai (semua prefiks ≥2 code point) ≈ CLUSTER_SHARE × vocab."""
    chosen, prefixes = [], set()
    for s, n in counts.most_common():
        if n < 2:
            break
        new = {s[:i] for i in range(2, len(s) + 1)} - prefixes
        if len(prefixes) + len(new) > CLUSTER_SHARE * vocab:
            break
        chosen.append(s)
        prefixes |= new
    return chosen


def map_lines(lines: list[str], inv: dict[str, str]) -> list[str]:
    def sub(m):
        return inv.get(m.group(0), m.group(0))

    return [CLUSTER_RE.sub(sub, t) if any(is_bali(ch) for ch in t) else t for t in lines]


# ---------------------------------------------------------------- perakitan tokenizer
def _finish(tok: Tokenizer) -> Tokenizer:
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement=META, prepend_scheme="always")
    tok.decoder = decoders.Sequence(
        [
            decoders.Replace(META, " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(" ", 1, 0),
        ]
    )
    from tokenizers import AddedToken

    tok.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPECIALS])
    return tok


def _bpe_segment(s: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Simulasi encoding BPE satu string dengan merge yang ada (pasangan rank terendah dulu)."""
    syms = list(s)
    while len(syms) > 1:
        best = None
        for i in range(len(syms) - 1):
            r = ranks.get((syms[i], syms[i + 1]))
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            break
        i = best[1]
        syms[i : i + 2] = [syms[i] + syms[i + 1]]
    return syms


def cluster_merges(inventory: list[str]) -> list[tuple[str, str]]:
    """Merge tahap 1. Gugus diproses menurut frekuensi; tiap gugus disegmentasi dengan merge yang sudah ada
    (termasuk sub-gugus yang lebih sering, mis. ᬭᬶ di dalam ᬤ᭄ᬭᬶ), lalu potongannya digabung kiri→kanan.
    Karena merge gugus yang lebih awal selalu ber-rank lebih rendah, saat encoding setiap gugus inventaris
    pasti terbentuk utuh, dan merge tahap 1 tidak pernah melintasi batas gugus."""
    ranks: dict[tuple[str, str], int] = {}
    merges: list[tuple[str, str]] = []
    for s in inventory:
        pieces = _bpe_segment(s, ranks)
        while len(pieces) > 1:
            pair = (pieces[0], pieces[1])
            if pair not in ranks:
                ranks[pair] = len(merges)
                merges.append(pair)
            pieces = [pieces[0] + pieces[1]] + pieces[2:]
    return merges


def build_bpe(lines: list[str], vocab: int, inventory: list[str], mapped: list[str] | None = None) -> Tokenizer:
    pua = {s: chr(PUA0 + i) for i, s in enumerate(inventory)}
    back = {v: k for k, v in pua.items()}
    mapped = mapped or map_lines(lines, pua)
    stage1 = cluster_merges(inventory)
    chain_chars = sorted({ch for s in inventory for ch in s})
    stage1_tokens = {a + b for a, b in stage1} - set(inventory)  # token perantara (gugus utuh = simbol PUA)
    stage2_size = vocab - len(SPECIALS) - len(BYTES) - len(stage1_tokens) - len(chain_chars)
    unmap = lambda t: "".join(back.get(ch, ch) for ch in t)  # noqa: E731
    for _attempt in range(3):  # koreksi ukuran: target vocab ± 1%
        t2 = Tokenizer(models.BPE(unk_token="<unk>"))
        t2.pre_tokenizer = pre_tokenizers.Metaspace(replacement=META, prepend_scheme="always")
        trainer = trainers.BpeTrainer(
            vocab_size=stage2_size,
            min_frequency=2,
            show_progress=False,
            special_tokens=["<unk>"],
            limit_alphabet=4000 + len(inventory),
        )
        t2.train_from_iterator(mapped, trainer=trainer)
        j2 = json.loads(t2.to_str())
        merges = list(stage1)
        seen_pairs = set(merges)
        for m in j2["model"]["merges"]:
            a, b = m.split(" ") if isinstance(m, str) else m
            pair = (unmap(a), unmap(b))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                merges.append(pair)
        vocab_list: list[str] = SPECIALS + BYTES
        seen = set(vocab_list)
        for t in chain_chars + [
            unmap(t)
            for t in sorted(j2["model"]["vocab"], key=j2["model"]["vocab"].get)
            if t != "<unk>" and len(t) == 1
        ]:
            if t not in seen:
                seen.add(t)
                vocab_list.append(t)
        for a, b in merges:
            for t in (a, b, a + b):
                if t not in seen:
                    seen.add(t)
                    vocab_list.append(t)
        deficit = vocab - len(vocab_list)
        if abs(deficit) <= 0.01 * vocab:
            break
        stage2_size += deficit
    tok = Tokenizer(
        models.BPE(
            vocab={t: i for i, t in enumerate(vocab_list)},
            merges=merges,
            unk_token="<unk>",
            byte_fallback=True,
            fuse_unk=False,
        )
    )
    return _finish(tok)


def build_unigram(lines: list[str], vocab: int, inventory: list[str], mapped: list[str] | None = None) -> Tokenizer:
    pua = {s: chr(PUA0 + i) for i, s in enumerate(inventory)}
    back = {v: k for k, v in pua.items()}
    mapped = mapped or map_lines(lines, pua)
    target = vocab - len(SPECIALS) - len(BYTES)
    size = target
    for _attempt in range(2):  # piece tak sejajar dibuang → latih ulang dengan target sedikit lebih besar
        t2 = Tokenizer(models.Unigram())
        t2.pre_tokenizer = pre_tokenizers.Metaspace(replacement=META, prepend_scheme="always")
        trainer = trainers.UnigramTrainer(
            vocab_size=size,
            show_progress=False,
            max_piece_length=16,
            shrinking_factor=0.75,
            n_sub_iterations=2,
            special_tokens=[],
        )
        t2.train_from_iterator(mapped, trainer=trainer)
        pieces = json.loads(t2.to_str())["model"]["vocab"]
        out, seen = [], set()
        for piece, score in pieces:
            p = "".join(back.get(ch, ch) for ch in piece)
            if p in seen or p[0] in COMBINING:
                continue  # piece diawali / berupa tanda kombinasi aksara → tidak sejajar gugus
            seen.add(p)
            out.append((p, score))
        if len(out) >= 0.99 * target:
            break
        size += target - len(out)
    low = min(s for _, s in out) - 10.0
    vocab_list = [(s, 0.0) for s in SPECIALS] + [(b, low) for b in BYTES] + out
    tok = Tokenizer(models.Unigram(vocab_list, unk_id=SPECIALS.index("<unk>"), byte_fallback=True))
    return _finish(tok)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    lines = corpus_lines()
    counts = cluster_counts(lines)
    meta = {}
    for kind in ("bpe", "unigram"):
        for size in SIZES:
            name = f"{kind}-{size // 1000}k"
            if args.only and name not in args.only.split(","):
                continue
            inv = choose_inventory(counts, size)
            cover = sum(counts[s] for s in inv) / sum(counts.values())
            print(f"[{name}] inventaris {len(inv)} gugus (cakupan {cover:.2%})", flush=True)
            tok = (build_bpe if kind == "bpe" else build_unigram)(lines, size, inv)
            d = OUT / name
            d.mkdir(parents=True, exist_ok=True)
            tok.save(str(d / "tokenizer.json"))
            meta[name] = {
                "vocab_size": tok.get_vocab_size(),
                "target": size,
                "cluster_inventory": len(inv),
                "cluster_coverage": round(cover, 5),
            }
            print(f"  → {d} (vocab {tok.get_vocab_size()})", flush=True)
            mp = OUT / "_train_meta.json"
            old = json.loads(mp.read_text()) if mp.exists() else {}
            mp.write_text(json.dumps({**old, **meta}, indent=1))


if __name__ == "__main__":
    main()
