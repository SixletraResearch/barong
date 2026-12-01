"""Constrained decoding aksara Bali (DECISIONS §14): cegah urutan yang dirender HarfBuzz sebagai lingkaran putus-putus.

Tokenizer Barong sadar-gugus, jadi tidak ada token biasa yang diawali tanda dependen. Tanda yang "melayang" (tanpa
huruf dasar di depannya) hanya bisa muncul lewat token byte-fallback, misalnya `▁ <0xE1> <0xAC> <0xBE>` untuk taling
sesudah spasi (pola terbanyak di `reports/evaluasi.md`). Aturan yang ditegakkan saat decoding:

1. Tanda dependen (U+1B00–1B04, U+1B34–1B44, U+1B6B–1B73) hanya boleh sesudah huruf dasar atau tanda dependen lain.
   Ditegakkan pada byte ketiga UTF-8 (`E1 AC xx` / `E1 AD xx`) dan pada token yang teksnya diawali tanda dependen.
2. ZWNJ/ZWJ tidak boleh langsung sesudah ZWNJ/ZWJ (pola `1B44 200C 200C`).
3. Token yang di dalamnya sudah memuat urutan tak valid (joiner ganda, atau tanda dependen sesudah karakter yang
   bukan huruf dasar/tanda) selalu diblokir. Ada 5 token seperti itu di unigram-32k, mis. `ᬦ᭄` + ZWNJ + ZWNJ,
   dipelajari dari teks sumber yang memang memakai ZWNJ ganda.

Dipakai sebagai `logits_processor` di `generate()` transformers.
"""

from __future__ import annotations

import itertools

import torch
from transformers import LogitsProcessor

JOINERS = "‌‍"


def char_class(ch: str) -> str:
    """'dep' (tanda dependen), 'base' (huruf/vokal mandiri aksara Bali), 'joiner' (ZWNJ/ZWJ), atau 'other'."""
    o = ord(ch)
    if 0x1B00 <= o <= 0x1B04 or 0x1B34 <= o <= 0x1B44 or 0x1B6B <= o <= 0x1B73:
        return "dep"
    if 0x1B05 <= o <= 0x1B33 or 0x1B45 <= o <= 0x1B4C:
        return "base"
    return "joiner" if ch in JOINERS else "other"


def _utf8_len(lead: int) -> int:
    return (
        1
        if lead < 0x80
        else 2
        if lead >> 5 == 0b110
        else 3
        if lead >> 4 == 0b1110
        else 4
        if lead >> 3 == 0b11110
        else 1
    )


def pending_bytes(byte_vals: list[int | None]) -> list[int]:
    """Byte UTF-8 yang belum lengkap di ujung urutan token (None = token bukan byte)."""
    tail = []
    for b in reversed(byte_vals):
        if b is None:
            break
        tail.append(b)
    tail.reverse()
    i = 0
    while i < len(tail):
        n = _utf8_len(tail[i])
        if i + n > len(tail):
            return tail[i:]
        i += n
    return []


class AksaraLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, vocab_size: int | None = None):
        self.tok = tokenizer
        v = vocab_size or len(tokenizer)
        pieces = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
        self.byte_of: list[int | None] = [
            int(p[3:5], 16) if p and len(p) == 6 and p.startswith("<0x") and p.endswith(">") else None for p in pieces
        ] + [None] * (v - len(pieces))
        self.byte_tok = {b: i for i, b in enumerate(self.byte_of) if b is not None}
        dec = [tokenizer.decode([i]).lstrip(" ") for i in range(len(pieces))]
        self.dep_start = torch.zeros(v, dtype=torch.bool)
        self.joiner_start = torch.zeros(v, dtype=torch.bool)
        self.bad_inside = torch.zeros(v, dtype=torch.bool)
        for i, t in enumerate(dec):
            if t and self.byte_of[i] is None:
                self.dep_start[i] = char_class(t[0]) == "dep"
                self.joiner_start[i] = t[0] in JOINERS
                self.bad_inside[i] = any(
                    (a in JOINERS and b in JOINERS)
                    or (char_class(b) == "dep" and char_class(a) not in ("base", "dep"))
                    for a, b in itertools.pairwise(t)
                )
        # byte ketiga yang melengkapi tanda dependen / joiner, per dua byte awal
        self.dep_third = {
            (0xE1, 0xAC): [self.byte_tok[t] for t in range(0x80, 0xC0) if char_class(chr(0x1B00 + t - 0x80)) == "dep"],
            (0xE1, 0xAD): [self.byte_tok[t] for t in range(0x80, 0xC0) if char_class(chr(0x1B40 + t - 0x80)) == "dep"],
        }
        self.joiner_third = [self.byte_tok[0x8C], self.byte_tok[0x8D]]

    def banned(self, ids: list[int]) -> torch.Tensor:
        """Mask token terlarang untuk langkah berikutnya, diberi urutan id sejauh ini."""
        tail = ids[-24:]
        pend = pending_bytes([self.byte_of[i] for i in tail])
        done = tail[: len(tail) - len(pend)]
        text = self.tok.decode(done, skip_special_tokens=True)
        prev = char_class(text[-1]) if text else "other"
        mask = self.bad_inside.clone()
        if not pend:
            if prev not in ("base", "dep"):
                mask |= self.dep_start
            if prev == "joiner":
                mask |= self.joiner_start
        elif len(pend) == 2:
            if tuple(pend) in self.dep_third and prev not in ("base", "dep"):
                mask[self.dep_third[tuple(pend)]] = True
            if tuple(pend) == (0xE2, 0x80) and prev == "joiner":
                mask[self.joiner_third] = True
        return mask

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        for b in range(input_ids.shape[0]):
            m = self.banned(input_ids[b].tolist()).to(scores.device)
            scores[b, m[: scores.shape[1]]] = -float("inf")
        return scores
