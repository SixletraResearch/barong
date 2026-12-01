"""Constrained decoding aksara: tanda dependen tanpa huruf dasar dan ZWNJ ganda tidak bisa dihasilkan."""

import itertools
from pathlib import Path

import pytest

TOK = Path(__file__).resolve().parents[1] / "data" / "tokenizers" / "unigram-32k" / "tokenizer.json"
pytestmark = pytest.mark.skipif(not TOK.exists(), reason="tokenizer belum dibangun")


@pytest.fixture(scope="module")
def proc():
    from transformers import PreTrainedTokenizerFast

    from barong.aksara.constrain import AksaraLogitsProcessor

    tok = PreTrainedTokenizerFast(tokenizer_file=str(TOK))
    return tok, AksaraLogitsProcessor(tok)


def ids_of(tok, s):
    return tok(s, add_special_tokens=False).input_ids


def test_char_class_and_pending():
    from barong.aksara.constrain import char_class, pending_bytes

    assert [char_class(c) for c in "ᬦᬾ᭄‌ a"] == ["base", "dep", "dep", "joiner", "other", "other"]
    assert pending_bytes([None, 0xE1, 0xAC]) == [0xE1, 0xAC]
    assert pending_bytes([0xE1, 0xAC, 0xBE, 0xE1]) == [0xE1]
    assert pending_bytes([0xE1, 0xAC, 0xBE]) == [] and pending_bytes([None]) == []


def test_floating_mark_via_bytes_is_blocked(proc):
    tok, p = proc
    taling = p.byte_tok[0xBE]  # E1 AC BE = U+1B3E taling
    after_space = ids_of(tok, "ᬦ ") + [p.byte_tok[0xE1], p.byte_tok[0xAC]]
    assert p.banned(after_space)[taling]
    after_base = ids_of(tok, "ᬦ") + [p.byte_tok[0xE1], p.byte_tok[0xAC]]
    assert not p.banned(after_base)[taling]
    assert not p.banned(after_space)[p.byte_tok[0xA6]]  # E1 AC A6 = ᬦ (huruf dasar) tetap boleh


def test_double_zwnj_is_blocked(proc):
    tok, p = proc
    zwnj = tok.convert_tokens_to_ids("‌")
    assert p.banned(ids_of(tok, "ᬦ᭄‌"))[zwnj]
    assert not p.banned(ids_of(tok, "ᬦ᭄"))[zwnj]


def test_generate_never_emits_blocked_sequences(proc):
    """Model palsu yang selalu ingin menulis ` <taling>` lewat byte: dengan prosesor, taling tidak pernah melayang."""
    import torch

    from barong.aksara.constrain import char_class

    tok, p = proc
    want = [tok.convert_tokens_to_ids("▁"), p.byte_tok[0xE1], p.byte_tok[0xAC], p.byte_tok[0xBE]]
    ids = ids_of(tok, "ᬦ")
    for step in range(12):
        scores = torch.zeros(1, len(tok))
        scores[0, want[step % 4]] = 10.0
        scores[0, p.byte_tok[0xA6]] = 5.0  # alternatif: huruf ᬦ
        ids.append(int(p(torch.tensor([ids]), scores).argmax()))
    text = tok.decode(ids)
    assert all(
        not (char_class(b) == "dep" and char_class(a) not in ("base", "dep")) for a, b in itertools.pairwise(text)
    )


def test_tokens_with_internal_double_joiner_always_blocked(proc):
    tok, p = proc
    bad = [i for i in range(len(tok)) if "\u200c\u200c" in tok.decode([i])]
    assert bad and all(p.banned(ids_of(tok, "ᬦ"))[i] for i in bad)
    assert not p.banned(ids_of(tok, "ᬦ"))[tok.convert_tokens_to_ids("\u200c")]
