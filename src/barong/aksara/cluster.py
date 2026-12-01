"""Segmentasi gugus aksara Bali (suku kata ortografis), aturan sendiri.

UAX #29 (\\X) TIDAK cukup untuk aksara Bali: adeg-adeg (U+1B44) dianggap "extend" sehingga
gantungan (konsonan + adeg-adeg + konsonan) dipecah menjadi dua gugus. Untuk Barong satu gugus =

    DASAR [rerekan] ( adeg-adeg [ZWJ] KONSONAN [rerekan] )* SANDANGAN* [adeg-adeg [ZWNJ]]

DASAR = konsonan atau aksara swara; SANDANGAN = tanda vokal (U+1B35–1B43) dan tanda akhir
(ulu ricem/ulu candra/cecek/surang/bisah, U+1B00–1B04). Adeg-adeg di akhir gugus (tanpa konsonan
sesudahnya) = konsonan mati di akhir kata. Karakter selain aksara Bali memakai gugus grafem UAX #29.
"""

from __future__ import annotations

import regex

_BASE = "[ᬅ-ᬳᭅ-ᭌ]"
_CONS = "[ᬓ-ᬳᭅ-ᭌ]"
_MARK = "[ᬀ-ᬄᬵ-ᭃ᭫-᭳]"
_NUKTA = "᬴"
_VIRAMA = "᭄"
CLUSTER_RE = regex.compile(
    rf"{_BASE}{_NUKTA}?(?:{_VIRAMA}‍?{_CONS}{_NUKTA}?)*{_MARK}*(?:{_VIRAMA}‌?)?|\X",
    regex.V1,
)


def is_bali(ch: str) -> bool:
    return "ᬀ" <= ch <= "᭿"


def clusters(text: str) -> list[str]:
    return CLUSTER_RE.findall(text)


def spans(text: str) -> list[tuple[int, int]]:
    """(awal, akhir) indeks karakter tiap gugus."""
    return [m.span() for m in CLUSTER_RE.finditer(text)]


def bali_cluster_spans(text: str) -> list[tuple[int, int]]:
    """Hanya gugus aksara Bali yang terdiri dari >1 code point (yang bisa terpotong tokenizer)."""
    return [(a, b) for a, b in spans(text) if b - a > 1 and is_bali(text[a])]
