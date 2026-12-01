"""Transliterasi Unicode aksara Bali → Latin (ejaan Latin Bali sederhana), untuk validasi konverter.

Konverter Latin↔aksara dua arah yang lengkap adalah pekerjaan Fase 2; modul ini cukup untuk
membandingkan hasil konversi Bali Simbar dengan ejaan Latin di kamus.
"""

from __future__ import annotations

import re

CONS = {
    "ᬓ": "k",
    "ᬔ": "kh",
    "ᬕ": "g",
    "ᬖ": "gh",
    "ᬗ": "ng",
    "ᬘ": "c",
    "ᬙ": "ch",
    "ᬚ": "j",
    "ᬛ": "jh",
    "ᬜ": "ny",
    "ᬝ": "t",
    "ᬞ": "th",
    "ᬟ": "d",
    "ᬠ": "dh",
    "ᬡ": "n",
    "ᬢ": "t",
    "ᬣ": "th",
    "ᬤ": "d",
    "ᬥ": "dh",
    "ᬦ": "n",
    "ᬧ": "p",
    "ᬨ": "ph",
    "ᬩ": "b",
    "ᬪ": "bh",
    "ᬫ": "m",
    "ᬬ": "y",
    "ᬭ": "r",
    "ᬮ": "l",
    "ᬯ": "w",
    "ᬰ": "s",
    "ᬱ": "s",
    "ᬲ": "s",
    "ᬳ": "h",
}
INDEP = {
    "ᬅ": "a",
    "ᬆ": "a",
    "ᬇ": "i",
    "ᬈ": "i",
    "ᬉ": "u",
    "ᬊ": "u",
    "ᬋ": "re",
    "ᬌ": "re",
    "ᬍ": "le",
    "ᬎ": "le",
    "ᬏ": "é",
    "ᬐ": "ai",
    "ᬑ": "o",
    "ᬒ": "o",
}
SIGN = {
    "ᬵ": "a",
    "ᬶ": "i",
    "ᬷ": "i",
    "ᬸ": "u",
    "ᬹ": "u",
    "ᬺ": "re",
    "ᬻ": "re",
    "ᬼ": "le",
    "ᬽ": "le",
    "ᬾ": "é",
    "ᬿ": "ai",
    "ᭀ": "o",
    "ᭁ": "au",
    "ᭂ": "e",
    "ᭃ": "eu",
}
FINAL = {"ᬂ": "ng", "ᬃ": "r", "ᬄ": "h", "ᬁ": "m", "ᬀ": "m"}
DIGIT = {chr(0x1B50 + i): str(i) for i in range(10)}
PUNCT = {"᭞": ",", "᭟": ".", "᭝": ",", "᭛": "", "᭚": "", "᭠": "-"}
VIRAMA = "᭄"


def to_latin(s: str) -> str:
    out: list[str] = []
    pending = False  # konsonan terakhir masih membawa 'a' inheren
    prev_virama = False
    for ch in s:
        after_virama, prev_virama = prev_virama, (ch == VIRAMA and pending)
        if ch == "ᬳ" and after_virama:
            # konsonan akhir + gantungan ha = sambungan ke kata/suku berawal vokal ("aduk-aduk")
            out.append("a")
            pending = True
            continue
        if ch in CONS:
            out.append(CONS[ch] + "a")
            pending = True
        elif ch in SIGN and pending:
            out[-1] = out[-1][:-1] + SIGN[ch]
            pending = False
        elif ch == VIRAMA and pending:
            out[-1] = out[-1][:-1]
            pending = False
        elif ch in INDEP:
            out.append(INDEP[ch])
            pending = False
        elif ch in FINAL:
            out.append(FINAL[ch])
            pending = False
        elif ch in DIGIT:
            out.append(DIGIT[ch])
            pending = False
        elif ch in PUNCT:
            out.append(PUNCT[ch])
            pending = False
        elif ch in ("​", "‌", "‍"):
            continue
        else:
            out.append(ch)
            pending = False
    return "".join(out)


_H_SILENT = re.compile(r"(?<![bdgkptcj])h")


def compare_key(latin: str) -> str:
    """Kunci pembanding ejaan, menyamakan konvensi Latin Bali yang wajar:
    é/è → e; 'h' yang bukan bagian bh/dh/kh/... dibuang; ñc/ñj (ny+c/j) → nc/nj; gugus Cy/Cw → Ci/Cu
    (abyan ~ abian, ngwan ~ nguan); iy/uw → i/u; konsonan ganda dirapatkan (parwwa ~ parwa)."""
    s = latin.lower().replace("é", "e").replace("è", "e").replace("ê", "e").replace("ö", "eu")
    s = re.sub(r"[^a-z]", "", s)
    s = _H_SILENT.sub("", s).replace("ngh", "ng")
    s = s.replace("nyc", "nc").replace("nyj", "nj")
    s = re.sub(r"([^aiueo])y", r"\1i", s)
    s = re.sub(r"([^aiueo])w", r"\1u", s)
    s = s.replace("iy", "i").replace("uw", "u")
    return re.sub(r"([^aiueo])\1", r"\1", s)
