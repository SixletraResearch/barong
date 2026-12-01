"""Konverter Latin → aksara Bali berbasis aturan (kode sendiri). Arah balik: `translit.to_latin`.

Aturan (ejaan Latin Bali → pasang aksara yang umum):
- Vokal awal kata ditulis dengan ha (a → ᬳ, i → ᬳᬶ); vokal berurutan dipisah ha (baas → ᬩᬳᬲ᭄).
- i ᬶ, u ᬸ, e (pepet) ᭂ, é/è (taling) ᬾ, o ᭀ, ai ᬿ, au ᭁ.
- Akhir kata: ng → cecek ᬂ, r → surang ᬃ, h → bisah ᬄ, konsonan lain → adeg-adeg ᭄.
- Di tengah kata: r sebelum konsonan → surang; h sebelum konsonan → ha + gantungan (brahma); konsonan lain sebelum konsonan → gantungan
  (adeg-adeg + konsonan), termasuk ng (angka → ᬳᬗ᭄ᬓ) dan n sebelum c/j → nya (ancak → ᬳᬜ᭄ᬘᬓ᭄).
- Digraf mahaprana (kh gh ch jh th dh ph bh) → aksara mahaprana.

Yang TIDAK bisa diturunkan dari ejaan Latin (dan karena itu ditulis dengan aksara biasa): aksara murda
(ḍa, ṭa, ṇa), sa saga/sapa, vokal panjang (tedung, ulu sari, suku ilut), dan pilihan akara vs ha di awal
kata. Pilihan ini bagian dari "pasang aksara" yang harus dihafal; lihat evaluasi di reports/tokenizer.md.
"""

from __future__ import annotations

import re
import unicodedata

V = "᭄"
CONS = {
    "kh": "ᬔ",
    "gh": "ᬖ",
    "ch": "ᬙ",
    "jh": "ᬛ",
    "th": "ᬣ",
    "dh": "ᬥ",
    "ph": "ᬨ",
    "bh": "ᬪ",
    "ng": "ᬗ",
    "ny": "ᬜ",
    "k": "ᬓ",
    "g": "ᬕ",
    "c": "ᬘ",
    "j": "ᬚ",
    "t": "ᬢ",
    "d": "ᬤ",
    "n": "ᬦ",
    "p": "ᬧ",
    "b": "ᬩ",
    "m": "ᬫ",
    "y": "ᬬ",
    "r": "ᬭ",
    "l": "ᬮ",
    "w": "ᬯ",
    "s": "ᬲ",
    "h": "ᬳ",
    "f": "ᬧ",
    "v": "ᬯ",
    "z": "ᬚ",
    "q": "ᬓ",
    "x": "ᬓ᭄ᬲ",
}
VOWEL_SIGN = {"a": "", "i": "ᬶ", "u": "ᬸ", "e": "ᭂ", "é": "ᬾ", "è": "ᬾ", "o": "ᭀ", "ai": "ᬿ", "au": "ᭁ"}
FINAL = {"ng": "ᬂ", "r": "ᬃ", "h": "ᬄ"}
DIGITS = {str(i): chr(0x1B50 + i) for i in range(10)}
PUNCT = {",": "᭞", ".": "᭟", "?": "᭟", "!": "᭟", ";": "᭞", ":": "᭝"}

_TOKEN = re.compile(r"kh|gh|ch|jh|th|dh|ph|bh|ng|ny|ai|au|[a-zéè]")
_WORD = re.compile(r"[a-zéè]+|[0-9]|[^\sa-zéè0-9]")


def _units(word: str) -> list[tuple[str, str]]:
    """Kata → daftar (jenis, nilai): ('C', konsonan) / ('V', vokal).

    Ejaan Latin sering tidak membedakan pepet (e) dan taling (é). Heuristik: "e" di akhir kata dan pada
    "-eh" di akhir kata dibaca taling (bale, sané, beh); "e" lainnya pepet.
    """
    out = []
    for tok in _TOKEN.findall(word):
        out.append(("V", tok) if tok in VOWEL_SIGN else ("C", tok))
    if out and out[-1] == ("V", "e"):
        out[-1] = ("V", "é")
    if len(out) >= 2 and out[-1] == ("C", "h") and out[-2] == ("V", "e"):
        out[-2] = ("V", "é")
    # "ai"/"au" yang sebenarnya dua suku (mis. "baas" tidak terkena; "laut" → la-ut) dipisah bila
    # diikuti vokal lain tidak mungkin diketahui; ikut konvensi diftong.
    return out


def _syllable(cons: str, vowel: str) -> str:
    """Konsonan + vokal. rĕ dan lĕ wajib ra repa / la lenga, bukan ra/la + pepet."""
    if vowel == "e" and cons == "r":
        return "ᬋ"
    if vowel == "e" and cons == "l":
        return "ᬍ"
    return CONS[cons] + VOWEL_SIGN[vowel]


def word_to_bali(word: str) -> str:
    units = _units(word)
    out: list[str] = []
    i = 0
    n = len(units)
    prev_vowel_or_start = True  # vokal di posisi ini butuh pembawa (ha)
    while i < n:
        kind, val = units[i]
        if kind == "V":
            if prev_vowel_or_start:
                # pembawa vokal: awal kata/sesudah a,e → ha; sesudah i/é → ya; sesudah u/o → wa (tiang → ᬢᬶᬬᬂ)
                prev = units[i - 1][1] if i > 0 and units[i - 1][0] == "V" else ""
                carrier = "ᬬ" if prev in ("i", "é", "è", "ai") else ("ᬯ" if prev in ("u", "o", "au") else "ᬳ")
                out.append(carrier + VOWEL_SIGN[val])
            prev_vowel_or_start = True
            i += 1
            continue
        # konsonan
        nxt = units[i + 1] if i + 1 < n else None
        if nxt is None:  # akhir kata
            out.append(FINAL.get(val, CONS[val] + V))
            break
        if nxt[0] == "V":
            out.append(_syllable(val, nxt[1]))
            i += 2
            prev_vowel_or_start = True
            continue
        # konsonan diikuti konsonan: tanda akhir (r, h) atau gugus gantungan
        if val == "r" and out:
            out.append(FINAL[val])
            i += 1
            continue
        base = "ny" if (val == "n" and nxt[1] in ("c", "j")) else val
        cluster = CONS[base]
        i += 1
        while i < n and units[i][0] == "C":
            cur = units[i][1]
            after = units[i + 1] if i + 1 < n else None
            if after is None:  # konsonan terakhir kata setelah gugus: tetap gantungan + adeg-adeg
                cluster += V + CONS[cur] + V
                i += 1
                break
            i += 1
            if after[0] == "V" and cur in ("r", "l") and after[1] == "e":
                cluster += "ᬺ" if cur == "r" else "ᬼ"  # gantungan rĕ/lĕ → ra repa / la lenga (tanda)
                i += 1
                break
            cluster += V + CONS[cur]
            if after[0] == "V":
                cluster += VOWEL_SIGN[after[1]]
                i += 1
                break
        out.append(cluster)
        prev_vowel_or_start = True
    return "".join(out)


def latin_to_bali(text: str, *, keep_spaces: bool = True) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    parts = []
    for tok in _WORD.findall(text):
        if tok in DIGITS:
            parts.append(DIGITS[tok])
        elif tok[0] in "abcdefghijklmnopqrstuvwxyzéè":
            parts.append(word_to_bali(tok))
        elif tok in PUNCT:
            parts.append(PUNCT[tok])
        elif tok == "-":
            parts.append(" " if keep_spaces else "")
        else:
            parts.append(tok)
    sep = " " if keep_spaces else ""
    s = sep.join(parts)
    s = re.sub(r" ([᭞᭟᭝])", r"\1", s)
    return unicodedata.normalize("NFC", s)


# ---------------------------------------------------------------- normalisasi untuk evaluasi "longgar"
_LOOSE = str.maketrans(
    {
        "ᬝ": "ᬢ",
        "ᬞ": "ᬣ",
        "ᬟ": "ᬤ",
        "ᬠ": "ᬥ",
        "ᬡ": "ᬦ",
        "ᬰ": "ᬲ",
        "ᬱ": "ᬲ",  # murda/sa → biasa
        "ᬵ": "",
        "ᬷ": "ᬶ",
        "ᬹ": "ᬸ",
        "ᬆ": "ᬅ",
        "ᬈ": "ᬇ",
        "ᬊ": "ᬉ",  # vokal panjang → pendek
        "​": "",
        "‌": "",
        "‍": "",
    }
)


def loose(s: str) -> str:
    """Bentuk pembanding: murda → biasa, vokal panjang → pendek, akara → ha, tanpa spasi/tanda baca."""
    s = unicodedata.normalize("NFD", s).translate(_LOOSE)
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"^ᬅ", "ᬳ", s)
    s = s.replace("ᬭᭂ", "ᬋ").replace("ᬮᭂ", "ᬍ").replace("\u1b44ᬭᭂ", "ᬺ")
    return re.sub(r"[\s᭞᭟᭝᭛]", "", s)


# ---------------------------------------------------------------- mode leksikon
def load_lexicon(path: str | None = None) -> dict[str, str]:
    """Kata Latin (huruf kecil) → aksara Unicode dari entri kamus BASAibu yang lolos round-trip."""
    import gzip
    import json
    from pathlib import Path

    p = (
        Path(path)
        if path
        else Path(__file__).resolve().parents[3] / "data" / "lexicon" / "basaibu_dictionary.jsonl.gz"
    )
    lex: dict[str, str] = {}
    with gzip.open(p, "rt") as fh:
        for line in fh:
            e = json.loads(line)
            w = e["word"].lower()
            if e.get("aksara_roundtrip_ok") and " " not in w and "-" not in w:
                lex.setdefault(w, e["aksara"].replace(" ", ""))
    return lex


def latin_to_bali_lex(text: str, lexicon: dict[str, str], *, keep_spaces: bool = True) -> tuple[str, float]:
    """Seperti latin_to_bali, tetapi kata yang ada di leksikon memakai ejaan aksara kamus.
    Mengembalikan (teks, porsi kata yang ditemukan di leksikon)."""
    text = unicodedata.normalize("NFC", text.lower())
    parts, hit, words = [], 0, 0
    for tok in _WORD.findall(text):
        if tok[0] in "abcdefghijklmnopqrstuvwxyzéè":
            words += 1
            if tok in lexicon:
                hit += 1
                parts.append(lexicon[tok])
            else:
                parts.append(word_to_bali(tok))
        else:
            parts.append(latin_to_bali(tok, keep_spaces=keep_spaces))
    s = (" " if keep_spaces else "").join(parts)
    s = re.sub(r" ([᭞᭟᭝])", r"\1", s)
    return unicodedata.normalize("NFC", s), hit / max(1, words)
