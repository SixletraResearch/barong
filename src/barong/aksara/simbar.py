"""Konverter teks berfont Bali Simbar (Bali Simbar-B, Bali Simbar Dwijendra) → Unicode aksara Bali.

Font Bali Simbar memetakan huruf Latin/Latin-1 ke glyph aksara, sehingga teks yang disalin dari
situs/PDF berfont ini terlihat seperti "ÁdÉi" (= ᬅᬤ᭄ᬭᬶ, "adri"). Nama glyph di font hanya generik
(A, Aacute, ...), jadi tabel di bawah disusun dari:
  1. tabel glyph font yang dirender dan dibandingkan dengan Noto Sans Balinese, dan
  2. inferensi dari pasangan kata Latin ↔ aksara di kamus BASAibu (lihat reports/aksara_converter.md),
     dengan validasi round-trip (aksara → Latin dibandingkan dengan ejaan Latin kamus).

Perbedaan urutan: Bali Simbar mengetik taling (ᬾ) SEBELUM konsonan (urutan visual), Unicode
menyimpannya SESUDAH gugus konsonan (urutan logis). taling + konsonan + tedung = ᭀ (o).
Kode yang belum yakin ditandai di UNSURE dan dilaporkan per dokumen.
"""

from __future__ import annotations

import re
import unicodedata

V = "᭄"  # adeg-adeg (virama); gantungan = V + konsonan

# kelas token: C konsonan/huruf dasar, G gantungan, S tanda vokal sesudah, T taling (sebelum),
# O tedung, F tanda akhir (cecek/surang/bisah/ulu candra), A adeg-adeg, P tanda baca/angka, Z buang
TABLE: dict[str, tuple[str, str]] = {
    # konsonan dasar (huruf kecil = aksara wreastra)
    "h": ("C", "ᬳ"),
    "n": ("C", "ᬦ"),
    "c": ("C", "ᬘ"),
    "r": ("C", "ᬭ"),
    "k": ("C", "ᬓ"),
    "d": ("C", "ᬤ"),
    "t": ("C", "ᬢ"),
    "s": ("C", "ᬲ"),
    "w": ("C", "ᬯ"),
    "l": ("C", "ᬮ"),
    "m": ("C", "ᬫ"),
    "g": ("C", "ᬕ"),
    "b": ("C", "ᬩ"),
    "\\": ("C", "ᬗ"),
    "p": ("C", "ᬧ"),
    "j": ("C", "ᬚ"),
    "y": ("C", "ᬬ"),
    "z": ("C", "ᬜ"),
    "Z": ("C", "ᬜ"),
    # huruf kapital = bentuk lebar dari konsonan yang sama (dipakai bersama ÿ untuk tedung), BUKAN
    # aksara mahaprana: K/G/P sebagai kha/gha/pha gagal total di round-trip kamus (ejaan Latin tanpa "h").
    "K": ("C", "ᬓ"),
    "G": ("C", "ᬕ"),
    "P": ("C", "ᬧ"),
    "D": ("C", "ᬤ"),
    "T": ("C", "ᬢ"),
    "N": ("C", "ᬦ"),
    "B": ("C", "ᬩ"),
    "S": ("C", "ᬲ"),
    "L": ("C", "ᬮ"),
    "C": ("C", "ᬘ"),
    "H": ("C", "ᬳ"),
    "M": ("C", "ᬫ"),
    "W": ("C", "ᬯ"),
    "Y": ("C", "ᬬ"),
    "R": ("C", "ᬭ"),
    "]": ("C", "ᬲ"),
    "£": ("C", "ᬗ"),
    "v": ("C", "ᬩ"),
    # x: na rambat (bentuknya cocok dengan ᬡ di Noto; Latin tidak membedakan n/ṇ)
    "x": ("C", "ᬡ"),
    # swara / huruf khusus
    "Á": ("C", "ᬅ"),
    "ú": ("C", "ᬉ"),
    "O": ("C", "ᬑ"),
    "Ï": ("C", "ᬋ"),
    "ò": ("C", "ᬍ"),
    # gantungan
    "Ð": ("G", V + "ᬓ"),
    "á": ("G", V + "ᬕ"),
    "é": ("G", V + "ᬚ"),
    "Ñ": ("G", V + "ᬤ"),
    "Ó": ("G", V + "ᬢ"),
    "ã": ("G", V + "ᬩ"),
    "æ": ("G", V + "ᬧ"),
    "à": ("G", V + "ᬫ"),
    "Þ": ("G", V + "ᬮ"),
    "ê": ("G", V + "ᬬ"),
    "Ù": ("G", V + "ᬯ"),
    "Ú": ("G", V + "ᬯ"),
    "Â": ("G", V + "ᬦ"),
    "Ç": ("G", V + "ᬘ"),
    "É": ("G", V + "ᬭ"),
    "Î": ("G", V + "ᬭ"),
    "À": ("G", V + "ᬳ"),
    "¯": ("G", V + "ᬮ"),
    "ñ": ("G", V + "ᬜ"),
    "í": ("G", V + "ᬬ"),
    "®": ("G", V + "ᬩ"),
    "Ë": ("G", V + "ᬭ"),
    "ß": ("G", V + "ᬫ"),
    "Ò": ("G", V + "ᬤ"),
    "×": ("G", V + "ᬲ"),
    "Š": ("G", V + "ᬲ"),
    "ç": ("G", V + "ᬧ"),
    "å": ("G", V + "ᬢ"),  # Dwijendra
    # tanda vokal sesudah konsonan
    "i": ("S", "ᬶ"),
    "ø": ("S", "ᬶ"),
    "I": ("S", "ᬷ"),
    "ù": ("S", "ᬷ"),
    "u": ("S", "ᬸ"),
    "¡": ("S", "ᬸ"),
    "Û": ("S", "ᬸ"),
    "±": ("S", "ᬸ"),
    "U": ("S", "ᬹ"),
    ")": ("S", "ᭂ"),
    "Ê": ("S", "ᬺ"),
    "&": ("S", "ᬶᬂ"),
    "%": ("S", "ᭂᬂ"),
    "^": ("S", "ᬶᬃ"),
    "$": ("S", "ᭂᬃ"),
    "o": ("O", "ᬵ"),
    "e": ("T", "ᬾ"),
    "E": ("T", "ᬾ"),
    "*": ("F", "ᬂ"),
    ";": ("F", "ᬄ"),
    "(": ("F", "ᬃ"),
    # ÿ: tedung untuk huruf lebar (R, Y, Z) bila taling menunggu ("eRÿ" = ro); selain itu pengatur jarak
    "ÿ": ("Y", "ᬵ"),
    "/": ("A", V),
    # tanda baca & angka
    ",": ("P", "᭞"),
    ".": ("P", "᭟"),
    ":": ("P", "᭝"),
    ">": ("P", "᭛"),
    "0": ("P", "᭐"),
    "1": ("P", "᭑"),
    "3": ("P", "᭓"),
    "4": ("P", "᭔"),
    "5": ("P", "᭕"),
    "6": ("P", "᭖"),
    "7": ("P", "᭗"),
    "8": ("P", "᭘"),
    "9": ("P", "᭙"),
    # glyph pengatur jarak / kosong di font
    "¾": ("Z", ""),
    "¿": ("Z", ""),
    "-": ("Z", ""),  # "-" = pemenggal baris di PDF
}
# gugus multi-karakter (dicek lebih dulu)
MULTI: dict[str, tuple[str, str]] = {
    "uæ": ("G", V + "ᬱ"),  # gantungan sa sapa digambar sebagai kaki + gantungan pa
}
# murda vs biasa tidak bisa dibedakan dari ejaan Latin; pilihan default = aksara biasa
UNSURE = set("DTNS]x×Šò") | {"2", "uæ"}
_WIDE = set("KGPDTNBSLCHMWYRZ]")
_DIGITS = set("0123456789")


def _tokens(s: str):
    i = 0
    while i < len(s):
        two = s[i : i + 2]
        if two in MULTI:
            yield two, MULTI[two]
            i += 2
            continue
        ch = s[i]
        if ch == "2":  # homoglif: angka dua ᭒ di antara angka, selain itu la lenga ᬍ
            near_digit = (i > 0 and s[i - 1] in _DIGITS) or (i + 1 < len(s) and s[i + 1] in _DIGITS)
            yield ch, ("P", "᭒") if near_digit else ("C", "ᬍ")
        elif "ᬀ" <= ch <= "᭿" or ch in "​‌‍":
            yield ch, ("U", ch)  # sudah Unicode
        elif ch.isspace():
            yield ch, ("W", ch)
        elif ch in TABLE:
            yield ch, TABLE[ch]
        else:
            yield ch, ("X", ch)  # tidak dikenal: dibiarkan, dihitung sebagai galat
        i += 1


def convert(s: str, *, keep_spaces: bool = False, drop_unknown: bool = True) -> tuple[str, int]:
    """Mengembalikan (teks Unicode, jumlah kode tak dikenal). Spasi antar suku kata dibuang kecuali keep_spaces.
    Kode tak dikenal dibuang dari keluaran (drop_unknown) tetapi selalu dihitung, supaya teks dengan banyak
    kode tak dikenal bisa disaring tanpa menyisipkan huruf Latin acak ke dalam aksara."""
    out: list[str] = []
    unknown = 0
    syl: list[str] = []  # gugus aktif: dasar + gantungan + vokal + akhir
    taling = False
    tedung = False

    def flush():
        nonlocal syl, taling, tedung
        if not syl:
            if taling:  # taling yatim
                out.append("ᬾ")
            taling = tedung = False
            return
        base = [x for x in syl if not x.startswith("\x00")]
        vow = [x[1:] for x in syl if x.startswith("\x00")]
        vowel = ""
        if taling and tedung:
            vowel = "ᭀ"
        elif taling:
            vowel = "ᬾ"
        elif tedung:
            vowel = "ᬵ"
        # tanda vokal lain (ulu, suku, pepet, ...) setelah vokal taling/tedung; akhir (cecek dsb.) paling belakang
        signs = [v for v in vow if v not in ("ᬂ", "ᬄ", "ᬃ", V)]
        finals = [v for v in vow if v in ("ᬂ", "ᬄ", "ᬃ")]
        virama = [v for v in vow if v == V]
        out.append("".join(base) + vowel + "".join(signs) + "".join(finals) + "".join(virama))
        syl = []
        taling = tedung = False

    toks = [t for t in _tokens(s) if keep_spaces or t[1][0] != "W"]
    for idx, (ch, (cls, val)) in enumerate(toks):
        if cls == "T" and syl and idx + 1 < len(toks) and toks[idx + 1][1][0] == "G":
            taling = True  # mis. "hmeæ¯op/" (amplop): taling diketik di antara dasar dan gantungan
            continue
        if cls == "C":
            flush_needed = bool(syl)
            if flush_needed:
                pend_taling = taling and not syl  # tidak terjadi; taling sudah milik gugus sebelumnya
                flush()
                taling = pend_taling
            syl = [val]
        elif cls == "G":
            if syl:
                syl.append(val)
            else:
                out.append(val)
        elif cls == "S":
            if syl:
                syl.append("\x00" + val)
            else:
                out.append(val)
        elif cls == "Y":
            # ÿ = tedung hanya langsung setelah huruf lebar ber-taling ("eRÿ" = ro); selain itu pengatur jarak
            if syl and taling and idx > 0 and toks[idx - 1][0] in _WIDE:
                tedung = True
        elif cls == "O":
            if syl:
                tedung = True
            else:
                out.append(val)
        elif cls == "T":
            flush()
            taling = True
        elif cls == "F":
            if syl:
                syl.append("\x00" + val)
            else:
                out.append(val)
        elif cls == "A":
            if syl:
                syl.append("\x00" + V)
                flush()
            else:
                out.append(V)
        elif cls in ("P", "U"):
            flush()
            out.append(val)
        elif cls == "W":
            if keep_spaces:
                flush()
                out.append(val)
        elif cls == "Z":
            continue
        else:
            unknown += 1
            if not drop_unknown:
                flush()
                out.append(val)
    flush()
    return unicodedata.normalize("NFC", "".join(out)), unknown


# ---------------------------------------------------------------- deteksi
# Kode yang hampir tidak pernah muncul di ejaan Latin Bali/Indonesia (é sengaja tidak masuk: taling Latin).
_LEGACY_HINT = re.compile(r"[ÀÁÂÇÉÎÏÐÑÓÙÚÛÞàáãæêòø¡¾ÿ¯ßË×Š$\\/;)(*]")


def looks_like_simbar(s: str) -> bool:
    """Heuristik untuk span tanpa nama font yang jelas: ≥3 huruf, ≥2 kode khas Bali Simbar (≥10% karakter),
    vokal Latin ≤50% (kode Bali Simbar sendiri memakai e/o/i/u untuk sandangan). Penomoran "1)" tidak lolos."""
    if not s or any("\u1b00" <= c <= "\u1b7f" for c in s):
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 3:
        return False
    vowels = sum(c in "aiueoAIUEO" for c in letters)
    hints = len(_LEGACY_HINT.findall(s))
    return hints >= 2 and hints >= 0.1 * len(s.replace(" ", "")) and vowels <= 0.5 * len(letters)
