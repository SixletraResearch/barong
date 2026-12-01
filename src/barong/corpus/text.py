"""Normalisasi teks dan penanda per dokumen (skrip, register, Kawi, usada, teks sakral, font lama).

Semua penanda di sini HEURISTIK berbasis daftar kata/aturan buatan sendiri, belum divalidasi
penutur asli. Sampel per label ditulis ke data/review/ untuk diperiksa.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# ---------------------------------------------------------------- normalisasi
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u0080-\u009f]")
_SPACES = re.compile(r"[ \t  -   　]+")
_MANY_NL = re.compile(r"\n{3,}")


def normalize(text: str) -> str:
    """NFC, buang karakter kontrol, satukan spasi, rapikan baris kosong.

    ZWSP/ZWNJ/ZWJ (U+200B–U+200D) TIDAK dibuang: di aksara Bali ZWNJ mencegah pembentukan
    gantungan dan ZWSP dipakai sebagai titik pemenggalan baris. Keputusannya di Fase 2.
    """
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _CTRL.sub("", text)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _MANY_NL.sub("\n\n", text).strip()


# ---------------------------------------------------------------- skrip
BALI = re.compile(r"[ᬀ-᭿]")
LATIN_LETTER = re.compile(r"[A-Za-zÀ-ɏḀ-ỿ]")


def script_stats(text: str) -> tuple[int, int]:
    return len(BALI.findall(text)), len(LATIN_LETTER.findall(text))


def script_tag(n_bali: int, n_latin: int) -> str:
    tot = n_bali + n_latin
    if tot == 0:
        return "lain"
    f = n_bali / tot
    return "aksara" if f >= 0.8 else ("latin" if f <= 0.05 else "campuran")


# ---------------------------------------------------------------- transliterasi kasar (hanya untuk deteksi)
# Konverter Latin↔aksara yang sebenarnya dibuat di Fase 2. Ini versi minimal untuk mencari
# kata penanda di teks aksara; keluaran disederhanakan ke ASCII.
_CONS = dict(
    zip(
        range(0x1B13, 0x1B34),
        "ka kha ga gha nga ca cha ja jha nya ta tha da dha na ta tha da dha na pa pha ba bha ma ya ra la wa sa sa sa ha".split(),
    )
)
_INDEP = {
    0x1B05: "a",
    0x1B06: "a",
    0x1B07: "i",
    0x1B08: "i",
    0x1B09: "u",
    0x1B0A: "u",
    0x1B0B: "re",
    0x1B0C: "re",
    0x1B0D: "le",
    0x1B0E: "le",
    0x1B0F: "e",
    0x1B10: "ai",
    0x1B11: "o",
    0x1B12: "o",
}
_VSIGN = {
    0x1B35: "a",
    0x1B36: "i",
    0x1B37: "i",
    0x1B38: "u",
    0x1B39: "u",
    0x1B3A: "re",
    0x1B3B: "re",
    0x1B3C: "le",
    0x1B3D: "le",
    0x1B3E: "e",
    0x1B3F: "ai",
    0x1B40: "o",
    0x1B41: "au",
    0x1B42: "e",
    0x1B43: "eu",
}
_FINAL = {0x1B00: "m", 0x1B01: "m", 0x1B02: "ng", 0x1B03: "r", 0x1B04: "h"}
_PUNCT = {0x1B5A: " ", 0x1B5B: " ", 0x1B5C: " ", 0x1B5D: ", ", 0x1B5E: ", ", 0x1B5F: ". ", 0x1B60: "-"}


def rough_translit(text: str) -> str:
    out: list[str] = []
    pending = False  # apakah konsonan terakhir masih membawa vokal inheren 'a'
    for ch in text:
        cp = ord(ch)
        if cp in _CONS:
            out.append(_CONS[cp])
            pending = True
        elif cp in _VSIGN and pending:
            out[-1] = out[-1][:-1] + _VSIGN[cp]
            pending = False
        elif cp == 0x1B44 and pending:  # adeg-adeg
            out[-1] = out[-1][:-1]
            pending = False
        elif cp in _INDEP:
            out.append(_INDEP[cp])
            pending = False
        elif cp in _FINAL:
            out.append(_FINAL[cp])
            pending = False
        elif 0x1B50 <= cp <= 0x1B59:
            out.append(str(cp - 0x1B50))
            pending = False
        elif cp in _PUNCT:
            out.append(_PUNCT[cp])
            pending = False
        elif cp in (0x200B, 0x200C, 0x200D, 0x1B34):
            continue
        else:
            out.append(ch)
            pending = False
    return "".join(out)


def latin_view(text: str, n_bali: int) -> str:
    """Teks Latin untuk pencarian penanda: aksara ditransliterasi kasar kalau ada."""
    return (rough_translit(text) if n_bali else text).lower()


# ---------------------------------------------------------------- register (anggah-ungguhing basa)
# Pasangan kata alus (singgih/madia) vs andap (sor/kasar). Kata yang juga umum di bahasa
# Indonesia (ada, apa, di, ini) sengaja tidak dipakai.
ALUS = set(
    """tiang titiang ragane jero ida dane punika puniki nika niki sampun nenten ten wenten rauh meriki
sareng ngajeng ngrayunang becik akeh kantun sakadi mangkin driki irika malih sane tur miwah kayun ngandika
durung raris kenten sapunapi napi nggih inggih matur nunas mapamit sampunang pisan rahajeng sira""".split()
)
ANDAP = set(
    """icang cang kai wake cai nyai iba ento ene suba sing tusing tuara teka mai ajak ngamah melah liu
enu buka jani dini ditu buin ane nyak ngomong konden laut keto kenken kengken nyen dadi""".split()
)
_WORD = re.compile(r"[a-zéèēěâāîīûū]+")


def register_scores(lat: str) -> tuple[int, int, int]:
    words = _WORD.findall(lat)
    a = sum(w in ALUS for w in words)
    s = sum(w in ANDAP for w in words)
    return a, s, len(words)


def register_tag(a: int, s: int, n: int) -> str:
    if n < 20 or (a + s) < 0.01 * n:
        return "netral"
    if a >= 2 * s:
        return "alus"
    if s >= 2 * a:
        return "andap"
    return "campuran"


# ---------------------------------------------------------------- Kawi
KAWI_MARKERS = re.compile(
    r"(?:h?ikang|mwang|kunang|nihan|lingnya|kalinganya|sakwehning|umilu|mangkana|ndah|sang hyang)"
)
KAWI_GENRE = re.compile(r"\b(kakawin|kekawin|parwa|kidung|wrhaspati|tattwa)\b", re.I)


def kawi_score(lat: str) -> float:
    """Jumlah penanda Kawi per 1000 karakter (substring, karena aksara tidak berspasi)."""
    return 1000 * len(KAWI_MARKERS.findall(lat)) / max(1, len(lat))


# ---------------------------------------------------------------- usada & teks sakral (DECISIONS §10)
USADA = re.compile(r"\busa(?:d|dh)a\b", re.I)
SACRED_TITLE = re.compile(
    r"\b(puja|mantra[m]?|stawa|stuti|japa|pangastawa[n]?|pawintenan|kawisesan|kawisesaning|pangwisesan|"
    r"paramarahasia|wisik|pangleakan|pangiwa|pengiwa)\b|^weda\b",
    re.I,
)
# Suku kata/kata khas mantra. "om" dihitung terpisah (setengah bobot) karena muncul di salam
# umum ("Om Swastyastu") dan judul film; nama orang Bali seperti "Mantra"/"Japa" tidak dipakai.
MANTRA_STRONG = (
    "namah",
    "namo",
    "swaha",
    "svaha",
    "swāhā",
    "phat",
    "hrang",
    "hring",
    "hrung",
    "hrum",
    "hrim",
    "sryam",
    "bhur",
    "bhuwah",
    "bhuvah",
)
_MANTRA_RE = re.compile(r"\b(?:" + "|".join(MANTRA_STRONG) + r")\b")
_OM_RE = re.compile(r"\b(?:om|oṁ|ong)\b")
OMKARA = "\u1b12\u1b01"  # ᬒᬁ


def mantra_density(lat: str, raw: str, aksara_heavy: bool) -> tuple[float, int]:
    """(kata mantra per 100 kata, jumlah jenis kata mantra kuat yang berbeda).

    Teks aksara tidak berspasi, jadi dicari sebagai substring dan jumlah kata ≈ huruf/5.
    """
    if aksara_heavy:
        hits = {w: lat.count(w) for w in MANTRA_STRONG}
        strong = sum(hits.values())
        om = raw.count(OMKARA)
        words = max(1, sum(c.isalpha() for c in lat) / 5)
    else:
        found = _MANTRA_RE.findall(lat)
        hits = Counter(found)
        strong = len(found)
        om = len(_OM_RE.findall(lat))
        words = max(1, len(_WORD.findall(lat)))
    types = sum(1 for v in hits.values() if v)
    return 100 * (strong + 0.5 * om) / words, types


def sacred_reason(
    title: str, categories: list[str], lat: str, raw: str, *, title_rule: bool, aksara_heavy: bool, usada: bool
) -> str | None:
    """Alasan pengecualian (DECISIONS §10), atau None.

    title_rule: aturan judul hanya untuk judul naskah (Wikisource); untuk sumber lain hanya kategori,
    karena "Mantra"/"Japa" juga nama orang. Usada tidak dikecualikan oleh kepadatan mantra (§10:
    usada boleh masuk sebagai teks budaya); kepadatannya tetap dicatat di tags.
    """
    hay = " ".join([title, *categories]) if title_rule else " ".join(categories)
    m = SACRED_TITLE.search(hay)
    if m:
        return f"judul/kategori: {m.group(0)}"
    d, types = mantra_density(lat, raw, aksara_heavy)
    if not usada and d >= 2.0 and types >= 2 and len(lat) > 300:
        return f"kepadatan mantra {d:.1f}/100 kata, {types} jenis"
    return None


# ---------------------------------------------------------------- font lama (Bali Simbar dsb.)
# Teks berfont lama muncul sebagai huruf Latin/Latin-1 acak penuh tanda baca. Konversinya butuh
# tabel pemetaan glyph font tersebut, yang belum ada; di sini hanya dideteksi dan dihitung.
# Hanya simbol/huruf Latin-1 yang jarang dipakai bahasa Bali/Indonesia (bukan "|" markup tabel).
_ODD = re.compile(r"[¡-¿ÀÂÃÄÅÆÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞßñòóôõö÷øùúûüýþÿ]")


def legacy_font_suspect(text: str) -> bool:
    lines = [ln for ln in text.split("\n") if len(ln) >= 20]
    if not lines:
        return False
    bad = sum(len(_ODD.findall(ln)) / len(ln) >= 0.15 for ln in lines)
    return bad / len(lines) >= 0.2
