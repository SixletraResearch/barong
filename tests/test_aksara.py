import pytest

from barong.aksara import simbar, translit

CASES = [
    ("ÁdÉi", "ᬅᬤ᭄ᬭᬶ", "adri"),  # contoh pemilik: BASAibu /Adri
    ("hebon/", "ᬳᬩᭀᬦ᭄", "abon"),  # taling + konsonan + tedung → ᭀ (urutan logis Unicode)
    ("hmeæ¯op/", "ᬳᬫ᭄ᬧ᭄ᬮᭀᬧ᭄", "amplop"),  # taling diketik di antara dasar dan gantungan
    ("hdukÀduk/", "ᬳᬤᬸᬓ᭄ᬳᬤᬸᬓ᭄", "aduk-aduk"),  # gantungan ha untuk kata ulang
    ("ebo eRÿ s/", "ᬩᭀᬭᭀᬲ᭄", "boros"),  # huruf lebar + ÿ = tedung
    ("hzÇk/", "ᬳᬜ᭄ᬘᬓ᭄", "ancak"),  # ñc ditulis "nc" di Latin
    ("hnÓ&hnÓ&", "ᬳᬦ᭄ᬢᬶᬂᬳᬦ᭄ᬢᬶᬂ", "anting-anting"),  # & = ulu + cecek
]


@pytest.mark.parametrize("legacy,unicode_,latin", CASES)
def test_convert_and_roundtrip(legacy, unicode_, latin):
    out, unknown = simbar.convert(legacy)
    assert out == unicode_ and unknown == 0
    assert translit.compare_key(translit.to_latin(out)) == translit.compare_key(latin)


def test_digit_two_homoglyph():
    assert simbar.convert("12")[0] == "᭑᭒"
    assert simbar.convert("h2d/")[0] == "ᬳᬍᬤ᭄"  # "aled": la lenga


def test_unknown_codes_dropped_but_counted():
    out, unknown = simbar.convert("k¶")
    assert out == "ᬓ" and unknown == 1


def test_detector():
    assert simbar.looks_like_simbar("hmeæ¯op/")
    assert not simbar.looks_like_simbar("1)")
    assert not simbar.looks_like_simbar("Titiang malajah basa Bali.")
