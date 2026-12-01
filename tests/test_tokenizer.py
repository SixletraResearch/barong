from barong.aksara import translit
from barong.aksara.cluster import clusters
from barong.aksara.latin2bali import latin_to_bali
from barong.tokenizer.train import _bpe_segment, cluster_merges


def test_clusters_keep_gantungan_together():
    assert clusters("ᬅᬤ᭄ᬭᬶ") == ["ᬅ", "ᬤ᭄ᬭᬶ"]
    assert clusters("ᬳᬫ᭄ᬧ᭄ᬮᭀᬧ᭄") == ["ᬳ", "ᬫ᭄ᬧ᭄ᬮᭀ", "ᬧ᭄"]
    assert clusters("ᬦ᭄‌ᬢ") == ["ᬦ᭄‌", "ᬢ"]  # adeg-adeg eksplisit (ZWNJ) memutus gugus


def test_cluster_merges_complete_even_with_frequent_subclusters():
    inv = ["ᬭᬶ", "ᬤ᭄ᬭᬶ"]  # sub-gugus ᬭᬶ lebih sering → dibentuk dulu
    merges = cluster_merges(inv)
    ranks = {p: i for i, p in enumerate(merges)}
    assert _bpe_segment("ᬤ᭄ᬭᬶ", ranks) == ["ᬤ᭄ᬭᬶ"]
    assert _bpe_segment("ᬭᬶ", ranks) == ["ᬭᬶ"]


def test_latin_to_bali_rules_and_roundtrip():
    cases = {
        "abon": "ᬳᬩᭀᬦ᭄",
        "amplop": "ᬳᬫ᭄ᬧ᭄ᬮᭀᬧ᭄",
        "ancak": "ᬳᬜ᭄ᬘᬓ᭄",
        "angka": "ᬳᬗ᭄ᬓ",
        "parwa": "ᬧᬃᬯ",
        "baas": "ᬩᬳᬲ᭄",
        "bareng": "ᬩᬋᬂ",
        "tiang": "ᬢᬶᬬᬂ",
    }
    for w, gold in cases.items():
        out = latin_to_bali(w)
        assert out == gold, (w, out)
        assert translit.compare_key(translit.to_latin(out)) == translit.compare_key(w)
