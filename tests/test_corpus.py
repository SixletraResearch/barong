import numpy as np

from barong.corpus import dedup, decontam, text
from barong.corpus.extract import _page_key


def test_normalize_nfc_and_controls():
    # ᬅ + tedung → ᬆ (komposisi kanonik NFC), karakter kontrol dibuang, ZWNJ dipertahankan
    raw = "ᬆ\x07  a b\r\n\n\n\nc‌"
    out = text.normalize(raw)
    assert out.startswith("ᬆ")
    assert "\x07" not in out and " " not in out
    assert "\n\n\n" not in out
    assert out.endswith("c‌")


def test_script_tag():
    assert text.script_tag(*text.script_stats("ᬅᬓ᭄ᬱᬭᬩᬮᬶ")) == "aksara"
    assert text.script_tag(*text.script_stats("basa Bali")) == "latin"
    assert text.script_tag(*text.script_stats("ᬅᬓ᭄ᬱᬭ aksara")) == "campuran"


def test_rough_translit_markers():
    # ᬇᬓᬂ = ikang, ᬫ᭄ᬯᬂ = mwang, ᬓᬸᬦᬂ = kunang
    assert text.rough_translit("ᬇᬓᬂ") == "ikang"
    assert text.rough_translit("ᬫ᭄ᬯᬂ") == "mwang"
    assert text.rough_translit("ᬓᬸᬦᬂ") == "kunang"


def test_sacred_person_names_not_excluded():
    body = "Ida Bagus Mantra inggih punika gubernur Bali. " * 20
    assert (
        text.sacred_reason(
            "Ida Bagus Mantra", [], body.lower(), body, title_rule=False, aksara_heavy=False, usada=False
        )
        is None
    )


def test_sacred_title_rule_and_density():
    assert text.sacred_reason("Puja Pitra", [], "x", "x", title_rule=True, aksara_heavy=False, usada=False)
    mantra = "om ang ung mang namah siwaya swaha om hrang hring parama siwa ya namah swaha " * 10
    assert text.sacred_reason("x", [], mantra, mantra, title_rule=False, aksara_heavy=False, usada=False)
    # usada tidak dikecualikan oleh kepadatan (DECISIONS §10)
    assert (
        text.sacred_reason("Usada Rare", [], mantra, mantra, title_rule=True, aksara_heavy=False, usada=True) is None
    )


def test_register_tag():
    alus = "titiang nenten uning napi sane kayun ida, sampun rauh ring griya " * 3
    andap = "icang sing nawang apa ane nyak ia, suba teka ditu " * 3
    assert text.register_tag(*text.register_scores(alus)) == "alus"
    assert text.register_tag(*text.register_scores(andap)) == "andap"


def test_minhash_near_duplicates_cluster():
    base = " ".join(f"kata{i}" for i in range(300))
    near = base.replace("kata150", "lain150")
    other = " ".join(f"beda{i}" for i in range(300))
    sigs = np.stack([dedup.signature(t, False) for t in (base, near, other)])
    roots, verified = dedup.near_dup_clusters(sigs)
    assert roots[1] == roots[0] and roots[2] != roots[0] and verified >= 1


def test_decontam_removes_eval_lines():
    dc = decontam.Decontaminator({"x": ["Satu dua tiga empat lima enam tujuh delapan sembilan", "Om Swastyastu"]})
    clean, dropped = dc.clean(
        "baris aman sekali\nkata satu dua tiga empat lima enam tujuh delapan tambahan\nom swastyastu"
    )
    assert dropped == 2 and clean == "baris aman sekali"


def test_page_key():
    assert _page_key("Kaca:Bali-lontar-agastya-parwa-250ppi.pdf/10") == ("Bali-lontar-agastya-parwa-250ppi.pdf", 20)
    assert _page_key("Kaca:Bali-Lontar-Sukawati-Usada Rare-32A.jpg") == ("Bali-Lontar-Sukawati-Usada Rare", 64)
    assert _page_key("Kaca:Bali-lontar-Kemenuh-Banten-41b.jpg") == ("Bali-lontar-Kemenuh-Banten", 83)
    assert _page_key("Agastya Parwa") is None


def test_sentence_keys_join_pdf_lines():
    from barong.corpus.pipeline import _sentence_keys

    blog = "I Made Subandar ngoyong ring désa sané asri pisan, makta pikayun sané becik ring kulawarga."
    pdf = "I Made Subandar ngoyong ring désa sané\nasri pisan, makta pikayun sané becik ring\nkulawarga."
    a = {k for k, _ in _sentence_keys(blog, join_lines=False)}
    b = {k for k, _ in _sentence_keys(pdf, join_lines=True)}
    assert a and a == b


def test_tts_tsv_and_docx(tmp_path):
    import zipfile

    from barong.corpus.extract_pdf import extract_docx, extract_tts_tsv

    tsv = tmp_path / "mapping.tsv"
    tsv.write_text("audio_filename\tsentence\na.webm\tKalimat kapertama.\nb.webm\tKalimat kaping kalih.\n")
    assert extract_tts_tsv(tsv) == "Kalimat kapertama.\nKalimat kaping kalih."
    docx = tmp_path / "x.docx"
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr(
            "word/document.xml",
            "<w:body><w:p><w:r><w:t>Om Swastyastu</w:t></w:r></w:p>"
            '<w:p><w:r><w:t xml:space="preserve">Gerubug </w:t><w:t>puisi</w:t></w:r></w:p></w:body>',
        )
    assert extract_docx(docx) == ["Om Swastyastu\nGerubug puisi"]
