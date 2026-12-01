"""Lembar penilaian penutur asli: buta (tanpa nama sistem), kunci cocok, dan penskor memulihkan nilai per sistem."""

import gzip
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
openpyxl = pytest.importorskip("openpyxl")

import human_score
import human_sheet as hs

SYSTEM_A = {hs.BARONG_A: 4, "Qwen3-0.6B-Base": 2, "Gemma3-1B-pt": 3, hs.REF_A: 5}


def _fake_items():
    n = 12
    src = [f"Kalimat sumber nomor {i} dalam bahasa Indonesia yang cukup panjang." for i in range(n)]
    ref = [f"Lengkara rujukan nomor {i} ring basa Bali sané kantun lantang pisan." for i in range(n)]
    out = {hs.BARONG_A: [f"barong {i} ring basa Bali" for i in range(n)]}
    out |= {f"{k} (5-shot)": [f"keluaran {j} nomor {i}" for i in range(n)] for j, k in enumerate(hs.BASELINES)}
    hyps = {"kalimat": [301, 312], "sumber_rujukan": {"id2ban": [src, ref]}, "keluaran": {"id2ban": out}}
    rnd = random.Random(0)
    items = hs.items_a(hyps, 8, rnd)
    paras = [{"source": "uji", "doc": str(i), "text": " ".join(f"kruna{j}" for j in range(70))} for i in range(3)]
    conts = {hs.BARONG_B: ["lanjut nol"] * 3, **{k: [f"lanjut {j}"] * 3 for j, k in enumerate(hs.BASELINES, 1)}}
    items += hs.items_b(paras, conts)
    return hs.shuffle_labels(items, rnd)


def test_sheet_is_blind_and_scorer_recovers_ratings(tmp_path):
    items = _fake_items()
    sheet, key_path = tmp_path / "lembar.xlsx", tmp_path / "kunci.json"
    hs.write_sheet(items, sheet)
    hs.write_key(items, key_path, {"seed": 0})
    key = json.loads(key_path.read_text())

    wb = openpyxl.load_workbook(sheet)
    text = " ".join(str(c.value) for ws in wb for row in ws.iter_rows() for c in row if c.value is not None)
    for name in [*SYSTEM_A, hs.BARONG_B, hs.REF_B]:
        assert name not in text  # buta: nama sistem tidak ada di lembar
    assert all(len(it["kandidat"]) == 4 for it in items)
    assert len({tuple(k["sistem"] for k in it["kandidat"]) for it in items if it["bagian"] == "A"}) > 1  # diacak
    pos = [(k["sistem"], k["label"]) for it in items if it["bagian"] == "A" for k in it["kandidat"]]
    assert set(Counter(pos).values()) == {2}  # 8 soal: tiap sistem tepat 2 kali di tiap label
    b = next(it for it in items if it["bagian"] == "B")
    assert all(k["teks"].endswith(" …") and len(k["teks"].split()) <= hs.CONT_WORDS + 1 for k in b["kandidat"])

    files = []
    for rater, noise in (("r1", 0), ("r2", 1)):
        wb = openpyxl.load_workbook(sheet)
        wb["Petunjuk"]["C22"] = rater
        for part, name in hs.SHEETS.items():
            for row in wb[name].iter_rows(min_row=2):
                soal, label = row[0].value, row[1].value
                if label not in tuple(hs.LABELS):
                    continue
                s = key["soal"][soal]["kandidat"][label]["sistem"]
                v = SYSTEM_A.get(s, 3)
                row[3].value = v
                row[4].value = min(5, v + noise) if part == "A" else 3
                row[5].value = "alus" if s.startswith("Barong") else "madia"
        f = tmp_path / f"isian_{rater}.xlsx"
        wb.save(f)
        files.append(f)

    md = human_score.score(key, files)
    assert f"| {hs.BARONG_A} | 4.00 (4.00–4.00) | 8 |" in md  # kealamian bagian A
    assert "| Qwen3-0.6B-Base | 2.00 (2.00–2.00) | 8 | +2.00 (+2.00 … +2.00) |" in md
    assert "Kesepakatan antar-penilai: Spearman" in md
    assert "| r1 |" in md and "| 0 |" in md  # teks tidak diubah


def test_paragraphs_from_heldout():
    if not (ROOT / "data/clean/ban/heldout_latin.jsonl.gz").exists():
        pytest.skip("data held-out belum ada")
    paras = hs.paragraphs(15, random.Random(hs.SEED), train=None)  # cek data latih: test_seen_in_train
    assert len(paras) == 15
    assert max(sum(p["source"] == s for p in paras) for s in {p["source"] for p in paras}) <= 4
    with gzip.open(ROOT / "data/clean/ban/heldout_latin.jsonl.gz", "rt") as fh:
        docs = {(r := json.loads(x))["id"]: r["text"] for x in fh}
    assert all(len(p["text"].split()) >= hs.PROMPT_WORDS + hs.CONT_WORDS for p in paras)
    assert all(" ".join(p["text"].split()[:8]) in " ".join(docs[p["doc"]].split()) for p in paras)


def test_seen_in_train_flags_shared_8grams(tmp_path):
    train = tmp_path / "train.jsonl.gz"
    with gzip.open(train, "wt") as fh:
        fh.write(json.dumps({"text": "x y Jagate mangkin, sampun akeh sane ngawetuang tembang pop Bali z"}) + "\n")
    pool = [
        {"text": "awal " + "jagate mangkin sampun akeh sane ngawetuang tembang pop bali lan " * 1 + "kruna " * 60},
        {"text": " ".join(f"kruna{i}" for i in range(70))},
    ]
    assert hs.seen_in_train(pool, train) == {0}
