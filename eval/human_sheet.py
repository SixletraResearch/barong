"""Lembar penilaian buta untuk penutur asli (PROMPT.md Fase 5; DECISIONS §8): kealamian, makna, dan register.

    .venv/bin/python eval/human_sheet.py --device cpu   # → reports/penilaian/ (butuh dua berkas keluaran, lihat bawah)
    .venv/bin/python eval/human_score.py reports/penilaian/kunci_JANGAN_DIKIRIM.json isian/*.xlsx

Bagian A, terjemahan Indonesia → Bali: 30 kalimat acak (8–30 kata) dari FLORES-200 devtest 301–1012. Empat kandidat per
kalimat: Barong p4a-s2 (model tahap 2 terkunci; keluaran `reports/finetune_putaran4_akhir_konfirmasi_hyps.json`),
Qwen3-0.6B-Base dan Gemma3-1B-pt 5-shot (keluaran uji konfirmasi `reports/finetune_konfirmasi_hyps.json` apa adanya;
kalimat, decoding, dan rujukan sama dengan uji Barong, dicek saat membuat lembar), dan terjemahan rujukan FLORES
(tulisan manusia, sebagai kontrol). Pembuatan ulang dengan seed yang sama di CPU memberi soal, urutan label, dan bagian
B yang sama; hanya teks Barong di bagian A yang berganti bila model terkunci berganti.

Bagian B, lanjutan teks: 15 paragraf Bali dari data held-out (`data/clean/ban/heldout_latin.jsonl.gz`, tidak pernah
dilatih; maks 4 per sumber, bukan teks sakral, ejaan modern, tanpa 8-gram kata yang juga ada di data latih Bali). 25 kata pertama jadi awal teks. Empat kandidat: Barong-Base
(barong-uji-50m-final, token <latin>), Qwen3-0.6B-Base, Gemma3-1B-pt (sampling suhu 0,8, top-p 0,9, repetition
penalty 1,15, seed tetap per soal), dan lanjutan asli paragraf itu (kontrol). Semua kandidat dipotong ke jumlah kata
lanjutan asli (35) dan diakhiri "…", supaya panjang tidak membocorkan sumbernya; markup HTML/Markdown dibuang dari semua
kandidat.

Urutan kandidat diacak per soal (label A–D) dan seimbang: tiap sistem sama seringnya di tiap posisi. Nama sistem hanya ada di berkas kunci, yang tidak ikut dikirim. Keluaran
Qwen3/Gemma3 hanya dipakai untuk penilaian ini, tidak pernah masuk ke data latih (DECISIONS §4).
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "penilaian"
HYPS = ROOT / "reports" / "finetune_konfirmasi_hyps.json"
HYPS_BARONG = ROOT / "reports" / "finetune_putaran4_akhir_konfirmasi_hyps.json"
TRAIN_BAN = ROOT / "data" / "clean" / "ban" / "train.jsonl.gz"
SEED = 20261202
PROMPT_WORDS, CONT_WORDS = 25, 35
LABELS = "ABCD"
REF_A, REF_B = "Rujukan FLORES (manusia)", "Lanjutan asli (manusia)"
BARONG_A, BARONG_B = "Barong p4a-s2", "Barong-Base 50M"
BASELINES = {"Qwen3-0.6B-Base": "Qwen/Qwen3-0.6B-Base", "Gemma3-1B-pt": "unsloth/gemma-3-1b-pt"}
SKALA = "1,2,3,4,5"
REGISTER = ("alus", "madia", "kasar/andap", "campuran", "bukan bahasa Bali")
# Kolom penilaian per bagian: (kunci, judul kolom, nilai yang boleh dipilih)
FIELDS = {
    "A": (("alami", "Kealamian (1–5)", SKALA), ("makna", "Kesetiaan makna (1–5)", SKALA)),
    "B": (("alami", "Kealamian (1–5)", SKALA), ("nyambung", "Nyambung (1–5)", SKALA)),
}
SHEETS = {"A": "A Terjemahan", "B": "B Lanjutan"}
CONTEXT = {"A": "Kalimat bahasa Indonesia", "B": "Awal teks bahasa Bali"}
# Data penilai di lembar Petunjuk: (sel, label). Sengaja tanpa nama atau kontak.
RATER = (
    ("C22", "Kode penilai (diisi pengirim)"),
    ("C23", "Kabupaten/kota asal"),
    ("C24", "Seberapa sering berbahasa Bali (setiap hari / beberapa kali seminggu / jarang)"),
    ("C25", "Pernah belajar bahasa Bali di sekolah atau kursus (ya / tidak)"),
)


def clip(text: str, n: int) -> str:
    """n kata pertama, tanpa markup HTML/Markdown, spasi dirapikan, selalu diakhiri '…' (lanjutan asli juga terpotong)."""
    text = re.sub(r"<[^>]{1,40}>", " ", text).replace("**", "").replace("__", "")
    words = " ".join(text.split()).split(" ")
    out = " ".join(w for w in words[:n] if w).rstrip(" …")
    return (out or "(kosong)") + " …"


def items_a(hyps: dict, n: int, rnd: random.Random) -> list[dict]:
    src, ref = hyps["sumber_rujukan"]["id2ban"]
    out = hyps["keluaran"]["id2ban"]
    systems = {BARONG_A: out[BARONG_A], **{k: out[f"{k} (5-shot)"] for k in BASELINES}, REF_A: ref}
    first = hyps["kalimat"][0]
    pool = [i for i, r in enumerate(ref) if 8 <= len(r.split()) <= 30]
    items = []
    for k, i in enumerate(sorted(rnd.sample(pool, n)), 1):
        cands = [(name, " ".join(texts[i].split()) or "(kosong)") for name, texts in systems.items()]
        items.append(
            {"id": f"A{k:02d}", "bagian": "A", "konteks": src[i], "asal": f"FLORES devtest #{first + i}", "_c": cands}
        )
    return items


_LATIN = re.compile(r"^[\x20-\x7e -ɏ‘-”–—…]+$")
_OLD = re.compile(r"\b\w*(?:oe|tj|dj)\w*\b", re.IGNORECASE)


def _words(text: str) -> list[str]:
    return [x.strip(".,;:!?()\"“”'").lower() for x in text.split()]


def seen_in_train(pool: list[dict], path: Path, n: int = 8) -> set[int]:
    """Indeks paragraf yang 60 kata pertamanya berbagi n-gram kata dengan data latih Bali. Dokumen held-out bisa
    memuat templat yang juga ada di dokumen latih (misalnya pembuka postingan blog yang berulang); soal seperti itu
    menguji hafalan, bukan kealamian."""
    want: dict[tuple, set[int]] = {}
    for i, p in enumerate(pool):
        w = _words(p["text"])[: PROMPT_WORDS + CONT_WORDS]
        for j in range(len(w) - n + 1):
            want.setdefault(tuple(w[j : j + n]), set()).add(i)
    first, hit = {g[0] for g in want}, set()
    with gzip.open(path, "rt") as fh:
        for line in fh:
            w = _words(json.loads(line)["text"])
            for j in range(len(w) - n + 1):
                if w[j] in first and (g := tuple(w[j : j + n])) in want:
                    hit |= want[g]
    return hit


def paragraphs(n: int, rnd: random.Random, train: Path | None = TRAIN_BAN) -> list[dict]:
    """Paragraf held-out yang layak jadi soal lanjutan: ≥60 kata, huruf Latin, ejaan modern, jelas berbahasa Bali, dan
    tanpa 8-gram yang juga ada di data latih (`train=None` melewati cek ini)."""
    from barong.train.backtranslate import _BAN, _EN

    with gzip.open(ROOT / "data" / "clean" / "ban" / "heldout_latin.jsonl.gz", "rt") as fh:
        rows = [json.loads(x) for x in fh]
    pool = []
    for r in rows:
        if r.get("sacred"):
            continue
        for p in r["text"].split("\n"):
            p = unicodedata.normalize("NFC", " ".join(p.split()))
            w = _words(p)
            if (
                len(w) >= PROMPT_WORDS + CONT_WORDS
                and _LATIN.match(p)
                and len(_OLD.findall(p)) < 2
                and len(set(w) & _BAN) >= 3
                and sum(x in _EN for x in w) < 2
                and sum(any(c.isdigit() for c in x) for x in w) <= 0.1 * len(w)
            ):
                pool.append({"source": r["source"], "doc": r["id"], "text": p})
                break  # satu paragraf per dokumen
    if train is not None:
        hit = seen_in_train(pool, train)
        print(f"paragraf kandidat {len(pool)}; dibuang karena 8-gram ada di data latih: {len(hit)}", flush=True)
        pool = [p for i, p in enumerate(pool) if i not in hit]
    rnd.shuffle(pool)
    picked, per = [], {}
    for p in pool:
        if per.get(p["source"], 0) < 4:
            per[p["source"]] = per.get(p["source"], 0) + 1
            picked.append(p)
        if len(picked) == n:
            break
    return picked


def continuations(prompts: list[str], dev, seed: int, max_new: int = 128) -> dict[str, list[str]]:
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = {"do_sample": True, "temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.15, "max_new_tokens": max_new}
    out: dict[str, list[str]] = {}

    exp = ROOT / "exports" / "barong-uji-50m-final"
    raw = Tokenizer.from_file(str(exp / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(exp, trust_remote_code=True).to(dev).eval()
    ctl = raw.token_to_id("<latin>")
    res = []
    for k, p in enumerate(prompts):
        torch.manual_seed(seed + k)
        ids = [1, ctl, *raw.encode(p, add_special_tokens=False).ids]
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            g = model.generate(x, attention_mask=torch.ones_like(x), eos_token_id=2, pad_token_id=0, **kw)
        res.append(raw.decode([i for i in g[0, len(ids) :].tolist() if i not in (0, 2)]))
    out[BARONG_B] = res
    model = None

    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    for name, repo in BASELINES.items():
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).to(dev).eval()
        res = []
        for k, p in enumerate(prompts):
            torch.manual_seed(seed + k)
            x = tok(p, return_tensors="pt").to(dev)
            with torch.no_grad():
                g = model.generate(**x, pad_token_id=tok.pad_token_id or tok.eos_token_id, **kw)
            res.append(tok.decode(g[0, x["input_ids"].shape[1] :], skip_special_tokens=True))
        out[name] = res
        model = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


def items_b(paras: list[dict], conts: dict[str, list[str]]) -> list[dict]:
    items = []
    for k, p in enumerate(paras):
        w = p["text"].split()
        cands = [(name, clip(texts[k], CONT_WORDS)) for name, texts in conts.items()]
        cands.append((REF_B, clip(" ".join(w[PROMPT_WORDS:]), CONT_WORDS)))
        items.append(
            {
                "id": f"B{k + 1:02d}",
                "bagian": "B",
                "konteks": " ".join(w[:PROMPT_WORDS]) + " …",
                "asal": f"{p['source']} {p['doc']}",
                "_c": cands,
            }
        )
    return items


def balanced_orders(n: int, k: int, rnd: random.Random) -> list[list[int]]:
    """n urutan acak untuk k kandidat; tiap blok k soal memakai baris-baris satu bujur sangkar Latin acak, jadi tiap
    sistem muncul di tiap posisi label sama seringnya (±1), tanpa pola yang mudah ditebak penilai."""
    orders: list[list[int]] = []
    while len(orders) < n:
        base = list(range(k))
        rnd.shuffle(base)
        rows = [base[i:] + base[:i] for i in range(k)]
        rnd.shuffle(rows)
        orders += rows
    return orders[:n]


def shuffle_labels(items: list[dict], rnd: random.Random) -> list[dict]:
    """Beri label A–D dengan urutan seimbang per bagian (urutan sistem di `_c` sama untuk semua soal satu bagian)."""
    for part in sorted({it["bagian"] for it in items}):
        group = [it for it in items if it["bagian"] == part]
        for it, order in zip(group, balanced_orders(len(group), len(group[0]["_c"]), rnd), strict=True):
            cands = it.pop("_c")
            it["kandidat"] = [
                {"label": LABELS[j], "sistem": cands[o][0], "teks": cands[o][1]} for j, o in enumerate(order)
            ]
    return items


def write_sheet(items: list[dict], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    wb.properties.creator = "Barong"
    ws = wb.active
    ws.title = "Petunjuk"
    n_a = sum(it["bagian"] == "A" for it in items)
    n_b = len(items) - n_a
    lines = [
        ("Penilaian teks bahasa Bali", True),
        ("", False),
        (
            (
                "Terima kasih sudah bersedia membantu. Lembar ini menilai teks bahasa Bali. Sebagian ditulis manusia, "
                "sebagian dibuat komputer. Tidak perlu menebak mana yang mana: nilai saja setiap teks apa adanya."
            ),
            False,
        ),
        (
            (
                f"Ada {n_a} soal terjemahan (lembar 'A Terjemahan') dan {n_b} soal lanjutan teks (lembar 'B Lanjutan'). "
                "Tiap soal punya empat teks (A–D). Perkiraan waktu 60–90 menit; boleh dikerjakan bertahap dan disimpan."
            ),
            False,
        ),
        (
            (
                "Kerjakan sendiri, tanpa kamus, mesin penerjemah, atau bantuan orang lain. Perbedaan ejaan é/e atau "
                "huruf besar tidak dihitung sebagai kesalahan."
            ),
            False,
        ),
        ("", False),
        ("Kealamian (1–5): apakah teks terdengar seperti bahasa Bali yang wajar?", True),
        (
            (
                "1 = bukan bahasa Bali atau tidak bisa dipahami · 2 = sangat kaku, banyak kesalahan · 3 = bisa dipahami, "
                "tetapi janggal · 4 = cukup wajar, ada sedikit kejanggalan · 5 = wajar seperti tulisan penutur asli"
            ),
            False,
        ),
        ("Kesetiaan makna (1–5, lembar A): seberapa lengkap makna kalimat Indonesia tersampaikan?", True),
        (
            (
                "1 = maknanya lain sama sekali · 2 = hanya sebagian kecil · 3 = sebagian besar · 4 = hampir semua, ada "
                "detail yang hilang atau salah · 5 = seluruh makna tersampaikan"
            ),
            False,
        ),
        ("Nyambung (1–5, lembar B): apakah teks melanjutkan awal teks dengan wajar?", True),
        ("1 = tidak berhubungan · 3 = topiknya sama, tetapi melompat atau mengulang · 5 = lanjutan yang wajar", False),
        ("Register: tingkatan bahasa (anggah-ungguhing basa) yang paling banyak dipakai teks itu.", True),
        (
            (
                "alus (sor singgih) · madia · kasar/andap (sor rendah) · campuran (tingkatan bercampur tidak wajar) · "
                "bukan bahasa Bali (misalnya bahasa Indonesia)"
            ),
            False,
        ),
        ("Catatan: boleh dikosongkan. Tulis kalau ada kata yang salah, tidak lazim, atau terasa tidak sopan.", False),
        ("", False),
        ("Nilai dipilih dari daftar di setiap sel (klik sel, lalu panah kecil di sebelah kanan).", False),
        ("Jawaban hanya dipakai untuk menilai kualitas model bahasa Barong.", False),
        ("", False),
        ("", False),
        ("Data penilai (tanpa nama):", True),
    ]
    for r, (text, bold) in enumerate(lines, 1):
        c = ws.cell(row=r, column=1, value=text)
        c.font = Font(bold=bold, size=14 if r == 1 else 11)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=3)
    for cell, label in RATER:
        row = int(cell[1:])
        ws.cell(row=row, column=1, value=label).alignment = Alignment(wrap_text=True)
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=2)
        ws[cell].fill = PatternFill("solid", fgColor="FFF2CC")
    ws.column_dimensions["A"].width = 60
    ws.column_dimensions["B"].width = 30
    ws.column_dimensions["C"].width = 40

    grey, yellow = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="FFF2CC")
    for part in "AB":
        part_items = [it for it in items if it["bagian"] == part]
        if not part_items:
            continue
        ws = wb.create_sheet(SHEETS[part])
        head = ["Soal", "Label", "Teks", *(f[1] for f in FIELDS[part]), "Register", "Catatan"]
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="center")
        dvs = [DataValidation(type="list", formula1=f'"{f[2]}"', allow_blank=True) for f in FIELDS[part]]
        dvs.append(DataValidation(type="list", formula1='"' + ",".join(REGISTER) + '"', allow_blank=True))
        for dv in dvs:
            dv.error, dv.errorTitle = "Pilih nilai dari daftar.", "Nilai tidak dikenal"
            ws.add_data_validation(dv)
        for it in part_items:
            ws.append([it["id"], "", f"{CONTEXT[part]}: {it['konteks']}"])
            r = ws.max_row
            for c in ws[r]:
                c.fill = grey
                c.font = Font(bold=True)
                c.alignment = Alignment(wrap_text=True, vertical="top")
            for k in it["kandidat"]:
                ws.append([it["id"], k["label"], k["teks"]])
                r = ws.max_row
                ws.cell(row=r, column=3).alignment = Alignment(wrap_text=True, vertical="top")
                for j, dv in enumerate(dvs):
                    cell = ws.cell(row=r, column=4 + j)
                    cell.fill = yellow
                    dv.add(cell)
                ws.cell(row=r, column=4 + len(dvs)).fill = yellow
        for col, width in zip("ABCDEFG", (6, 5, 70, 12, 12, 16, 30), strict=True):
            ws.column_dimensions[col].width = width
        ws.freeze_panes = "C2"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_key(items: list[dict], path: Path, meta: dict) -> None:
    key = {
        "catatan": "JANGAN dikirim ke penilai. Memetakan (soal, label) ke sistem; dipakai eval/human_score.py.",
        **meta,
        "soal": {
            it["id"]: {
                "bagian": it["bagian"],
                "konteks": it["konteks"],
                "asal": it["asal"],
                "kandidat": {k["label"]: {"sistem": k["sistem"], "teks": k["teks"]} for k in it["kandidat"]},
            }
            for it in items
        },
    }
    path.write_text(json.dumps(key, ensure_ascii=False, indent=1))


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hyps", type=Path, default=HYPS, help="keluaran Qwen3/Gemma3 5-shot (uji konfirmasi)")
    ap.add_argument("--barong-hyps", type=Path, default=HYPS_BARONG, help=f"keluaran {BARONG_A}")
    ap.add_argument("--n-a", type=int, default=30)
    ap.add_argument("--n-b", type=int, default=15)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)

    rnd = random.Random(SEED)
    hyps = json.loads(a.hyps.read_text())
    barong = json.loads(a.barong_hyps.read_text())
    assert barong["kalimat"] == hyps["kalimat"] and barong["sumber_rujukan"] == hyps["sumber_rujukan"], "kalimat beda"
    hyps["keluaran"]["id2ban"][BARONG_A] = barong["keluaran"]["id2ban"][BARONG_A]
    items = items_a(hyps, a.n_a, rnd)
    paras = paragraphs(a.n_b, rnd)
    print(f"bagian A: {len(items)} soal; bagian B: {len(paras)} paragraf", flush=True)
    conts = continuations([" ".join(p["text"].split()[:PROMPT_WORDS]) for p in paras], dev, SEED)
    items += items_b(paras, conts)
    shuffle_labels(items, rnd)

    sheet, key = a.out / "lembar_penilaian_barong.xlsx", a.out / "kunci_JANGAN_DIKIRIM.json"
    write_sheet(items, sheet)
    rel = lambda f: str(f.relative_to(ROOT) if f.is_relative_to(ROOT) else f)
    meta = {"seed": SEED, "hyps": rel(a.hyps), "barong_hyps": rel(a.barong_hyps)}
    write_key(items, key, meta)
    print(f"ditulis: {sheet}\nditulis: {key}", flush=True)


if __name__ == "__main__":
    main()
