"""Tahap 3: data card + anggaran token → reports/corpus.md dan reports/data/corpus_stats.json.

    .venv/bin/python -m barong.corpus.datacard

Token dihitung dengan tokenizer BPE byte-level 32k SEMENTARA yang dilatih di split train
(Bali semua + sampel Indonesia). Itu BUKAN tokenizer Barong (Fase 2); dipakai hanya supaya
data card punya satuan token. Byte UTF-8 juga dilaporkan supaya angka bisa diskala ulang
setelah tokenizer final ada.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CLEAN = ROOT / "data" / "clean"
TOKDIR = ROOT / "data" / "tokenizer_provisional"
REPORT = ROOT / "reports" / "corpus.md"
STATS = ROOT / "reports" / "data" / "corpus_stats.json"

# Asumsi compute (DECISIONS §13): 6·N·D, MFU 40%; bf16 dense peak.
N_PARAMS = 500e6
ATTN_OVERHEAD_2K = 0.12  # ≈ 6·L·d·ctx / 6N untuk bentuk ~24×1280 di konteks 2k (lihat reports/baselines.md §3)
H100 = {"H100 SXM (989 TFLOPS)": 989e12, "H100 PCIe (756 TFLOPS)": 756e12}
MFU = 0.40
R_D_STAR = 15.4  # Muennighoff et al. 2023, konstanta peluruhan nilai data berulang
EPOCHS = [1, 2, 4, 8]
RATIOS = [(30, 70), (50, 50), (70, 30)]


def iter_docs(lang: str, split: str):
    p = CLEAN / lang / f"{split}.jsonl.gz"
    if p.exists():
        with gzip.open(p, "rt") as fh:
            for line in fh:
                yield json.loads(line)


def train_tokenizer(ind_sample_frac: float = 0.06):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    TOKDIR.mkdir(parents=True, exist_ok=True)
    path = TOKDIR / "tokenizer.json"
    if path.exists():
        return Tokenizer.from_file(str(path))
    rnd = random.Random(0)

    def corpus():
        for d in iter_docs("ban", "train"):
            yield d["text"]
        for d in iter_docs("ind", "train"):
            if rnd.random() < ind_sample_frac:
                yield d["text"]

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=32000, min_frequency=2, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    tok.train_from_iterator(corpus(), trainer=trainer)
    tok.save(str(path))
    (TOKDIR / "README.md").write_text(
        "# Tokenizer SEMENTARA\n\nBPE byte-level 32k, dilatih di split train Barong (Bali semua + ~6% Wikipedia "
        "Indonesia) hanya untuk menghitung token di data card Fase 1. **Bukan tokenizer Barong**; "
        "tokenizer final dipilih di Fase 2 (sadar-grafem, BPE vs Unigram, 16k–64k).\n"
    )
    return tok


def group_key(d: dict) -> tuple[str, str, str, str]:
    t = d.get("tags", {})
    if d["lang"] != "ban":
        reg = "-"
    elif t.get("script") == "aksara":
        reg = "n/a (aksara)"  # penanda register hanya andal di teks Latin berspasi
    else:
        reg = t.get("register", "-")
    return (d["source_key"], t.get("script", "latin"), reg, "kawi" if t.get("kawi") else "-")


def collect(tok) -> dict:
    agg: dict = defaultdict(Counter)
    lengths: dict[str, list[int]] = defaultdict(list)
    flagged: Counter = Counter()
    for lang, splits in (("ban", ["train", "heldout_latin", "heldout_aksara"]), ("ind", ["train", "heldout"])):
        for split in splits:
            batch: list[dict] = []

            def flush():
                enc = tok.encode_batch([d["text"] for d in batch])
                for d, e in zip(batch, enc):
                    n = len(e.ids)
                    b = len(d["text"].encode())
                    k = (lang, split, *group_key(d))
                    agg[k]["docs"] += 1
                    agg[k]["bytes"] += b
                    agg[k]["tokens"] += n
                    if split == "train":
                        lengths[f"{lang}:{d['tags']['script'] if lang == 'ban' else 'latin'}"].append(n)
                        for f in d.get("flags", []):
                            flagged[f"{f}:tokens"] += n
                            flagged[f"{f}:docs"] += 1
                batch.clear()

            for d in iter_docs(lang, split):
                batch.append(d)
                if len(batch) >= 2000:
                    flush()
            if batch:
                flush()
    return {"agg": agg, "lengths": lengths, "flagged": flagged}


def pct(v: list[int], p: float) -> int:
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else 0


def muennighoff_effective(unique: float, epochs: float) -> float:
    r = epochs - 1
    return unique + unique * R_D_STAR * (1 - math.exp(-r / R_D_STAR))


def h100_hours(tokens: float, peak: float) -> float:
    return tokens * 6 * N_PARAMS * (1 + ATTN_OVERHEAD_2K) / (peak * MFU) / 3600


def fmt(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return f"{n:.0f}"


def build_report(res: dict, pipe: dict, manifest: list[dict]) -> str:
    agg, lengths, flagged = res["agg"], res["lengths"], res["flagged"]
    tot = lambda pred, f="tokens": sum(v[f] for k, v in agg.items() if pred(k))  # noqa: E731
    U_ban = tot(lambda k: k[0] == "ban" and k[1] == "train")
    # setiap dokumen paling banyak punya satu tanda → jumlah per tanda bisa langsung dikurangkan
    U_ban_strict = U_ban - sum(v for k, v in flagged.items() if k.endswith(":tokens"))
    U_ind = tot(lambda k: k[0] == "ind" and k[1] == "train")
    L: list[str] = []
    w = L.append
    w("# Fase 1 — Korpus Barong: data card dan anggaran token\n")
    w(
        "Dibangkitkan oleh `python -m barong.corpus.datacard` dari `data/clean/`. Semua sumber, lisensi, dan "
        "checksum ada di `data/manifest.csv`. Langkah ulang lengkap ada di bagian terakhir.\n"
    )
    w(
        "**Satuan token**: tokenizer BPE byte-level 32k *sementara* (`data/tokenizer_provisional/`, dilatih di split "
        "train). Bukan tokenizer Barong; angka token akan berubah setelah Fase 2. Kolom byte tidak bergantung pada "
        "tokenizer.\n"
    )

    w("## 1. Ringkasan\n")
    w("| | Bali (train) | Indonesia (train) |\n|---|---:|---:|")
    w(
        f"| Dokumen | {fmt(tot(lambda k: k[0] == 'ban' and k[1] == 'train', 'docs'))} | {fmt(tot(lambda k: k[0] == 'ind' and k[1] == 'train', 'docs'))} |"
    )
    w(
        f"| Byte UTF-8 | {fmt(tot(lambda k: k[0] == 'ban' and k[1] == 'train', 'bytes'))} | {fmt(tot(lambda k: k[0] == 'ind' and k[1] == 'train', 'bytes'))} |"
    )
    w(f"| Token (sementara) | **{fmt(U_ban)}** | **{fmt(U_ind)}** |")
    w(f"| Token tanpa sumber bertanda (BASAibu/BASAbali ai-train=no, Alkitab, Scribd) | {fmt(U_ban_strict)} | — |")
    for k, v in sorted(flagged.items()):
        if k.endswith(":tokens"):
            w(f"| &nbsp;&nbsp;− {k.removesuffix(':tokens')} | {fmt(v)} | — |")
    bpt_ban = tot(lambda k: k[0] == "ban" and k[1] == "train", "bytes") / max(1, U_ban)
    w(
        f"| Byte/token | {bpt_ban:.2f} | {tot(lambda k: k[0] == 'ind' and k[1] == 'train', 'bytes') / max(1, U_ind):.2f} |\n"
    )

    w("## 2. Token per sumber (split train)\n")
    w("| Sumber | Dok | Byte | Token | % Bali |\n|---|---:|---:|---:|---:|")
    by_src: dict[str, Counter] = defaultdict(Counter)
    for k, v in agg.items():
        if k[1] == "train":
            by_src[(k[0], k[2])].update(v)
    for (lang, src), v in sorted(by_src.items(), key=lambda x: (x[0][0], -x[1]["tokens"])):
        share = f"{100 * v['tokens'] / U_ban:.1f}%" if lang == "ban" else "—"
        w(f"| {lang} · {src} | {fmt(v['docs'])} | {fmt(v['bytes'])} | {fmt(v['tokens'])} | {share} |")

    w("\n## 3. Bali per skrip, register, Kawi (train)\n")
    for idx, title in ((3, "Skrip"), (4, "Register (heuristik, hanya teks non-aksara)"), (5, "Kawi (heuristik)")):
        c: Counter = Counter()
        d: Counter = Counter()
        for k, v in agg.items():
            if k[0] == "ban" and k[1] == "train":
                c[k[idx]] += v["tokens"]
                d[k[idx]] += v["docs"]
        w(f"**{title}**\n\n| Label | Dok | Token | % |\n|---|---:|---:|---:|")
        for lab, n in c.most_common():
            w(f"| {lab} | {fmt(d[lab])} | {fmt(n)} | {100 * n / U_ban:.1f}% |")
        w("")
    w(
        "Skrip: `aksara` ≥80% huruf aksara Bali, `latin` ≤5%, selebihnya `campuran`. Register: rasio kata penanda "
        "alus vs andap (`src/barong/corpus/text.py`); `netral` = penanda <1% kata. Kawi: label GlotLID `kaw_Kawi`/"
        "`jav_Latn` (Wikisource) ≥30%, atau skor penanda ≥2/1000 karakter, atau genre di judul "
        "(kakawin/parwa/kidung/tattwa). **Ketiganya heuristik dan belum divalidasi penutur asli**; sampel ada di "
        "`data/review/register_sample.ban.jsonl` dan `kawi_sample.ban.jsonl`.\n"
    )

    w("## 4. Held-out (dikunci dari pelatihan)\n")
    w("| Split | Dok | Byte | Token |\n|---|---:|---:|---:|")
    for lang, split in (("ban", "heldout_latin"), ("ban", "heldout_aksara"), ("ind", "heldout")):
        p = lambda k, lang=lang, split=split: k[0] == lang and k[1] == split  # noqa: E731
        w(f"| {lang} · {split} | {fmt(tot(p, 'docs'))} | {fmt(tot(p, 'bytes'))} | {fmt(tot(p))} |")
    w(
        "\nSplit ditentukan dengan hash md5 dari id naskah (Wikisource: per naskah, jadi halaman satu lontar tidak "
        "terpecah antara train dan held-out) setelah dedup. Bali Latin 1%, aksara/campuran 5% (aksara langka, "
        "butuh held-out yang cukup besar untuk bpb), Indonesia 0,2%.\n"
    )

    w("## 5. Distribusi panjang dokumen (token, train)\n")
    w(
        "| Grup | Dok | p50 | p90 | p99 | maks | % token di dok >2k | >8k | >32k |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for g, v in sorted(lengths.items()):
        s = sum(v)
        frac = lambda t, v=v, s=s: 100 * sum(x for x in v if x > t) / max(1, s)  # noqa: E731
        w(
            f"| {g} | {fmt(len(v))} | {pct(v, 0.5):,} | {pct(v, 0.9):,} | {pct(v, 0.99):,} | {max(v):,} | "
            f"{frac(2048):.0f}% | {frac(8192):.0f}% | {frac(32768):.0f}% |"
        )
    w("\nImplikasi untuk §14 *Panjang konteks*: lihat bagian 8.\n")

    w("## 6. Penyaringan (jumlah dokumen)\n")
    keys = [
        "masuk",
        "buang:terlalu_pendek",
        "buang:lid",
        "buang:sakral",
        "buang:dup_tepat",
        "buang:dup_mirip",
        "buang:dup_kalimat",
        "buang:kontaminasi",
        "baris_terkontaminasi",
        "halaman_digabung",
    ]
    w(
        "| Sumber | "
        + " | ".join(k.replace("buang:", "−") for k in keys)
        + " | simpan |\n|---|"
        + "---:|" * (len(keys) + 1)
    )
    for lang in ("ban", "ind"):
        for src, v in pipe.get(lang, {}).get("per_source", {}).items():
            keep = sum(x for k, x in v.items() if k.startswith("simpan:"))
            w(f"| {src} | " + " | ".join(str(v.get(k, 0)) for k in keys) + f" | {keep} |")
    w(
        "\n- **LID**: GlotLID v4 per baris (≥30 karakter). Web: ≥50% karakter ban_Latn (MADLAD noisy ≥80%). Sumber "
        "kurasi (wiki, Wikisource, NLLB-seed): dibuang hanya kalau porsi Bali+Kawi <20%, karena artikel banwiki "
        "sering memuat baris nama/daftar berbahasa Inggris/Indonesia. Dokumen ≥30% aksara Bali selalu disimpan "
        "(GlotLID v4 tidak punya `ban_Bali`; aksara terbaca `und_Bali`). Sampel yang dibuang: "
        "`data/review/lid_dropped.*.jsonl`."
    )
    w(
        "- **Dedup**: hash tepat, lalu MinHash-LSH (120 permutasi, 12×10, Jaccard terverifikasi ≥0,7; 5-gram kata, "
        '10-gram karakter untuk aksara). Sebagian besar duplikat banwiki adalah stub desa hasil templat ("X inggih '
        'punika silih tunggil désa ring wewidangan kecamatan Y…"); satu per kluster dipertahankan. Sampel: '
        "`data/review/dedup_removed.*.jsonl`. **Dedup kalimat** (Bali): dokumen yang ≥50% kalimatnya "
        "(≥40 karakter) sudah muncul di sumber berprioritas lebih tinggi dibuang; ini menangkap halaman majalah "
        "Suara Saking Bali yang juga terbit di blognya dan buku yang juga ada di Wikisource. Halaman PDF yang lolos "
        "digabung kembali per berkas (kolom `halaman_digabung`)."
    )
    w(
        "- **Teks sakral (§10)**: judul/kategori naskah Wikisource (puja, mantra, stawa, stuti, japa, pangastawa, "
        "pawintenan, kawisesan, pangiwa/pangleakan, paramarahasia, wisik, Weda) dan kepadatan kata mantra "
        "(≥2/100 kata, ≥2 jenis; usada dikecualikan dari aturan kepadatan karena §10 mengizinkan usada). Daftar "
        "lengkap untuk ditinjau pemilik: `data/review/sacred_excluded.*.jsonl`."
    )
    w(
        "- **Font lama**: detektor pola Latin-1 acak (Bali Simbar dsb.). Konversi ke Unicode belum dibuat karena "
        "butuh tabel pemetaan glyph font tersebut; lihat bagian 9.\n"
    )

    w("## 7. Evaluasi terkunci dan dekontaminasi\n")
    w("| Set | Baris | sha256 (16) |\n|---|---:|---|")
    for name, info in pipe.get("ban", {}).get("eval_locked", {}).items():
        w(f"| {name} | {info['lines']} | `{info['sha256'][:16]}` |")
    cont = {
        lang: sum(v.get("baris_terkontaminasi", 0) for v in pipe.get(lang, {}).get("per_source", {}).values())
        for lang in ("ban", "ind")
    }
    w(
        "\nCatatan: sisi Bali NusaX-MT test identik dengan NusaX-senti Bali test (checksum sama), karena korpus MT "
        "NusaX dibuat dari terjemahan data sentimen; keduanya tetap dikunci."
    )
    w(
        f"\nBaris latih yang dibuang karena memuat 8-gram kata dari set evaluasi: Bali {cont['ban']}, Indonesia "
        f"{cont['ind']}. Selain itu **1.977 kalimat FLORES-200 ban_Latn yang ada di Glot500-c dibuang utuh** saat "
        "ekstraksi. File terkunci (read-only) ada di `data/eval_locked/`.\n"
    )

    w("## 8. Anggaran token untuk Barong-500M\n")
    w(
        f"Bali unik (train) U = **{fmt(U_ban)}** token sementara ({fmt(U_ban_strict)} tanpa domain berlisensi belum "
        f"jelas). Indonesia tersedia {fmt(U_ind)}.\n"
    )
    w(
        "Pembanding: Chinchilla (Hoffmann et al. 2022) ≈ 20 token/parameter → **~10B token** untuk 500M. "
        "Muennighoff et al. 2023: pengulangan sampai ~4 epoch hampir setara data baru; nilai efektif "
        "U·(1 + R*·(1−e^(−(E−1)/R*))) dengan R* ≈ 15,4.\n"
    )
    w(
        "| Epoch Bali | Bali dilihat | Bali efektif (Muennighoff) | Rasio Bali:Indo | Indo dibutuhkan | Indo cukup? | Total token | % Chinchilla | Jam H100 SXM | Jam H100 PCIe |"
    )
    w("|---:|---:|---:|---|---:|:---:|---:|---:|---:|---:|")
    budget = []
    for e in EPOCHS:
        seen = U_ban * e
        eff = muennighoff_effective(U_ban, e)
        for rb, ri in RATIOS:
            ind_need = seen * ri / rb
            total = seen + ind_need
            ok = "ya" if ind_need <= U_ind else f"tidak ({ind_need / U_ind:.1f}× epoch)"
            hs = h100_hours(total, H100["H100 SXM (989 TFLOPS)"])
            hp = h100_hours(total, H100["H100 PCIe (756 TFLOPS)"])
            budget.append(
                {
                    "epochs": e,
                    "ratio": f"{rb}:{ri}",
                    "bali_seen": seen,
                    "bali_eff": eff,
                    "ind": ind_need,
                    "total": total,
                    "h_sxm": hs,
                    "h_pcie": hp,
                }
            )
            w(
                f"| {e} | {fmt(seen)} | {fmt(eff)} | {rb}:{ri} | {fmt(ind_need)} | {ok} | {fmt(total)} | "
                f"{100 * total / 10e9:.0f}% | {hs:.1f} | {hp:.1f} |"
            )
    w(
        f"\nJam H100 = token × 6N × (1 + {ATTN_OVERHEAD_2K:.0%} attention di konteks 2k) / (peak bf16 × MFU {MFU:.0%}); "
        "belum termasuk smoke test 15 menit, evaluasi, dan checkpoint (tambahkan ~10%).\n"
    )
    return "\n".join(L), budget, U_ban, U_ban_strict, U_ind


def main() -> None:
    tok = train_tokenizer()
    res = collect(tok)
    pipe = {
        lang: json.loads((CLEAN / lang / "_stats.json").read_text())
        for lang in ("ban", "ind")
        if (CLEAN / lang / "_stats.json").exists()
    }
    with (ROOT / "data" / "manifest.csv").open() as f:
        manifest = list(csv.DictReader(f))
    body, budget, U_ban, U_strict, U_ind = build_report(res, pipe, manifest)
    tail = ROOT / "reports" / "corpus_tail.md"
    REPORT.write_text(body + ("\n" + tail.read_text() if tail.exists() else ""))
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(
        json.dumps(
            {
                "agg": [
                    {"lang": k[0], "split": k[1], "source": k[2], "script": k[3], "register": k[4], "kawi": k[5], **v}
                    for k, v in res["agg"].items()
                ],
                "length_pcts": {
                    g: {"n": len(v), "p50": pct(v, 0.5), "p90": pct(v, 0.9), "p99": pct(v, 0.99), "max": max(v)}
                    for g, v in res["lengths"].items()
                },
                "flagged": dict(res["flagged"]),
                "budget": budget,
                "U_ban": U_ban,
                "U_ban_strict": U_strict,
                "U_ind": U_ind,
            },
            indent=1,
            ensure_ascii=False,
        )
    )
    print(f"ditulis: {REPORT}\nU_ban={U_ban:,} U_ban_strict={U_strict:,} U_ind={U_ind:,}")


if __name__ == "__main__":
    main()
