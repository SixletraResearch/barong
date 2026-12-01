"""Tahap 2: data/interim → data/clean/<lang>/ (normalisasi, LID, penanda, teks sakral, dedup,
dekontaminasi, split held-out).

    .venv/bin/python -m barong.corpus.pipeline --lang ban
    .venv/bin/python -m barong.corpus.pipeline --lang ind --workers 6

Tiga lintasan supaya RAM tetap kecil: (1) stream + saring + signature MinHash → file sementara,
(2) cluster near-duplicate, (3) stream ulang → dekontaminasi → split → tulis.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from barong.corpus import decontam, dedup, lid, text

ROOT = Path(__file__).resolve().parents[3]
INTERIM = ROOT / "data" / "interim"
CLEAN = ROOT / "data" / "clean"
REVIEW = ROOT / "data" / "review"

# Urutan = prioritas saat dedup (yang lebih awal dipertahankan).
SOURCES = {
    "ban": [
        "banwikisource",
        "banwiki",
        "basaibu",
        "barong_data",
        "glot500_ban",
        "madlad_ban:clean",
        "blogs_ban",
        "fineweb2_ban",
        "madlad_ban:noisy",
    ],
    "ind": ["idwikisource", "idwiki"],
}
CURATED = {"banwikisource", "banwiki", "glot500_ban", "idwikisource", "idwiki"}
# Tanda per sumber (bisa dibuang tanpa menjalankan ulang pipeline).
FLAG_SOURCES = {"basaibu": "basaibu_ai_train_no"}
FLAG_DOMAINS = {
    "dictionary.basabali.org": "basabali_lisensi_belum_jelas",
    "www.bible.is": "alkitab_hak_cipta_LAI",
    "bibles.org": "alkitab_hak_cipta_LAI",
    "www.bibles.org": "alkitab_hak_cipta_LAI",
    "id.scribd.com": "scribd_dokumen_unggahan",
    "www.scribd.com": "scribd_dokumen_unggahan",
}
KAWI_SCORE_MIN = 2.0  # penanda per 1000 karakter; dikalibrasi di laporan korpus
MIN_CHARS = 50


def iter_interim(lang: str):
    for spec in SOURCES[lang]:
        name, _, sub = spec.partition(":")
        with gzip.open(INTERIM / f"{name}.jsonl.gz", "rt") as fh:
            for line in fh:
                d = json.loads(line)
                if sub and d["meta"].get("madlad_split") != sub:
                    continue
                d["source_key"] = spec
                yield d


def _prep(d: dict) -> tuple[dict, np.ndarray | None]:
    t = text.normalize(d["text"])
    d["text"] = t
    if len(t) < MIN_CHARS:
        return d, None
    nb, nl = text.script_stats(t)
    lat = text.latin_view(t, nb)
    a, s, nw = text.register_scores(lat)
    cats = d["meta"].get("categories", [])
    d["tags"] = {
        "script": text.script_tag(nb, nl),
        "n_bali": nb,
        "n_latin": nl,
        "register": text.register_tag(a, s, nw),
        "reg_alus": a,
        "reg_andap": s,
        "kawi_score": round(text.kawi_score(lat), 2),
        "kawi_genre": bool(text.KAWI_GENRE.search(" ".join([d["title"], *cats]))),
        "usada": bool(text.USADA.search(" ".join([d["title"], *cats]))),
        "legacy_font": text.legacy_font_suspect(t),
    }
    heavy = nb >= 0.3 * max(1, nb + nl)
    d["tags"]["mantra_density"] = round(text.mantra_density(lat, t, heavy)[0], 2)
    d["sacred"] = text.sacred_reason(
        d["title"],
        cats,
        lat,
        t,
        title_rule=d["source"].endswith("wikisource"),
        aksara_heavy=heavy,
        usada=d["tags"]["usada"],
    )
    char_mode = d["tags"]["script"] == "aksara"
    return d, dedup.signature(t, char_mode)


def _keep_by_lid(d: dict, prof: dict) -> str | None:
    """Aturan simpan berbasis LID.

    - Indonesia: ≥50% karakter baris berlabel ind_Latn.
    - Dokumen dengan ≥30% huruf aksara Bali: simpan (aksara Bali hanya untuk Bali/Kawi/Sasak).
    - Sumber kurasi Bali (wiki, wikisource, NLLB-seed): buang hanya kalau jelas bukan Bali, yaitu porsi
      ban + Kawi < 20%. Artikel banwiki sering memuat baris nama/daftar berbahasa Inggris/Indonesia
      sehingga ambang 50% membuang artikel berbahasa Bali yang sah. Di Wikisource, Kawi/Jawa Kuna
      Latin terbaca jav_Latn oleh GlotLID (tidak ada label kaw_Latn), jadi jav_Latn dihitung Kawi.
    - Web: ≥50% ban_Latn; MADLAD noisy ≥80%.
    """
    frac = prof["frac"]
    if d["lang"] == "ind":
        return None if frac.get("ind_Latn", 0) >= 0.5 else f"lid:{prof['top']}"
    tg = d["tags"]
    if tg["n_bali"] >= 0.3 * max(1, tg["n_bali"] + tg["n_latin"]):
        return None
    bf, kf = lid.bali_fraction(frac), lid.kawi_fraction(frac)
    if d["source"] == "banwikisource":
        kf += frac.get("jav_Latn", 0)
    if d["source"] in CURATED:
        return None if bf + kf >= 0.2 else f"lid:{prof['top']}"
    need = 0.8 if d["source_key"] == "madlad_ban:noisy" else 0.5
    return None if bf >= need else f"lid:{prof['top']}"


_SENT_SPLIT = re.compile(r"(?<=[.!?\u1B5F\u1B5E])\s+|\n+")
_NONWORD = re.compile(r"\W+")


def _sentence_keys(txt: str, join_lines: bool):
    """(hash kalimat ternormalisasi, panjang) untuk kalimat ≥40 karakter. Baris visual PDF disambung dulu."""
    if join_lines:
        txt = re.sub(r"(?<!\n)\n(?!\n)", " ", txt)
    for sent in _SENT_SPLIT.split(txt):
        norm = _NONWORD.sub(" ", sent.lower()).strip()
        if len(norm) >= 40:
            yield hash(norm), len(sent)


def heldout_bucket(d: dict, lang: str) -> str:
    key = d["meta"].get("work") or d["id"]
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 1000
    if lang == "ind":
        return "heldout" if h < 2 else "train"
    if d["tags"]["script"] in ("aksara", "campuran"):
        return "heldout_aksara" if h < 50 else "train"
    return "heldout_latin" if h < 10 else "train"


def run(lang: str, workers: int) -> dict:
    out_dir = CLEAN / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    REVIEW.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_pass1.jsonl.gz"
    stats: dict = defaultdict(Counter)
    detector = lid.GlotLID()
    sigs: list[np.ndarray] = []
    exact_seen: dict[str, int] = {}
    exact_dup: set[int] = set()
    sacred_log = open(REVIEW / f"sacred_excluded.{lang}.jsonl", "w")
    lid_log = open(REVIEW / f"lid_dropped.{lang}.jsonl", "w")
    n = 0
    print(f"[{lang}] lintasan 1: normalisasi, LID, penanda, signature", flush=True)
    with gzip.open(tmp, "wt") as out, mp.Pool(workers) as pool:
        for d, sig in pool.imap(_prep, iter_interim(lang), chunksize=32):
            sk = d["source_key"]
            stats[sk]["masuk"] += 1
            if sig is None:
                stats[sk]["buang:terlalu_pendek"] += 1
                continue
            d["lang"] = lang
            prof = detector.profile(d["text"], max_lines=400 if lang == "ban" else 40)
            d["lid"] = prof
            reason = _keep_by_lid(d, prof)
            if reason:
                stats[sk]["buang:lid"] += 1
                lid_log.write(
                    json.dumps(
                        {"id": d["id"], "reason": reason, "frac": prof["frac"], "text": d["text"][:300]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue
            if d["sacred"]:
                stats[sk]["buang:sakral"] += 1
                sacred_log.write(
                    json.dumps(
                        {
                            "id": d["id"],
                            "title": d["title"],
                            "reason": d["sacred"],
                            "url": d["meta"].get("url", ""),
                            "chars": len(d["text"]),
                            "text": d["text"][:300],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue
            if d["source"] in FLAG_SOURCES:
                d.setdefault("flags", []).append(FLAG_SOURCES[d["source"]])
            dom = d["meta"].get("domain")
            if dom in FLAG_DOMAINS:
                d.setdefault("flags", []).append(FLAG_DOMAINS[dom])
            if lang == "ban":
                kf = lid.kawi_fraction(prof["frac"]) + (
                    prof["frac"].get("jav_Latn", 0) if d["source"] == "banwikisource" else 0
                )
                d["tags"]["kawi"] = bool(
                    kf >= 0.3 or d["tags"]["kawi_score"] >= KAWI_SCORE_MIN or d["tags"]["kawi_genre"]
                )
                d["tags"]["kawi_lid_frac"] = kf
            k = dedup.exact_key(d["text"])
            if k in exact_seen:
                exact_dup.add(n)
            else:
                exact_seen[k] = n
            sigs.append(sig)
            out.write(json.dumps(d, ensure_ascii=False) + "\n")
            n += 1
    sacred_log.close()
    lid_log.close()
    del exact_seen

    print(f"[{lang}] lintasan 2: MinHash-LSH atas {n} dokumen", flush=True)
    sig_arr = np.stack(sigs) if sigs else np.zeros((0, dedup.NUM_PERM), np.uint32)
    del sigs
    roots, verified = dedup.near_dup_clusters(sig_arr)
    del sig_arr
    cluster_size = Counter(roots.tolist())

    print(f"[{lang}] lintasan 3: dekontaminasi, split, tulis", flush=True)
    sets = decontam.load_eval_sets()
    locked = decontam.lock(sets)
    dc = decontam.Decontaminator(sets)
    writers = {}
    dedup_log = open(REVIEW / f"dedup_removed.{lang}.jsonl", "w")
    first_text: dict[int, str] = {}
    reg_samples: dict[str, list] = defaultdict(list)
    kawi_samples: list = []
    rnd = random.Random(0)
    seen_sent: set[int] = set()
    merge: dict | None = None

    def emit(doc: dict) -> None:
        doc.pop("_last", None)
        if doc["source"] == "barong_data":
            doc["tags"]["script"] = text.script_tag(doc["tags"]["n_bali"], doc["tags"]["n_latin"])
        split = heldout_bucket(doc, lang)
        if split not in writers:
            writers[split] = gzip.open(out_dir / f"{split}.jsonl.gz", "wt")
        writers[split].write(json.dumps(doc, ensure_ascii=False) + "\n")
        stats[doc["source_key"]][f"simpan:{split}"] += 1
        stats[doc["source_key"]]["karakter_simpan"] += len(doc["text"])

    with gzip.open(tmp, "rt") as fh:
        for i, line in enumerate(fh):
            d = json.loads(line)
            sk = d["source_key"]
            if i in exact_dup:
                stats[sk]["buang:dup_tepat"] += 1
                continue
            if cluster_size[roots[i]] > 1 and roots[i] == i:
                first_text[i] = d["id"] + " :: " + d["text"][:160]
            if roots[i] != i:
                stats[sk]["buang:dup_mirip"] += 1
                if rnd.random() < 0.05:
                    dedup_log.write(
                        json.dumps(
                            {
                                "removed": d["id"] + " :: " + d["text"][:160],
                                "kept": first_text.get(int(roots[i]), "?"),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                continue
            if lang == "ban":
                # dedup kalimat lintas sumber: buang dokumen yang ≥50% kalimatnya (≥40 karakter) sudah muncul di
                # dokumen berprioritas lebih tinggi (mis. halaman majalah SSB yang juga terbit di blog SSB, atau buku
                # yang juga ada di Wikisource). MinHash per dokumen tidak menangkap kasus "termuat di dalam".
                keys = list(_sentence_keys(d["text"], join_lines=d["source"] == "barong_data"))
                total = sum(n for _, n in keys)
                dup = sum(n for k, n in keys if k in seen_sent)
                if total and dup >= 0.5 * total:
                    stats[sk]["buang:dup_kalimat"] += 1
                    continue
                seen_sent.update(k for k, _ in keys)
            cleaned, dropped = dc.clean(d["text"])
            if dropped:
                stats[sk]["baris_terkontaminasi"] += dropped
                if len(cleaned) < 0.5 * len(d["text"]) or len(cleaned) < MIN_CHARS:
                    stats[sk]["buang:kontaminasi"] += 1
                    continue
                d["text"] = cleaned
                stats[sk]["dokumen_dibersihkan"] += 1
            d["near_dup_cluster"] = cluster_size[i]
            if d["source"] == "barong_data":
                # halaman PDF berurutan dari berkas yang sama digabung kembali setelah penyaringan per halaman
                if merge and (merge["meta"]["work"] != d["meta"]["work"] or d["meta"]["page"] != merge["_last"] + 1):
                    emit(merge)
                    merge = None
                if merge is None:
                    merge = {**d, "_last": d["meta"]["page"], "tags": dict(d["tags"])}
                else:
                    merge["text"] += "\n" + d["text"]
                    merge["_last"] = d["meta"]["page"]
                    merge["tags"]["n_bali"] += d["tags"]["n_bali"]
                    merge["tags"]["n_latin"] += d["tags"]["n_latin"]
                    stats[sk]["halaman_digabung"] += 1
            else:
                if merge:
                    emit(merge)
                    merge = None
                emit(d)
            if lang == "ban":
                tg = d["tags"]
                if tg["script"] != "aksara" and rnd.random() < 0.05 and len(reg_samples[tg["register"]]) < 25:
                    reg_samples[tg["register"]].append(
                        {
                            "id": d["id"],
                            "register": tg["register"],
                            "alus": tg["reg_alus"],
                            "andap": tg["reg_andap"],
                            "text": d["text"][:600],
                        }
                    )
                if tg["kawi"] and rnd.random() < 0.2 and len(kawi_samples) < 40:
                    kawi_samples.append(
                        {
                            "id": d["id"],
                            "title": d["title"],
                            "kawi_score": tg["kawi_score"],
                            "genre": tg["kawi_genre"],
                            "lid_kawi": tg["kawi_lid_frac"],
                            "text": d["text"][:600],
                        }
                    )
    if merge:
        emit(merge)
    for w in writers.values():
        w.close()
    dedup_log.close()
    tmp.unlink()
    if lang == "ban":
        with open(REVIEW / "register_sample.ban.jsonl", "w") as f:
            for rows in reg_samples.values():
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(REVIEW / "kawi_sample.ban.jsonl", "w") as f:
            for r in kawi_samples:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    result = {
        "per_source": {k: dict(v) for k, v in stats.items()},
        "near_dup_pairs_verified": verified,
        "eval_locked": locked,
    }
    (out_dir / "_stats.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["ban", "ind"], required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    res = run(args.lang, args.workers)
    print(json.dumps(res["per_source"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
