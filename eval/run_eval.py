"""Evaluasi model Barong hasil ekspor transformers (PROMPT.md Fase 5, bagian yang tidak butuh model baseline).

    .venv/bin/python eval/run_eval.py exports/barong-uji-50m       # → reports/evaluasi-barong-uji-50m.md + .json

1. bpb pada data uji terkunci (`data/eval_locked/`): FLORES-200 devtest ban_Latn dan ind_Latn, NusaX-MT test
   Bali. Setiap baris satu dokumen diawali <s>; bpb = Σ NLL / (ln 2 · Σ byte UTF-8). Data ini tidak pernah dipakai
   untuk melatih atau memilih model (ukuran dipilih dengan held-out Barong).
2. Validitas aksara: prompt = 48 token pertama tiap dokumen held-out aksara, 2 sampel × 96 token baru (suhu 0,8,
   top-p 0,95) × 5 seed sampling, tanpa dan dengan constrained decoding (`barong.aksara.constrain`). Setiap run aksara Bali (U+1B00–U+1B7F, ZWJ/ZWNJ) di-shape dengan HarfBuzz + Noto Sans
   Balinese; dihitung glyph lingkaran putus-putus (U+25CC, disisipkan HarfBuzz untuk urutan tak valid) dan .notdef.
   Rujukan: kelanjutan asli dokumen yang sama (teks manusia) dengan panjang token yang sama.
3. Contoh keluaran Latin dan aksara untuk dibaca manusia, dan hafalan: run kata terpanjang tiap contoh Latin yang
   muncul persis di korpus latih Bali, sumbernya, dan jumlah dokumen latih yang memuatnya.
Model dengan token kontrol diberi prefiks <latin>/<aksara>/<id> sebagai konteks (tidak dinilai). Perbandingan
bpb dengan Qwen3-0.6B-Base / Gemma3-1B-pt: `eval/baselines_bpb.py` → `reports/baselines_bpb.md`.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "data" / "eval_locked"
FONT = Path("/usr/share/fonts/noto/NotoSansBalinese-Regular.ttf")
BOS = 1
LOCKED_SETS = {  # nama → (berkas, token kontrol untuk model yang dilatih dengan token kontrol)
    "FLORES-200 devtest ban_Latn": ("flores200.ban_Latn.devtest.txt", "<latin>"),
    "FLORES-200 devtest ind_Latn": ("flores200.ind_Latn.devtest.txt", "<id>"),
    "NusaX-MT test Bali": ("nusax_mt.test.balinese.txt", "<latin>"),
}
SEEDS = [0, 1, 2, 3, 4]
LATIN_PROMPTS = [
    "Om Swastyastu, titiang jagi",
    "Ring Bali wenten makudang-kudang",
    "Galungan inggih punika rahina",
    "Sang Prabu raris ngandika ring",
]


def is_bali(ch: str) -> bool:
    return "ᬀ" <= ch <= "᭿" or ch in "‌‍"


@torch.no_grad()
def line_bpb(model, tok, lines: list[str], dev, prefix: list[int] = ()) -> float:
    """bpb per baris. `prefix` (mis. token kontrol) ikut sebagai konteks setelah <s>, tidak ikut dinilai."""
    nll, nbytes = 0.0, 0
    for line in lines:
        line = unicodedata.normalize("NFC", line.strip())
        if not line:
            continue
        ctx = [BOS, *prefix]
        ids = torch.tensor([[*ctx, *tok(line, add_special_tokens=False).input_ids]], device=dev)
        logits = model(ids, use_cache=False).logits.float()
        start = len(ctx) - 1  # logit posisi start memprediksi token pertama baris
        nll += torch.nn.functional.cross_entropy(logits[0, start:-1], ids[0, start + 1 :], reduction="sum").item()
        nbytes += len(line.encode())
    return nll / (math.log(2) * nbytes)


class Renderer:
    def __init__(self):
        import uharfbuzz as hb

        self.hb = hb
        self.font = hb.Font(hb.Face(hb.Blob.from_file_path(str(FONT))))
        self.dotted = self.font.get_nominal_glyph(0x25CC)

    def check(self, text: str, start: int = 0) -> dict:
        """Karakter aksara, lingkaran putus-putus, dan .notdef pada run aksara di `text`, hanya untuk posisi ≥ start.
        Setiap glyph bermasalah dicatat dengan cuplikan kode titik di sekitarnya (untuk diagnosis)."""
        runs, cur, s0 = [], [], 0
        for i, ch in enumerate(text):
            if is_bali(ch):
                if not cur:
                    s0 = i
                cur.append(ch)
            elif cur:
                runs.append((s0, "".join(cur)))
                cur = []
        if cur:
            runs.append((s0, "".join(cur)))
        chars = dotted = notdef = 0
        snippets = []
        for off, r in runs:
            buf = self.hb.Buffer()
            buf.add_str(r)
            buf.guess_segment_properties()
            self.hb.shape(self.font, buf, {})
            chars += sum(1 for k in range(len(r)) if off + k >= start)
            for g in buf.glyph_infos:
                pos = off + g.cluster  # cluster = indeks karakter di run (buffer UTF-32 dari add_str)
                if pos < start or (g.codepoint != self.dotted and g.codepoint != 0) or r[g.cluster] == "\u25cc":
                    continue
                dotted += g.codepoint == self.dotted
                notdef += g.codepoint == 0
                snippets.append(" ".join(f"{ord(c):04X}" for c in r[max(0, g.cluster - 2) : g.cluster + 2]))
        return {"chars": chars, "dotted": dotted, "notdef": notdef, "snippets": snippets}


def cont_check(rend: Renderer, prefix: str, text: str) -> dict:
    """Cek hanya lanjutan, tapi di-shape bersama prompt: lanjutan yang dipotong di batas token bisa diawali tanda
    vokal milik gugus terakhir prompt; dicek terpisah, HarfBuzz akan salah menandainya tak valid."""
    return rend.check(prefix + text, start=len(prefix))


def memorization(samples: list[str]) -> list[dict]:
    """Run kata terpanjang tiap sampel yang muncul persis di data latih Bali (pencarian biner per posisi awal)."""
    docs = []
    with gzip.open(ROOT / "data" / "clean" / "ban" / "train.jsonl.gz", "rt") as fh:
        for line in fh:
            j = json.loads(line)
            docs.append((j.get("source", "?"), j["text"]))
    big = "\n".join(t for _, t in docs)
    out = []
    for text in samples:
        words, best, span = text.split(), 0, ""
        for i in range(len(words)):
            lo, hi = best + 1, len(words) - i
            while lo <= hi:
                mid = (lo + hi) // 2
                if " ".join(words[i : i + mid]) in big:
                    best, span, lo = mid, " ".join(words[i : i + mid]), mid + 1
                else:
                    hi = mid - 1
        hits = [s for s, t in docs if span and span in t]
        out.append({"kata": len(words), "run": best, "teks": span, "sumber": sorted(set(hits)), "dokumen": len(hits)})
    return out


def summarize(checks: list[dict]) -> dict:
    """Ringkasan untuk laporan (field `snippets` dirangkum terpisah)."""
    chars = sum(c["chars"] for c in checks)
    bad = sum(1 for c in checks if c["dotted"] or c["notdef"])
    return {
        "sampel": len(checks),
        "karakter_aksara": chars,
        "lingkaran_putus": sum(c["dotted"] for c in checks),
        "notdef": sum(c["notdef"] for c in checks),
        "sampel_bermasalah_%": round(100 * bad / max(1, len(checks)), 2),
        "per_1000_karakter": round(1000 * sum(c["dotted"] + c["notdef"] for c in checks) / max(1, chars), 3),
    }


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    export = Path(sys.argv[1])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(export, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True).to(dev).eval()
    run = json.loads((export / "barong_run.json").read_text())
    out = {"model": run, "bpb_terkunci": {}, "aksara": {}}
    ctl = bool(run.get("ctl"))  # model dengan token kontrol: prompt diawali <latin>/<aksara>/<id> (DECISIONS §7)

    def ctl_ids(token: str) -> list[int]:
        return [tok.convert_tokens_to_ids(token)] if ctl else []

    for name, fn in LOCKED_SETS.items():
        fn, ctl_tok = fn
        pre = [tok.convert_tokens_to_ids(ctl_tok)] if ctl else []
        out["bpb_terkunci"][name] = round(line_bpb(model, tok, (LOCKED / fn).read_text().splitlines(), dev, pre), 4)
        print(name, out["bpb_terkunci"][name], flush=True)

    rend = Renderer()
    with gzip.open(ROOT / "data" / "clean" / "ban" / "heldout_aksara.jsonl.gz", "rt") as fh:
        docs = [unicodedata.normalize("NFC", json.loads(line)["text"]) for line in fh]
    gen_checks, ref_checks, examples, per_seed = [], [], [], []
    prompts = []
    for d in docs:
        ids = tok(d, add_special_tokens=False).input_ids
        if len(ids) >= 48 + 96:
            pre = tok.decode(ids[:48])
            prompts.append((ids, pre))
            ref_checks.append(cont_check(rend, pre, tok.decode(ids[:144])[len(pre) :]))
    from transformers import LogitsProcessorList

    from barong.aksara.constrain import AksaraLogitsProcessor

    constraint = LogitsProcessorList([AksaraLogitsProcessor(tok, model.config.vocab_size)])
    con_checks, con_per_seed = [], []
    for seed in SEEDS:  # metrik ini ditentukan segelintir sampel, jadi diulang dengan beberapa seed sampling
        for constrained in (False, True):
            torch.manual_seed(seed)  # seed sama → beda hasil hanya karena constraint
            seed_checks = []
            for ids, pre in prompts:
                prompt = torch.tensor([[BOS, *ctl_ids("<aksara>"), *ids[:48]]], device=dev)
                gen = model.generate(
                    prompt.repeat(2, 1),
                    max_new_tokens=96,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    pad_token_id=0,
                    eos_token_id=None,
                    logits_processor=constraint if constrained else None,
                )
                for g in gen:
                    text = tok.decode(g[prompt.shape[1] :], skip_special_tokens=True)
                    seed_checks.append(cont_check(rend, pre, text))
                    if not constrained and len(examples) < 3:
                        examples.append((pre, text))
            (con_per_seed if constrained else per_seed).append(summarize(seed_checks)["per_1000_karakter"])
            (con_checks if constrained else gen_checks).extend(seed_checks)
    out["aksara"] = {
        "keluaran_model": summarize(gen_checks),
        "keluaran_model_constrained": summarize(con_checks),
        "teks_manusia": summarize(ref_checks),
        "per_seed_per_1000": per_seed,
        "per_seed_per_1000_constrained": con_per_seed,
        "pola_constrained": Counter(sn for c in con_checks for sn in c["snippets"]).most_common(8),
        "pola_model": Counter(sn for c in gen_checks for sn in c["snippets"]).most_common(8),
        "pola_manusia": Counter(sn for c in ref_checks for sn in c["snippets"]).most_common(8),
    }
    print(json.dumps(out["aksara"], ensure_ascii=False), flush=True)

    latin = []
    for p in LATIN_PROMPTS:
        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        ids = torch.cat([torch.tensor([[BOS, *ctl_ids("<latin>")]], device=dev), ids], dim=1)
        g = model.generate(ids, max_new_tokens=48, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=0)
        latin.append((p, tok.decode(g[0, ids.shape[1] :], skip_special_tokens=True)))

    out["hafalan"] = memorization([t for _, t in latin])
    (ROOT / "reports" / f"evaluasi-{export.name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    L = [f"# Evaluasi model uji coba — {run['run']}\n", (__doc__ or "").split("\n\n", 1)[1].strip() + "\n"]
    L += ["## bpb pada data uji terkunci\n", "| Set | bpb |", "|---|---:|"]
    L += [f"| {k} | {v:.4f} |" for k, v in out["bpb_terkunci"].items()]
    L += ["", f"bpb held-out Barong (pemilihan ukuran): {run.get('bpb')}", "", "## Validitas render aksara\n"]
    a = out["aksara"]
    L += ["| | Sampel | Karakter aksara | Lingkaran putus-putus | .notdef | Sampel bermasalah | Per 1000 karakter |"]
    L += ["|---|---:|---:|---:|---:|---:|---:|"]
    for k in ("keluaran_model", "keluaran_model_constrained", "teks_manusia"):
        s = a[k]
        L.append(
            f"| {k.replace('_', ' ')} | {s['sampel']} | {s['karakter_aksara']:,} | {s['lingkaran_putus']} | "
            f"{s['notdef']} | {s['sampel_bermasalah_%']}% | {s['per_1000_karakter']} |"
        )
    L += ["", f"Per seed sampling (per 1000 karakter): {', '.join(f'{v:g}' for v in a['per_seed_per_1000'])}; "]
    L[-1] += f"dengan constrained decoding: {', '.join(f'{v:g}' for v in a['per_seed_per_1000_constrained'])}."
    L += ["", "Sisa pola dengan constrained decoding: "]
    L[-1] += "; ".join(f"`{p}` ×{n}" for p, n in a["pola_constrained"]) or "—"
    L += ["", "Urutan kode titik di sekitar glyph bermasalah (terbanyak): model "]
    L[-1] += "; ".join(f"`{p}` ×{n}" for p, n in a["pola_model"]) or "—"
    L += ["", "Teks manusia: " + ("; ".join(f"`{p}` ×{n}" for p, n in a["pola_manusia"]) or "—")]
    L += ["", "## Contoh keluaran (sampling, tidak disunting)\n"]
    L += [f"- **{p}** → {t.strip()}" for p, t in latin]
    L += [f"- *(aksara)* {p[-60:]} **→** {t.strip()[:200]}" for p, t in examples]
    L += ["", "## Hafalan contoh Latin\n", "| Prompt | Kata | Run persis terpanjang | Sumber | Dokumen latih |"]
    L += ["|---|---:|---|---|---:|"]
    for (prm, _), m in zip(latin, out["hafalan"]):
        L.append(
            f"| {prm} | {m['kata']} | {m['run']} kata: {m['teks'][:90]} | {', '.join(m['sumber'])} | {m['dokumen']} |"
        )
    (ROOT / "reports" / f"evaluasi-{export.name}.md").write_text("\n".join(L) + "\n")
    print(f"ditulis: reports/evaluasi-{export.name}.md", flush=True)


if __name__ == "__main__":
    main()
