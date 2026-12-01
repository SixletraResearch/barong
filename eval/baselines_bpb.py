"""Pembanding bpb Barong vs baseline (PROMPT.md Fase 5): Qwen3-0.6B-Base dan Gemma3-1B-pt.

    .venv/bin/python eval/baselines_bpb.py exports/barong-uji-50m [exports/...]   # → reports/baselines_bpb.md

Baseline hanya dipakai untuk evaluasi; keluarannya tidak pernah masuk ke data latih (DECISIONS §4, Gemma Terms of Use
§1.1(e)). bpb = Σ NLL (nat) / (ln 2 · Σ byte UTF-8), jadi adil lintas tokenizer.
- Data uji terkunci (`data/eval_locked/`): setiap baris satu dokumen, diawali token awal model.
- Held-out Barong (≤1 MB per set, urutan sama seperti `barong.train.data`): dokumen panjang dinilai dengan jendela
  512 token, langkah 256; setiap token dinilai sekali dengan ≥256 token konteks (kecuali awal dokumen).
Token awal: <bos> kalau tokenizer punya, kalau tidak <|endoftext|>. Model Barong dengan token kontrol mendapat prefiks
<latin>/<aksara>/<id> sebagai konteks (tidak dinilai), sesuai cara ia dilatih.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
import unicodedata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "data" / "eval_locked"
CLEAN = ROOT / "data" / "clean"
BASELINES = {"Qwen3-0.6B-Base": "Qwen/Qwen3-0.6B-Base", "Gemma3-1B-pt": "unsloth/gemma-3-1b-pt"}
CAP_BYTES = 1_000_000
WINDOW, STRIDE = 512, 256
SETS = {  # nama → (jenis, sumber, token kontrol Barong)
    "FLORES-200 devtest ban_Latn": ("baris", LOCKED / "flores200.ban_Latn.devtest.txt", "<latin>"),
    "FLORES-200 devtest ind_Latn": ("baris", LOCKED / "flores200.ind_Latn.devtest.txt", "<id>"),
    "NusaX-MT test Bali": ("baris", LOCKED / "nusax_mt.test.balinese.txt", "<latin>"),
    "Held-out Bali Latin": ("dok", CLEAN / "ban" / "heldout_latin.jsonl.gz", "<latin>"),
    "Held-out Bali aksara": ("dok", CLEAN / "ban" / "heldout_aksara.jsonl.gz", "<aksara>"),
    "Held-out Indonesia": ("dok", CLEAN / "ind" / "heldout.jsonl.gz", "<id>"),
}


def load_texts(kind: str, path: Path) -> list[str]:
    if kind == "baris":
        return [t for line in path.read_text().splitlines() if (t := unicodedata.normalize("NFC", line.strip()))]
    out, total = [], 0
    with gzip.open(path, "rt") as fh:
        for line in fh:
            t = unicodedata.normalize("NFC", json.loads(line)["text"])
            out.append(t)
            total += len(t.encode())
            if total >= CAP_BYTES:
                break
    return out


@torch.no_grad()
def nll_sum(model, ids: list[int], n_ctx: int, dev) -> float:
    """Σ NLL token ids[n_ctx:] (ids[:n_ctx] = konteks: token awal + prefiks), jendela WINDOW langkah STRIDE."""
    total, start = 0.0, 0
    scored_upto = n_ctx  # token dengan indeks < scored_upto sudah dinilai (atau konteks)
    while True:
        end = min(start + WINDOW, len(ids))
        x = torch.tensor([ids[start:end]], device=dev)
        logits = model(input_ids=x, use_cache=False).logits[0]
        tgt = x[0, 1:]
        first = max(scored_upto, start + 1) - start - 1  # posisi logit pertama yang dinilai
        for i in range(first, end - start - 1, 128):  # potongan 128 posisi: vocab Gemma 262k
            j = min(i + 128, end - start - 1)
            total += torch.nn.functional.cross_entropy(logits[i:j].float(), tgt[i:j], reduction="sum").item()
        scored_upto = end
        if end >= len(ids):
            return total
        start += STRIDE


def evaluate(name: str, model, tok, start_id: int, ctl: bool, dev) -> dict:
    res = {}
    for set_name, (kind, path, ctl_tok) in SETS.items():
        prefix = [start_id] + ([tok.convert_tokens_to_ids(ctl_tok)] if ctl else [])
        nll, nbytes = 0.0, 0
        for text in load_texts(kind, path):
            ids = prefix + tok(text, add_special_tokens=False).input_ids
            nll += nll_sum(model, ids, len(prefix), dev)
            nbytes += len(text.encode())
        res[set_name] = round(nll / (math.log(2) * nbytes), 4)
        print(f"{name:28s} {set_name:30s} {res[set_name]:.4f}", flush=True)
    return res


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_json = ROOT / "reports" / "baselines_bpb.json"
    results = json.loads(out_json.read_text()) if out_json.exists() else {}
    todo = [(n, r, False) for n, r in BASELINES.items()] + [(Path(p).name, p, True) for p in sys.argv[1:]]
    for name, repo, is_barong in todo:
        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=is_barong)
        dtype = torch.float32 if is_barong else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, trust_remote_code=is_barong).to(dev).eval()
        ctl = is_barong and bool(json.loads((Path(repo) / "barong_run.json").read_text()).get("ctl"))
        start = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
        n_params = sum(p.numel() for p in model.parameters())
        results[name] = {"params": n_params, "ctl": ctl, "bpb": evaluate(name, model, tok, start, ctl, dev)}
        out_json.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        del model
        torch.cuda.empty_cache()

    L = ["# bpb Barong vs baseline\n", (__doc__ or "").split("\n\n", 1)[1].strip() + "\n"]
    names = list(results)
    L.append("| Set | " + " | ".join(f"{n} ({results[n]['params'] / 1e6:.0f}M)" for n in names) + " |")
    L.append("|---|" + "---:|" * len(names))
    for s in SETS:
        vals = [results[n]["bpb"].get(s) for n in names]
        best = min(v for v in vals if v is not None)
        cells = [("**" + f"{v:.4f}" + "**" if v == best else f"{v:.4f}") if v is not None else "—" for v in vals]
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L.append("\nLebih rendah lebih baik; tebal = terbaik per baris.")
    (ROOT / "reports" / "baselines_bpb.md").write_text("\n".join(L) + "\n")
    print("ditulis: reports/baselines_bpb.md", flush=True)


if __name__ == "__main__":
    main()
