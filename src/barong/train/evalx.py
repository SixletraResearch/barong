"""Evaluasi tambahan untuk run yang sudah selesai: bpb Bali tanpa dokumen Kawi (DECISIONS §9).

    .venv/bin/python -m barong.train.evalx runs/kawi__tanpa__s1 [--device cpu]

Dokumen sama dengan set evaluasi dasar (urutan held-out sampai batas byte yang sama), lalu dokumen bertanda
Kawi dibuang. Hasil ditulis ke result.json["bpb_extra"].
"""

from __future__ import annotations

import argparse
import gzip
import json
import unicodedata
from pathlib import Path

import torch
from tokenizers import Tokenizer

from barong.model.core import BarongConfig, BarongLM
from barong.train.data import CLEAN, EVAL_CAP_BYTES, TOKS, evaluate_bpb
from barong.train.variants import control_tokens, parse

NONKAWI = {"ban_latin_nk": "heldout_latin", "ban_aksara_nk": "heldout_aksara"}


def nonkawi_docs(tok: Tokenizer, split: str, ctl: bool) -> list:
    docs, total = [], 0
    with gzip.open(CLEAN / "ban" / f"{split}.jsonl.gz", "rt") as fh:
        for line in fh:
            d = json.loads(line)
            text = unicodedata.normalize("NFC", d["text"])
            total += len(text.encode())
            if not d.get("tags", {}).get("kawi"):
                pre = [tok.token_to_id(p) for p in control_tokens(d, "ban")] if ctl else []
                ids = pre + tok.encode(text, add_special_tokens=False).ids
                docs.append((torch.tensor(ids, dtype=torch.int32), len(text.encode()), len(pre)))
            if total >= EVAL_CAP_BYTES:
                break
    return docs


def extra_eval(run_dir: Path, device: str = "cuda") -> dict:
    res_p = run_dir / "result.json"
    res = json.loads(res_p.read_text())
    if "bpb_extra" in res:
        return res["bpb_extra"]
    src = run_dir.parent / res["reused_from"] if res.get("reused_from") else run_dir
    meta = json.loads((src / "meta.json").read_text())
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model = BarongLM(BarongConfig(**meta["config"])).to(dev)
    model.load_state_dict(torch.load(src / "model.pt", map_location=dev, weights_only=True))
    tok = Tokenizer.from_file(str(TOKS / meta["args"]["tokenizer"] / "tokenizer.json"))
    ctl = "ctl" in parse(meta["args"].get("data_variant", "base"))
    extra = {
        name: round(evaluate_bpb(model, nonkawi_docs(tok, split, ctl), meta["args"]["seq"], dev), 5)
        for name, split in NONKAWI.items()
    }
    res["bpb_extra"] = extra
    res_p.write_text(json.dumps(res, indent=1))
    return extra


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--device", default="cpu", help="cpu aman saat GPU dipakai antrean ablasi")
    a = ap.parse_args()
    for r in a.runs:
        print(r, extra_eval(Path(r), a.device))


if __name__ == "__main__":
    main()
