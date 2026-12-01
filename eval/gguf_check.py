"""Uji GGUF Barong di llama.cpp (CPU): tokenisasi, perplexity vs PyTorch, kecepatan, contoh keluaran (PROMPT Fase 5).

    .venv/bin/python eval/gguf_check.py exports/barong-uji-50m-final ../llama.cpp/build/bin   # → reports/gguf.md

1. Tokenisasi: `llama-tokenize --file` vs tokenizer transformers ([<s>] + id) pada teks uji yang sama.
2. Perplexity: `llama-perplexity -c 512` pada FLORES-200 devtest ban_Latn, dan replika prosedurnya di PyTorch (seluruh
   teks ditokenisasi dengan <s>, potongan 512 token, token pertama tiap potongan diganti <s>, hanya separuh kedua
   yang dinilai). F16 llama.cpp harus sama dengan PyTorch; Q8_0/Q4_K_M menunjukkan biaya kuantisasi.
3. Kecepatan: `llama-bench` (prompt 128 token, generasi 64 token) di CPU laptop, 8 thread.
4. Contoh keluaran Q4_K_M lewat `llama-cli` dengan templat chat yang meneruskan prompt apa adanya (model dasar).
"""

from __future__ import annotations

import gzip
import json
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "data" / "eval_locked"
QUANTS = ["f16", "q8_0", "q4_k_m"]
N_CTX = 512
THREADS = 8
RAW_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
PROMPTS = [
    "<latin>Om Swastyastu, titiang jagi",
    "<latin>Galungan inggih punika rahina",
    "<aksara>ᬑᬁᬲ᭄ᬯᬲ᭄ᬢ᭄ᬬᬲ᭄ᬢᬸ᭞",
]


def run(cmd: list[str], timeout: int = 1800) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} gagal ({p.returncode}): {p.stderr[-800:]}")
    return p.stdout + p.stderr


def test_texts(tmp: Path) -> dict[str, Path]:
    out = {
        "FLORES devtest ban_Latn": LOCKED / "flores200.ban_Latn.devtest.txt",
        "NusaX-MT test Bali": LOCKED / "nusax_mt.test.balinese.txt",
    }
    for name, fn in (("Held-out Bali aksara", "heldout_aksara"), ("Held-out Bali Latin", "heldout_latin")):
        texts, total = [], 0
        with gzip.open(ROOT / "data" / "clean" / "ban" / f"{fn}.jsonl.gz", "rt") as fh:
            for line in fh:
                t = unicodedata.normalize("NFC", json.loads(line)["text"])
                texts.append(t)
                total += len(t.encode())
                if total > 200_000:
                    break
        p = tmp / f"{fn}.txt"
        p.write_text("\n".join(texts))
        out[name] = p
    return out


def tokenization(bin_dir: Path, gguf: Path, tok, files: dict[str, Path]) -> list[dict]:
    rows = []
    for name, path in files.items():
        text = path.read_text()
        llama = json.loads(
            run([str(bin_dir / "llama-tokenize"), "-m", str(gguf), "--file", str(path), "--ids", "--log-disable"])
            .strip()
            .splitlines()[-1]
        )
        hf = [1, *tok(unicodedata.normalize("NFC", text), add_special_tokens=False).input_ids]
        diff = next((i for i, (a, b) in enumerate(zip(llama, hf, strict=False)) if a != b), None)
        if diff is None and len(llama) != len(hf):
            diff = min(len(llama), len(hf))
        rows.append(
            {
                "set": name,
                "token_llama": len(llama),
                "token_hf": len(hf),
                "sama": diff is None,
                "unk_llama": llama.count(3),
                "byte_hf": sum(1 for i in hf if 10 <= i < 266),
                "beda_pertama": None if diff is None else tok.convert_ids_to_tokens(hf[max(0, diff - 2) : diff + 3]),
            }
        )
    return rows


@torch.no_grad()
def torch_ppl(export: Path, tok, text: str, dev) -> float:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True).to(dev).eval()
    ids = [1, *tok(unicodedata.normalize("NFC", text), add_special_tokens=False).input_ids]
    first, nll, count = N_CTX // 2, 0.0, 0
    for c in range(len(ids) // N_CTX):
        chunk = ids[c * N_CTX : (c + 1) * N_CTX]
        x = torch.tensor([[1, *chunk[1:]]], device=dev)
        logits = model(x, use_cache=False).logits[0].float()
        tgt = torch.tensor(chunk[first + 1 :], device=dev)
        nll += torch.nn.functional.cross_entropy(logits[first:-1], tgt, reduction="sum").item()
        count += len(tgt)
    return math.exp(nll / count)


def llama_ppl(bin_dir: Path, gguf: Path, path: Path) -> float:
    out = run(
        [
            str(bin_dir / "llama-perplexity"),
            "-m",
            str(gguf),
            "-f",
            str(path),
            "-c",
            str(N_CTX),
            "-b",
            str(N_CTX),
            "-t",
            str(THREADS),
        ]
    )
    return float(re.search(r"Final estimate: PPL = ([0-9.]+)", out).group(1))


def bench(bin_dir: Path, ggufs: list[Path]) -> str:
    args = [str(bin_dir / "llama-bench"), "-p", "128", "-n", "64", "-t", str(THREADS), "-o", "md"]
    for g in ggufs:
        args += ["-m", str(g)]
    return run(args).strip()


def generate(bin_dir: Path, gguf: Path, prompt: str) -> str:
    out = run(
        [
            str(bin_dir / "llama-cli"),
            "-m",
            str(gguf),
            "-p",
            prompt,
            "-n",
            "64",
            "-st",
            "--jinja",
            "--chat-template",
            RAW_TEMPLATE,
            "--temp",
            "0.7",
            "--top-p",
            "0.9",
            "--repeat-penalty",
            "1.15",
            "-s",
            "0",
            "-t",
            str(THREADS),
            "--simple-io",
            "--no-display-prompt",
            "--log-disable",
        ],
        timeout=300,
    )
    keep, speed, started = [], "", False
    for line in out.splitlines():  # teks model ada di antara gema prompt ("> …") dan baris statistik
        if line.startswith("> "):
            started = True
            continue
        if line.startswith("[ Prompt:"):
            speed = line.strip("[] ")
            break
        if started:
            keep.append(line)
    return " ".join(" ".join(keep).split()) + (f" *({speed})*" if speed else "")


def main() -> None:
    from transformers import AutoTokenizer

    export, bin_dir = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    ggufs = [export.parent / "gguf" / f"{export.name}-{q}.gguf" for q in QUANTS]
    tok = AutoTokenizer.from_pretrained(export, trust_remote_code=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res: dict = {"ukuran_MB": {g.name: round(g.stat().st_size / 1e6, 1) for g in ggufs}}
    with tempfile.TemporaryDirectory() as td:
        files = test_texts(Path(td))
        res["tokenisasi"] = tokenization(bin_dir, ggufs[0], tok, files)
        print(json.dumps(res["tokenisasi"], ensure_ascii=False), flush=True)
    flores = LOCKED / "flores200.ban_Latn.devtest.txt"
    res["ppl"] = {"PyTorch float32": round(torch_ppl(export, tok, flores.read_text(), dev), 4)}
    for g in ggufs:
        res["ppl"][g.name] = round(llama_ppl(bin_dir, g, flores), 4)
    print(json.dumps(res["ppl"]), flush=True)
    res["bench"] = bench(bin_dir, ggufs)
    res["contoh"] = [(p, generate(bin_dir, ggufs[-1], p)) for p in PROMPTS]
    (ROOT / "reports" / "gguf.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    L = ["# GGUF Barong di llama.cpp (CPU)\n", (__doc__ or "").split("\n\n", 1)[1].strip() + "\n"]
    L += ["## Ukuran\n", "| File | MB |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in res["ukuran_MB"].items()]
    L += [
        "",
        "## Tokenisasi llama.cpp vs transformers\n",
        "| Set | Token llama.cpp | Token transformers | Sama persis | <unk> llama.cpp | Token byte transformers |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for r in res["tokenisasi"]:
        L.append(
            f"| {r['set']} | {r['token_llama']:,} | {r['token_hf']:,} | {'ya' if r['sama'] else 'tidak'} | "
            f"{r['unk_llama']} | {r['byte_hf']} |"
        )
    L += [
        "",
        f"## Perplexity FLORES-200 devtest ban_Latn (n_ctx {N_CTX})\n",
        "| Model | PPL | vs PyTorch |",
        "|---|---:|---:|",
    ]
    base = res["ppl"]["PyTorch float32"]
    L += [f"| {k} | {v:.4f} | {100 * (v / base - 1):+.2f}% |" for k, v in res["ppl"].items()]
    L += ["", f"## Kecepatan CPU (Ryzen 7 5800H, {THREADS} thread)\n", res["bench"], "", "## Contoh keluaran Q4_K_M\n"]
    L += [f"- **{p}** → {t}" for p, t in res["contoh"]]
    (ROOT / "reports" / "gguf.md").write_text("\n".join(L) + "\n")
    print("ditulis: reports/gguf.md", flush=True)


if __name__ == "__main__":
    main()
