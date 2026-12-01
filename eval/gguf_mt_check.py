"""Terjemahan model tahap 2 di llama.cpp (CPU): apakah GGUF menjalankan format fine-tuning dengan benar, dan berapa biaya
kuantisasinya.

    .venv/bin/python eval/gguf_mt_check.py exports/barong-uji-50m-p3-s2 ../llama.cpp/build/bin   # → reports/gguf_tahap2.md
    .venv/bin/python eval/gguf_mt_check.py exports/barong-uji-50m-p4a-s2 ../llama.cpp/build/bin reports/gguf_tahap2_p4a.md

100 kalimat NusaX-MT test per arah (kalimat 101–200; tidak dipakai melatih). Prompt sama dengan fine-tuning:
`<s><ctl sumber>sumber\\n<ctl target>`, lewat `llama-cli` dengan templat chat yang meneruskan teks apa adanya. Greedy tanpa
penalti pengulangan di kedua sisi (llama.cpp tidak punya no_repeat_ngram), keluaran dipotong di baris baru pertama.
Dilaporkan: berapa keluaran sama persis dengan PyTorch float32, dan chrF++ corpus terhadap rujukan.
"""

from __future__ import annotations

import subprocess
import sys
import unicodedata
from pathlib import Path

import sacrebleu
import torch

ROOT = Path(__file__).resolve().parents[1]
TPL = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
QUANTS = ["f16", "q8_0", "q4_k_m"]
LO, HI = 100, 200


def llama_greedy(bin_dir: Path, gguf: Path, src_ctl: str, tgt_ctl: str, src: str) -> str:
    cmd = [str(bin_dir / "llama-cli"), "-m", str(gguf), "-p", f"{src_ctl}{src}\n{tgt_ctl}", "-n", "128", "-st"]
    cmd += ["--jinja", "--chat-template", TPL, "--temp", "0", "--repeat-penalty", "1.0", "-t", "8"]
    cmd += ["--simple-io", "--no-display-prompt", "--log-disable"]
    lines = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=True).stdout.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith("> ")) + 1  # gema prompt: "> <ctl>sumber", lalu "<ctl>"
    while lines[i].strip() != tgt_ctl:
        i += 1
    out = lines[i + 1] if not lines[i + 1].startswith("[ Prompt:") else ""
    return out.strip()


def main() -> None:
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    from barong.train.finetune import EOS, TASKS, encode

    export, bin_dir = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
    report = ROOT / (sys.argv[3] if len(sys.argv) > 3 else "reports/gguf_tahap2.md")

    def lines(f: str) -> list[str]:
        p = ROOT / "data" / "eval_locked" / f
        return [unicodedata.normalize("NFC", x.strip()) for x in p.read_text().splitlines()][LO:HI]

    nb, ni = lines("nusax_mt.test.balinese.txt"), lines("nusax_mt.test.indonesian.txt")
    data = {"ban2id": (nb, ni), "id2ban": (ni, nb)}
    tok = Tokenizer.from_file(str(export / "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True).eval()

    @torch.no_grad()
    def torch_greedy(task: str, src: str) -> str:
        ids, _ = encode(tok, task, src, None)
        out = model.generate(
            torch.tensor([ids]), max_new_tokens=128, do_sample=False, eos_token_id=EOS, pad_token_id=EOS
        )
        o = out[0, len(ids) :].tolist()
        o = o[: o.index(EOS)] if EOS in o else o
        return tok.decode(o).strip().split("\n")[0].strip()

    rows = []
    for task, (src, ref) in data.items():
        pt = [torch_greedy(task, s) for s in src]
        rows.append((task, "PyTorch float32", len(pt), sacrebleu.corpus_chrf(pt, [ref], word_order=2).score))
        for q in QUANTS:
            g = export.parent / "gguf" / f"{export.name}-{q}.gguf"
            hyp = [llama_greedy(bin_dir, g, *TASKS[task], s) for s in src]
            same = sum(a == b for a, b in zip(hyp, pt, strict=True))
            rows.append((task, f"llama.cpp {q}", same, sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score))
            print(rows[-1], flush=True)
    sizes = {q: (export.parent / "gguf" / f"{export.name}-{q}.gguf").stat().st_size / 1e6 for q in QUANTS}
    L = ["# GGUF model tahap 2 di llama.cpp: terjemahan\n", (__doc__ or "").split("\n\n", 2)[2].strip() + "\n"]
    L += [f"Model: `{export.name}`. Ukuran: " + ", ".join(f"{q} {mb:.0f} MB" for q, mb in sizes.items()) + ".\n"]
    L += ["| Arah | Sistem | Sama persis dengan PyTorch | chrF++ |", "|---|---|---:|---:|"]
    L += [f"| {t} | {s} | {n}/{HI - LO} | {c:.1f} |" for t, s, n, c in rows]
    report.write_text("\n".join(L) + "\n")
    print(f"ditulis: {report}", flush=True)


if __name__ == "__main__":
    main()
