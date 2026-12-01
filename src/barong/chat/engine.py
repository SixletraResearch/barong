"""Mesin obrolan Barong untuk TUI: daftar model di `exports/` dan generasi per mode.

Barong belum model chat: data instruksi berbahasa Bali tulisan manusia belum ada (DECISIONS §6 tahap 3). Jadi tiap
giliran berdiri sendiri, dan yang dikerjakan bergantung pada mode:

    lanjut          model dasar melanjutkan teks (diawali token kontrol <latin>/<aksara>/<id> bila model dilatih
                    dengannya; aksara memakai constrained decoding, DECISIONS §14)
    ban2id, id2ban  terjemahan oleh model tahap 2 (format fine-tuning, greedy, no_repeat_ngram 4, berhenti di baris baru)
    aksara, latin   transliterasi dengan konverter aturan + leksikon kamus (lebih akurat daripada model, DECISIONS §15)
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
EXPORTS = ROOT / "exports"
BOS, EOS, NL = 1, 2, 20

MODES = {
    "lanjut": "Lanjutkan teks (model dasar)",
    "ban2id": "Terjemah Bali → Indonesia (model tahap 2)",
    "id2ban": "Terjemah Indonesia → Bali (model tahap 2)",
    "aksara": "Latin → aksara Bali (konverter aturan, tanpa model)",
    "latin": "Aksara Bali → Latin (konverter aturan, tanpa model)",
}
NEEDS = {"lanjut": "dasar", "ban2id": "tahap 2", "id2ban": "tahap 2"}
SCRIPTS = ("latin", "aksara", "id")
NOTES = {
    "barong-uji-50m-p4a-s2": "dikunci · terjemahan (putaran 4)",
    "barong-uji-50m-final": "dikunci · model dasar final",
    "barong-uji-50m-p4a-s1": "putaran 4, seed 1",
    "barong-uji-50m-p4-s1": "putaran 4, checkpoint epoch 2, seed 1",
    "barong-uji-50m-p4-s2": "putaran 4, checkpoint epoch 2, seed 2",
    "barong-uji-50m-p3-s2": "putaran 3, seed 2 (dikunci sebelum putaran 4)",
    "barong-uji-25m": "uji ukuran, tanpa token kontrol",
    "barong-uji-50m": "uji ukuran, tanpa token kontrol",
    "barong-uji-100m": "uji ukuran, menghafal data Bali",
    "barong-uji-50m-p3-s1": "putaran 3, seed 1",
    "barong-uji-50m-p2-s1": "putaran 2, seed 1",
    "barong-uji-50m-p2-s2": "putaran 2, seed 2",
    "barong-uji-50m-tahap2": "putaran 1",
}


@dataclass
class ModelInfo:
    name: str
    path: Path
    run: str
    params: int
    kind: str  # "dasar" | "tahap 2"
    ctl: bool
    size_mb: float
    note: str = ""

    @property
    def params_label(self) -> str:
        return f"{self.params / 1e6:.1f}M"

    @property
    def locked(self) -> bool:
        return self.note.startswith("dikunci")


def count_params(st: Path) -> int:
    """Jumlah parameter dari header safetensors (embedding diikat: lm_head tidak disimpan terpisah)."""
    from safetensors import safe_open

    with safe_open(str(st), "pt") as f:
        keys = [k for k in f.keys() if not (k.startswith("lm_head") and "embed.weight" in f.keys())]  # noqa: SIM118
        return sum(math.prod(f.get_slice(k).get_shape()) for k in keys)


def list_models(root: Path = EXPORTS) -> list[ModelInfo]:
    """Model transformers di `exports/` (folder dengan config.json + barong_run.json): dikunci dulu, lalu ukuran."""
    out = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        st, run = d / "model.safetensors", d / "barong_run.json"
        if not (st.exists() and run.exists() and (d / "config.json").exists()):
            continue
        meta = json.loads(run.read_text())
        name = meta.get("run", d.name)
        out.append(
            ModelInfo(
                name=d.name,
                path=d,
                run=name,
                params=count_params(st),
                kind="tahap 2" if name.startswith("ft__") else "dasar",
                ctl=bool(meta.get("ctl")),
                size_mb=st.stat().st_size / 1e6,
                note=NOTES.get(d.name, ""),
            )
        )
    return sorted(out, key=lambda m: (not m.locked, m.kind != "tahap 2", m.params, m.name))


@dataclass
class GenConfig:
    temperature: float = 0.8
    top_p: float = 0.9
    repetition_penalty: float = 1.15
    max_new_tokens: int = 128
    script: str = "latin"  # token kontrol untuk mode lanjut
    constrain: bool = True  # constrained decoding aksara (mode lanjut, skrip aksara)
    seed: int | None = None
    extra: dict = field(default_factory=dict)


def resolve_device(name: str) -> torch.device:
    """`auto` (CUDA kalau ada, kalau tidak CPU), `cpu`, `cuda`/`cuda:N`, atau `gpu`/`gpu:N` (alias cuda). Nilai lain
    atau GPU yang tidak tersedia → ValueError berpesan jelas, bukan RuntimeError dari PyTorch."""
    name = name.strip().lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "gpu" or name.startswith("gpu:"):
        name = "cuda" + name[3:]
    try:
        dev = torch.device(name)
    except RuntimeError:
        raise ValueError(f"perangkat '{name}' tidak dikenal; pakai auto, cpu, cuda, atau gpu") from None
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA tidak tersedia (driver/PyTorch CUDA); pakai --device cpu atau auto")
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise ValueError(f"GPU {dev.index} tidak ada; tersedia {torch.cuda.device_count()} GPU")
    elif dev.type != "cpu":
        raise ValueError(f"perangkat '{name}' tidak didukung; pakai auto, cpu, cuda, atau gpu")
    return dev


class Engine:
    """Satu model termuat pada satu waktu; generasi bisa dibatalkan dari thread lain lewat `cancel()`."""

    def __init__(self, device: str = "auto"):
        self.device = resolve_device(device)
        self.info: ModelInfo | None = None
        self.model = None
        self.tok = None  # transformers (decode, AksaraLogitsProcessor)
        self.raw = None  # tokenizers.Tokenizer (format fine-tuning, finetune.encode)
        self._stop = threading.Event()
        self._lexicon: dict[str, str] | None = None

    def load(self, info: ModelInfo) -> None:
        from tokenizers import Tokenizer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.model = AutoModelForCausalLM.from_pretrained(info.path, trust_remote_code=True).to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(info.path, trust_remote_code=True)
        self.raw = Tokenizer.from_file(str(info.path / "tokenizer.json"))
        self.info = info

    def cancel(self) -> None:
        self._stop.set()

    def check(self, mode: str) -> str:
        """'' bila mode bisa dijalankan dengan model termuat, selain itu peringatan."""
        if mode in ("aksara", "latin"):
            return ""
        if self.model is None or self.info is None:
            return "Belum ada model termuat. Ketik /models untuk memilih."
        need = NEEDS[mode]
        if self.info.kind != need:
            return f"Mode {mode} butuh model {need}; model termuat ({self.info.name}) adalah model {self.info.kind}."
        return ""

    def transliterate(self, mode: str, text: str) -> str:
        from barong.aksara.latin2bali import latin_to_bali_lex, load_lexicon
        from barong.aksara.translit import to_latin

        if mode == "latin":
            return to_latin(text)
        if self._lexicon is None:  # entri kamus kadang diakhiri carik ᭟; di tengah kalimat itu salah
            self._lexicon = {k: v.rstrip("᭟᭞") for k, v in load_lexicon().items()}
        return latin_to_bali_lex(text, self._lexicon)[0]

    @torch.no_grad()
    def respond(self, mode: str, text: str, cfg: GenConfig, on_text: Callable[[str], None] | None = None) -> str:
        if mode in ("aksara", "latin"):
            out = self.transliterate(mode, text)
            if on_text:
                on_text(out)
            return out
        if warn := self.check(mode):
            raise RuntimeError(warn)
        from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
        from transformers.generation.streamers import BaseStreamer

        from barong.train.finetune import encode

        engine = self

        class Stream(BaseStreamer):
            def __init__(self) -> None:
                self.ids: list[int] = []
                self.prompt_seen = False

            def put(self, value) -> None:
                if not self.prompt_seen:  # panggilan pertama berisi prompt
                    self.prompt_seen = True
                    return
                self.ids += value.flatten().tolist()
                t = engine.decode(self.ids, mode)
                if on_text and not t.endswith("�"):  # tunggu byte UTF-8 aksara lengkap
                    on_text(t)

            def end(self) -> None:
                pass

        class Cancel(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw) -> torch.BoolTensor:
                stop = engine._stop.is_set()
                return torch.full((input_ids.shape[0],), stop, dtype=torch.bool, device=input_ids.device)

        self._stop.clear()
        if cfg.seed is not None:
            torch.manual_seed(cfg.seed)
        kw: dict = {"streamer": Stream(), "stopping_criteria": StoppingCriteriaList([Cancel()]), "pad_token_id": 0}
        if mode in ("ban2id", "id2ban"):
            ids, _ = encode(self.raw, mode, text, None)
            kw |= {"do_sample": False, "no_repeat_ngram_size": 4, "eos_token_id": [EOS, NL]}
            kw["max_new_tokens"] = min(cfg.max_new_tokens * 2, 2 * len(ids) + 20)
        else:
            ctl = [self.raw.token_to_id(f"<{cfg.script}>")] if self.info.ctl else []
            ids = [BOS, *ctl, *self.raw.encode(text, add_special_tokens=False).ids]
            kw |= {
                "do_sample": cfg.temperature > 0,
                "temperature": cfg.temperature if cfg.temperature > 0 else None,
                "top_p": cfg.top_p if cfg.temperature > 0 else None,
                "repetition_penalty": cfg.repetition_penalty,
                "eos_token_id": EOS,
                "max_new_tokens": cfg.max_new_tokens,
            }
            if cfg.script == "aksara" and cfg.constrain:
                from barong.aksara.constrain import AksaraLogitsProcessor

                kw["logits_processor"] = LogitsProcessorList(
                    [AksaraLogitsProcessor(self.tok, self.model.config.vocab_size)]
                )
        x = torch.tensor([ids], device=self.device)
        out = self.model.generate(x, attention_mask=torch.ones_like(x), **kw)
        return self.decode(out[0, len(ids) :].tolist(), mode)

    def decode(self, ids: list[int], mode: str) -> str:
        ids = [i for i in ids if i not in (EOS, 0)]
        t = self.raw.decode(ids)
        return t.strip().split("\n")[0].strip() if mode in ("ban2id", "id2ban") else t
