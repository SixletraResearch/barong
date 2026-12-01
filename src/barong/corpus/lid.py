"""Identifikasi bahasa dengan GlotLID (Kargaran et al. 2023), model fastText v4.

Profil per dokumen: LID per baris (baris ≥ 30 karakter), lalu porsi karakter per label.
Baris pendek tidak ikut dihitung karena fastText tidak andal di sana.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "data" / "raw" / "glotlid" / "model.bin"
BALI_LABELS = {"ban_Latn", "und_Bali"}  # GlotLID v4 tidak punya ban_Bali; aksara Bali → und_Bali
KAWI_LABELS = {"kaw_Kawi"}  # tidak ada kaw_Latn; Kawi Latin terbaca ban_Latn → deteksi Kawi lewat heuristik text.py
MIN_LINE = 30


class GlotLID:
    def __init__(self, path: Path = MODEL):
        import fasttext

        fasttext.FastText.eprint = lambda *a, **k: None
        self.model = fasttext.load_model(str(path))
        self.labels = {lbl.replace("__label__", "") for lbl in self.model.get_labels()}

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        if not texts:
            return []
        labels, probs = self.model.predict([t.replace("\n", " ") for t in texts], k=1)
        return [(lbl[0].replace("__label__", ""), float(p[0])) for lbl, p in zip(labels, probs)]

    def profile(self, text: str, max_lines: int = 400) -> dict:
        lines = [ln for ln in text.split("\n") if len(ln) >= MIN_LINE][:max_lines]
        if not lines:
            lab, p = self.predict([text[:2000]])[0]
            return {"top": lab, "top_p": round(p, 3), "frac": {lab: 1.0}, "n_lines": 0}
        preds = self.predict(lines)
        chars: Counter = Counter()
        for ln, (lab, _) in zip(lines, preds):
            chars[lab] += len(ln)
        tot = sum(chars.values())
        frac = {k: round(v / tot, 3) for k, v in chars.most_common(5)}
        top = max(chars, key=chars.get)
        return {
            "top": top,
            "top_p": round(
                sum(p for (lab, p) in preds if lab == top) / max(1, sum(1 for lab, _ in preds if lab == top)), 3
            ),
            "frac": frac,
            "n_lines": len(lines),
        }


def bali_fraction(frac: dict[str, float]) -> float:
    return sum(v for k, v in frac.items() if k in BALI_LABELS)


def kawi_fraction(frac: dict[str, float]) -> float:
    return sum(v for k, v in frac.items() if k in KAWI_LABELS)
