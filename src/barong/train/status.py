"""Ringkasan kemajuan ablasi Fase 3: `scripts/ablasi.sh status`."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

from barong.train.ablate import BASE, DECIDED, LR_SWEEP, PLAN, SEEDS, TOKENS, merge_spec, spec_key
from barong.train.sizes import FINAL, SIZES, SMOKE


def _kind(name: str) -> str:
    """sweep (transfer LR), size (uji ukuran dan model final, DECISIONS §5/§15), atau full (rencana ablasi)."""
    if name.startswith("lr-transfer"):
        return "sweep"
    return "size" if name.startswith(("size__", "final__")) else "full"


def size_run_hours(size: str, avg_full_h: float) -> float:
    """Perkiraan jam satu run uji ukuran: 300M token / token-per-detik uji asap (+5% evaluasi berkala)."""
    recs = [r for r in json.loads(SMOKE.read_text())] if SMOKE.exists() else []
    tok_s = max((r["tok_s"] for r in recs if r["size"] == size and r.get("ok") and r["seq"] == 1024), default=0)
    if size == "25m" or not tok_s:
        return avg_full_h * {"25m": 1, "50m": 2, "100m": 3.9}[size]
    return TOKENS / tok_s / 3600 * 1.05


ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "runs"
PLANNED_SWEEP = len(LR_SWEEP["widths"]) * len(LR_SWEEP["lrs"]) * len(LR_SWEEP["params"])
# lama satu run sapuan relatif terhadap run penuh: token 1e8/3e8; lebar 256/384/512 rata-rata ≈1,03× FLOP lebar 384
SWEEP_FRAC = LR_SWEEP["tokens"] / TOKENS * 1.05


def planned_full_runs(decided_path: Path = DECIDED) -> int:
    """Jumlah run penuh baru menurut rencana, dengan aturan pakai-ulang yang sama seperti `ablate.run_one`
    (spesifikasi identik = satu run). Tahap yang belum diputuskan diasumsikan dimenangkan opsi standarnya."""
    decided = json.loads(decided_path.read_text()) if decided_path.exists() else {}
    base, tok_type, keys = dict(BASE), "bpe", set()
    for stage, standard, options in PLAN:
        for ov in options.values():
            keys.update(spec_key(merge_spec(base, ov, tok_type), s) for s in SEEDS)
        base = merge_spec(base, options[decided.get(stage, {}).get("winner", standard)], tok_type)
        if stage == "tokenizer-type":
            tok_type = base["tokenizer"].split("-")[0]
    return len(keys)


def remaining_hours(
    planned_full: int, full_done: int, sweep_done: int, avg_h: float, active: list[tuple[bool, float]]
) -> float:
    """Sisa jam antrean. `active`: (run sapuan?, sisa jam) untuk tiap run yang sedang berjalan."""
    act_sweep = sum(sw for sw, _ in active)
    full_left = max(0, planned_full - full_done - (len(active) - act_sweep))
    sweep_left = max(0, PLANNED_SWEEP - sweep_done - act_sweep)
    return sum(h for _, h in active) + full_left * avg_h + sweep_left * avg_h * SWEEP_FRAC


LOG = RUNS / "_ablate_plan.log"
_EXC = re.compile(r"^[\w.]*(Error|Exception)\b")


def running() -> bool:
    pat = r"^[^ ]*python[^ ]* -m barong[.]train[.](ablate|proxy|smoke|sizes)"
    return subprocess.run(["pgrep", "-f", pat], capture_output=True, check=False).returncode == 0


def last_error() -> str | None:
    """Pengecualian pertama (akar masalah) setelah baris kemajuan terakhir di log antrean, kalau ada."""
    if not LOG.exists():
        return None
    tail = LOG.read_text(errors="replace").splitlines()[-200:]
    progress = [i for i, line in enumerate(tail) if line.startswith("{")]
    errs = [line for line in tail[(progress[-1] + 1 if progress else 0) :] if _EXC.match(line)]
    return errs[0][:160] if errs else None


def main() -> None:
    results = sorted(RUNS.glob("*__*__s*/result.json"))
    done_new = [p for p in results if "reused_from" not in json.loads(p.read_text())]
    hours = [json.loads(p.read_text())["train_hours"] for p in done_new]
    err = None if running() else last_error()
    state = "BERJALAN" if running() else ("BERHENTI KARENA ERROR" if err else "BERHENTI")
    print(f"Status antrean : {state}")
    if err:
        print(f"Error          : {err}  (lengkapnya: scripts/ablasi.sh log)")
    planned_full = planned_full_runs()
    print(
        f"Run selesai    : {len(done_new)} baru (+{len(results) - len(done_new)} dipakai ulang) dari "
        f"±{planned_full + PLANNED_SWEEP} run baru ({planned_full} penuh + {PLANNED_SWEEP} sapuan LR)"
    )
    kinds = [_kind(p.parent.name) for p in done_new]
    full_done, sweep_done = kinds.count("full"), kinds.count("sweep")
    full_h = [h for k, h in zip(kinds, hours) if k == "full"]
    avg = sum(full_h) / len(full_h) if full_h else 1.7
    active_runs: list[tuple[bool, float]] = []
    size_active_h = 0.0
    for d in RUNS.glob("*__*__s*"):
        if not (d / "meta.json").exists() or (d / "result.json").exists():
            continue
        is_sweep, is_size = _kind(d.name) == "sweep", _kind(d.name) == "size"
        meta = json.loads((d / "meta.json").read_text())
        lines = (d / "log.jsonl").read_text().strip().splitlines() if (d / "log.jsonl").exists() else []
        recs = [json.loads(line) for line in lines]
        last = next((r for r in reversed(recs) if "tok_s" in r), None)  # baris eval_bpb tidak punya tok_s
        evals = [r for r in recs if "eval_bpb" in r]
        ck = " (ada checkpoint)" if (d / "ckpt.pt").exists() else ""
        if last:
            frac = last["step"] / meta["steps"]
            eta = (meta["steps"] - last["step"]) * meta["tokens_per_step"] / max(1, last["tok_s"]) / 60
            if is_size:
                size_active_h += eta / 60
            else:
                active_runs.append((is_sweep, eta / 60))
            print(
                f"Run aktif      : {d.name}  langkah {last['step']}/{meta['steps']} ({frac:.0%}), loss {last['loss']}, "
                f"{last['tok_s']:,} token/s, sisa ±{eta:.0f} menit{ck}"
            )
            if evals:
                e = evals[-1]["eval_bpb"]
                print(
                    f"  held-out     : langkah {evals[-1]['step']}: " + ", ".join(f"{k} {v:.4f}" for k, v in e.items())
                )
        else:
            if is_size:
                size_active_h += size_run_hours(d.name.split("__")[1], avg)
            else:
                active_runs.append((is_sweep, avg * (SWEEP_FRAC if is_sweep else 1)))
            print(f"Run aktif      : {d.name}  (baru mulai){ck}")
    eta = remaining_hours(planned_full, full_done, sweep_done, avg, active_runs)
    if full_done >= planned_full and sweep_done >= PLANNED_SWEEP:  # ablasi selesai → uji ukuran (DECISIONS §5)
        size_done = {p.parent.name for p, k in zip(done_new, kinds) if k == "size"}
        size_done |= {p.parent.name for p in results if _kind(p.parent.name) == "size"}
        names = [f"size__{k}__s{s}" for s in SEEDS for k in SIZES]
        if all(n in size_done for n in names):  # uji ukuran selesai → model final (sizes --final)
            names = [f"final__{FINAL['size']}__s{s}" for s in SEEDS]
        todo = [n for n in names if n not in size_done]
        active = {d.name for d in RUNS.glob("*__*__s*") if (d / "meta.json").exists()} - size_done
        eta += size_active_h + sum(size_run_hours(n.split("__")[1], avg) for n in todo if n not in active)
        label = "Model final" if names[0].startswith("final__") else "Uji ukuran"
        print(f"{label:<15}: {len(names) - len(todo)}/{len(names)} run selesai (reports/sizes.md)")
    end = time.localtime(time.time() + eta * 3600)
    day = ("Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu")[end.tm_wday]
    print(
        f"Perkiraan sisa : ±{eta:.0f} jam (±{eta / 24:.1f} hari), selesai ±{day} {time.strftime('%d/%m %H:%M', end)}"
    )
    dec = RUNS / "_decisions.json"
    if dec.exists():
        print("Keputusan      :")
        for stage, v in json.loads(dec.read_text()).items():
            print(f"  - {stage}: {v['winner']} ({v['reason']})")
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    print(f"GPU            : {gpu or '-'}   ({time.strftime('%Y-%m-%d %H:%M')})")
    print("Laporan        : reports/ablations.md")


if __name__ == "__main__":
    main()
