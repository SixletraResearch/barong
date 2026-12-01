from barong.train.ablate import decide
from barong.train.proxy import wsd_lr


def _r(lat, aks):
    return {"bpb": {"ban_latin": lat, "ban_aksara": aks, "ind": 1.0}}


def test_decide_requires_gap_beyond_two_sigma():
    std = [_r(1.00, 0.50), _r(1.01, 0.51)]
    close = [_r(0.995, 0.50), _r(1.005, 0.51)]  # selisih 0,005 < 2σ
    far = [_r(0.90, 0.45), _r(0.905, 0.455)]
    assert decide("x", "a", {"a": std, "b": close})[0] == "a"
    assert decide("x", "a", {"a": std, "b": far})[0] == "b"


def test_wsd_and_cosine_shapes():
    total = 100
    assert wsd_lr(0, total, 1.0, 0.1, 0.2) < wsd_lr(10, total, 1.0, 0.1, 0.2) == 1.0
    assert wsd_lr(50, total, 1.0, 0.1, 0.2) == 1.0 and wsd_lr(99, total, 1.0, 0.1, 0.2) < 0.1
    assert abs(wsd_lr(99, total, 1.0, 0.1, 0.2, "cosine") - 0.1) < 0.01


def test_merge_spec_keeps_old_keys_and_composes_data():
    from barong.train.ablate import BASE, merge_spec, spec_key

    old = {**BASE, "tokenizer": "bpe-32k"}  # bentuk spec run lama (tanpa data/lr/tokens)
    assert merge_spec(BASE, {"tokenizer": "bpe-32k"}, "bpe") == old
    assert spec_key(merge_spec(BASE, {}, "bpe"), 1) == spec_key(old, 1)
    s1 = merge_spec(BASE, {"data_add": "ctl"}, "bpe")
    s2 = merge_spec(s1, {"data_add": "nokawi"}, "bpe")
    assert s2["data"] == ["ctl", "nokawi"]
    assert merge_spec(BASE, {"tokenizer": "@type-16k"}, "unigram")["tokenizer"] == "unigram-16k"
    assert spec_key({**old, "tokens": 1e8}, 1) != spec_key(old, 1)


def test_plan_configs_valid_for_every_winner_path():
    """Setiap opsi config harus valid untuk setiap kemungkinan pemenang tahap sebelumnya, termasuk sapuan LR
    (regresi 2026-11-27: kandidat bentuk 5/7 head bentrok dengan pemenang GQA 6:3)."""
    import itertools

    from barong.model.core import BarongConfig
    from barong.train.ablate import BASE, LR_SWEEP, PLAN, merge_spec, sweep_config

    stages = [list(opts.values()) for _, _, opts in PLAN if any("config" in ov for ov in opts.values())]
    for path in itertools.product(*stages):
        base = dict(BASE)
        for ov in path:
            base = merge_spec(base, ov, "bpe")
            cfg = BarongConfig(vocab_size=100, **base["config"])
            assert cfg.n_heads * cfg.head_dim == cfg.d_model
        for w in LR_SWEEP["widths"]:
            BarongConfig(vocab_size=100, **sweep_config(base["config"], w))


def test_shape_keeps_gqa_ratio():
    from barong.train.ablate import kv_heads_for

    gqa, mha, mqa = {"n_kv_heads": 3}, {"n_kv_heads": 6}, {"n_kv_heads": 1}
    assert [kv_heads_for(gqa, h) for h in (4, 6, 8)] == [2, 3, 4]
    assert [kv_heads_for(mha, h) for h in (4, 8)] == [4, 8]
    assert [kv_heads_for(mqa, h) for h in (4, 8)] == [1, 1]
    import pytest

    with pytest.raises(ValueError):
        kv_heads_for(gqa, 5)


def test_control_tokens_and_variant_parse():
    import pytest

    from barong.train.variants import control_tokens, parse

    assert control_tokens({}, "ind") == ["<id>"]
    lat = {"tags": {"n_bali": 0, "n_latin": 100, "register": "alus", "kawi": False}}
    aks = {"tags": {"n_bali": 90, "n_latin": 10, "register": "n/a (aksara)", "kawi": True}}
    assert control_tokens(lat, "ban") == ["<latin>", "<alus>"]
    assert control_tokens(aks, "ban") == ["<aksara>", "<kawi>"]
    assert parse("ctl+nokawi") == {"ctl", "nokawi"} and parse("base") == set()
    with pytest.raises(ValueError):
        parse("bali50+bali25")


def test_bpb_prefix_not_scored():
    import torch

    from barong.model.core import BarongConfig, BarongLM
    from barong.train.data import evaluate_bpb

    torch.manual_seed(0)
    m = BarongLM(BarongConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=32))
    ids = torch.randint(3, 50, (20,), dtype=torch.int32)
    plain = evaluate_bpb(m, [(ids, 100)], 32, torch.device("cpu"))
    pref = evaluate_bpb(
        m, [(torch.cat([torch.tensor([7, 8], dtype=torch.int32), ids]), 100, 2)], 32, torch.device("cpu")
    )
    assert plain > 0 and pref > 0 and abs(plain - pref) / plain < 0.5  # sama-sama 20 token dinilai


def test_insert_after_eos():
    import numpy as np

    from barong.train.variants import insert_after_eos

    out = insert_after_eos(np.array([5, 6, 2, 7, 2], dtype=np.uint16), 9)
    assert out.tolist() == [5, 6, 2, 9, 7, 2, 9] and out.dtype == np.uint16


def test_planned_full_runs_matches_reuse_rule(tmp_path):
    from barong.train.status import planned_full_runs

    # Tanpa keputusan, opsi standar dianggap menang. Tahap kv-heads/activation/norm/attention/shape menulis field
    # config secara eksplisit, jadi spesifikasi run standarnya tidak identik dengan baseline dan dijalankan ulang:
    # 54 run penuh, bukan 44 (sumber perkiraan sisa yang macet di ±14 jam pada 2026-11-28).
    assert planned_full_runs(tmp_path / "belum-ada.json") == 54


def test_remaining_hours_reaches_zero_monotonically():
    import itertools

    import pytest

    from barong.train.status import PLANNED_SWEEP, SWEEP_FRAC, remaining_hours

    seq = [remaining_hours(54, f, 0, 1.6, []) for f in range(55)]
    seq += [remaining_hours(54, 54, s, 1.6, []) for s in range(1, PLANNED_SWEEP + 1)]
    assert all(a > b for a, b in itertools.pairwise(seq)) and seq[-1] == 0
    # run aktif dihitung dengan sisa jamnya, bukan sebagai satu run penuh
    assert remaining_hours(54, 53, 0, 1.6, [(False, 0.25)]) == pytest.approx(0.25 + PLANNED_SWEEP * 1.6 * SWEEP_FRAC)


def _sweep(opt: dict[int, float]) -> dict[int, dict[float, float]]:
    """Skor sintetis: minimum di LR `opt[w]` untuk tiap lebar."""
    import math

    lrs = [1e-3, 2e-3, 4e-3, 8e-3]
    return {w: {lr: 1.0 + abs(math.log2(lr / o)) / 100 for lr in lrs} for w, o in opt.items()}


def test_decide_transfer_rules():
    from barong.train.sizes import decide_transfer

    sp_shift = _sweep({256: 2e-3, 384: 1e-3, 512: 1e-3})
    r = decide_transfer({"sp": sp_shift, "mup": _sweep({256: 2e-3, 384: 2e-3, 512: 2e-3})})
    assert r["param"] == "mup" and set(r["lr"].values()) == {2e-3}
    r = decide_transfer({"sp": sp_shift, "mup": _sweep({256: 2e-3, 384: 4e-3, 512: 2e-3})})
    # SP: optimum lebar terukur dipakai langsung, 768 diskalakan ∝ 1/lebar dari lebar 512
    assert r["param"] == "sp" and r["lr"]["25m"] == 1e-3 and r["lr"]["50m"] == 1e-3
    assert abs(r["lr"]["100m"] - 1e-3 * 512 / 768) < 1e-12


def test_decide_size_prefers_smaller_within_noise():
    from barong.train.sizes import decide_size

    def rs(*scores):  # skor = rata-rata bpb Latin dan aksara
        return [{"bpb": {"ban_latin": s, "ban_aksara": s}} for s in scores]

    assert decide_size({"25m": rs(1.06, 1.062), "50m": rs(1.03, 1.031), "100m": rs(1.029, 1.032)})[0] == "50m"
    assert decide_size({"25m": rs(1.06, 1.062), "50m": rs(1.05, 1.051), "100m": rs(1.02, 1.021)})[0] == "100m"


def test_size_spec_25m_sp_reuses_ablation_winner(tmp_path, monkeypatch):
    import barong.train.sizes as sz
    from barong.train.ablate import LR, merge_spec, spec_key

    winner = merge_spec(
        {"tokenizer": "unigram-32k", "bali_ratio": 0.7, "schedule": "wsd", "config": {}},
        {"config": {"n_kv_heads": 3, "d_model": 384, "n_layers": 8, "n_heads": 6}},
        "unigram",
    )
    monkeypatch.setattr(sz, "winner_spec", lambda: winner)
    sp = {"param": "sp", "lr": dict.fromkeys(sz.SIZES, LR)}
    assert spec_key(sz.size_spec("25m", sp), 1) == spec_key(winner, 1)  # run 25M ablasi dipakai ulang
    assert sz.size_spec("100m", sp)["config"]["n_kv_heads"] == 6
    mup = {"param": "mup", "lr": dict.fromkeys(sz.SIZES, 4e-3)}
    s = sz.size_spec("50m", mup, ("ctl",))
    assert s["config"]["mup_base_width"] == 256 and s["lr"] == 4e-3 and s["data"] == ["ctl"]


def test_drop_templates_keeps_first_copy_per_source():
    from barong.train.variants import drop_templates, template_lines

    tpl = "Apa ane kenehang Nyama unduk Baline ane jani?"
    docs = [("basaibu", f"Isi unik nomor {i} ane dawa pisan.\n{tpl}") for i in range(12)]
    docs += [("banwiki", f"{tpl}\nArtikel banwiki {i} sane dawa pisan.") for i in range(3)]
    t = template_lines(docs, min_docs=10)
    assert t["basaibu"] == {tpl} and t["banwiki"] == set()  # dihitung per sumber
    seen: set = set()
    out = [drop_templates(s, x, t, seen) for s, x in docs]
    assert out[0][0].endswith(tpl) and out[0][1] == 0  # salinan pertama disimpan
    assert all(tpl not in x for x, _ in out[1:12]) and out[1][1] == len(tpl.encode()) + 1
    assert all(tpl in x for x, _ in out[12:])  # sumber lain tidak tersentuh
    assert out[5][0] == "Isi unik nomor 5 ane dawa pisan."


def test_finetune_encode_masks_prompt_and_shifts_labels():
    from pathlib import Path

    import pytest
    from tokenizers import Tokenizer

    from barong.train.finetune import BOS, EOS, NL, batches, encode

    tf = Path(__file__).resolve().parents[1] / "data" / "tokenizers" / "unigram-32k" / "tokenizer.json"
    if not tf.exists():
        pytest.skip("tokenizer belum dibangun")
    tok = Tokenizer.from_file(str(tf))
    ids, labels = encode(tok, "ban2id", "Tiang mulih", "Saya pulang")
    p = ids.index(NL) + 2  # <s> <latin> sumber \n <id> | target
    assert ids[:2] == [BOS, tok.token_to_id("<latin>")] and ids[p - 1] == tok.token_to_id("<id>")
    assert labels[:p] == [-100] * p and labels[p:] == ids[p:] and ids[-1] == EOS
    prompt, none = encode(tok, "aks2lat", "ᬩᬮᬶ", None)
    assert none == [] and prompt[-1] == tok.token_to_id("<latin>") and prompt[1] == tok.token_to_id("<aksara>")
    ((_x, y),) = list(batches([(ids, labels)], 4, None))
    # posisi t memprediksi token t+1: target pertama diprediksi dari token kontrol target
    assert y[0, p - 1] == ids[p] and (y[0, : p - 1] == -100).all() and y[0, len(ids) - 2] == EOS


def test_concat_pairs_uses_each_pair_once_in_groups_of_two_to_k():
    import random

    from barong.train.finetune import concat_pairs

    pairs = [(f"b{i}.", f"i{i}.") for i in range(101)]
    out = concat_pairs(pairs, 4, random.Random(0))
    used = [w for b, _ in out for w in b.split()]
    assert all(2 <= len(b.split()) <= 4 for b, _ in out)
    assert len(used) == len(set(used)) >= 99  # tiap pasangan paling banyak sekali; sisa tunggal di akhir dibuang
    for b, i in out:  # sisi Bali dan Indonesia digabung dalam urutan yang sama
        assert [w[1:] for w in b.split()] == [w[1:] for w in i.split()]


def test_backtranslation_filter_reasons():
    from barong.train.backtranslate import keep

    src = "Tiang lunga ka peken ring Badung sareng bapan tiange semeng puniki."
    assert keep(src, "Saya pergi ke pasar di Badung bersama ayah saya pagi ini.", True, set()) == ""
    assert keep(src, "Saya pergi ke pasar di Badung bersama ayah saya pagi ini.", False, set()) == "tanpa </s>"
    assert keep(src, "Saya pergi.", True, set()) == "rasio panjang"
    assert keep(src, "Saya pergi ke pasar ke pasar ke pasar di Badung.", True, set()) == "3-gram berulang"
    assert keep(src, src, True, set()) == "sama dengan sumber"
    locked = {("saya", "pergi", "ke", "pasar", "di", "badung", "bersama", "ayah")}
    assert keep(src, "Saya pergi ke pasar di Badung bersama ayah saya pagi ini.", True, locked) == "8-gram terkunci"
