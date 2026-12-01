import pytest

from barong.phase0 import baselines as b


@pytest.mark.parametrize("name", list(b.MODELS))
def test_meta_params_match_analytic(name):
    cfg = b.load_config(b.MODELS[name][0])
    spec = b.spec_from_config(name, cfg)
    meta, tied = b.meta_params(cfg)
    assert meta["total"] == b.analytic_params(spec)["total"]
    assert tied == spec.tied


def test_evidence_lines_found():
    ev = b.gather_evidence()
    must_be_absent = {"q_no_sandwich", "q_no_embscale"}
    for key, *_ in b.EVIDENCE:
        assert (ev[key] == "TIDAK DITEMUKAN") == (key in must_be_absent), key


def test_mean_attended():
    assert b.mean_attended(4, None) == 2.5
    assert b.mean_attended(10, 2) == (3 + 8 * 2) / 10
