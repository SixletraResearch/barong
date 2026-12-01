import pytest
import torch

from barong.model.core import BarongConfig, BarongLM


def tiny(**kw):
    base = dict(vocab_size=100, d_model=32, n_layers=4, n_heads=4, n_kv_heads=2, max_seq_len=64)
    return BarongConfig(**{**base, **kw})


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"n_kv_heads": 4},
        {"n_kv_heads": 1},
        {"activation": "geglu"},
        {"norm_position": "sandwich"},
        {"qk_norm": False},
        {"local_window": 8, "local_global_ratio": 3},
    ],
)
def test_forward_and_causality(kw):
    torch.manual_seed(0)
    m = BarongLM(tiny(**kw)).eval()
    x = torch.randint(0, 100, (2, 40))
    logits = m(x)
    assert logits.shape == (2, 40, 100)
    # kausal: mengubah token ke-30 tidak boleh mengubah logit posisi < 30
    x2 = x.clone()
    x2[:, 30] = (x2[:, 30] + 1) % 100
    assert torch.allclose(m(x2)[:, :30], logits[:, :30], atol=1e-5)


def test_local_window_limits_context():
    torch.manual_seed(0)
    m = BarongLM(tiny(n_layers=1, local_window=4, local_global_ratio=1, n_kv_heads=4)).eval()
    assert m.blocks[0].attn.local
    x = torch.randint(0, 100, (1, 20))
    x2 = x.clone()
    x2[:, 0] = (x2[:, 0] + 1) % 100  # token 0 berada di luar jendela posisi ≥ 4
    assert torch.allclose(m(x2)[:, 4:], m(x)[:, 4:], atol=1e-5)


def test_tied_embeddings_and_param_count():
    m = BarongLM(tiny())
    assert m.lm_head.weight is m.embed.weight
    assert m.num_params(non_embedding=False) - m.num_params() == 100 * 32


def test_loss_backward():
    m = BarongLM(tiny())
    x = torch.randint(0, 100, (2, 16))
    _, loss = m(x[:, :-1], x[:, 1:])
    loss.backward()
    assert torch.isfinite(loss) and m.embed.weight.grad is not None
