import os

import pytest
import torch

from flash_attn.cute import flash_attn_varlen_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SM100 mixed-length packed backward",
)
@pytest.mark.parametrize("slots", [64, 259])
@maybe_fake_tensor_mode(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1")
def test_mixed_varlen_backward_replay(slots):
    from unittest.mock import patch
    import flash_attn.cute.interface as fa

    # Same storage, different ownership on every replay. Exercise both empty queues.
    layouts = [
        [0, 1, 127, 128, 129, 255, 256, 257, 383] + [128] * 20,
        [128] * 32,
        [0, 256] * 16,
    ]
    assert all(sum(lengths) == 4096 for lengths in layouts)
    torch.manual_seed(382)
    cu = _padded_cu_seqlens(layouts[0], slots)
    q, k, v, dout = [
        torch.randn(4096, 4, 128, device="cuda", dtype=torch.bfloat16) for _ in range(4)
    ]

    def step():
        inputs = [x.detach().requires_grad_() for x in (q, k, v)]
        out, _ = flash_attn_varlen_func(
            *inputs, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=384,
            max_seqlen_k=384, causal=True, deterministic=True,
        )
        return torch.autograd.grad(out, inputs, dout)

    with patch.object(fa.utils, "_mixed_varlen_bwd_enabled", return_value=False):
        step()
    with patch.object(fa.utils, "_mixed_varlen_bwd_enabled", return_value=True):
        with patch.object(fa, "select_bwd_config", wraps=fa.select_bwd_config) as choose:
            step()
        assert [call.args[0].disable_2cta for call in choose.call_args_list] == [True, False]
        if is_fake_mode():
            return
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = step()
    for lengths in layouts + layouts[:1]:
        cu.copy_(_padded_cu_seqlens(lengths, slots))
        for grad in actual:
            grad.fill_(float("nan"))
        graph.replay()
        with patch.object(fa.utils, "_mixed_varlen_bwd_enabled", return_value=False):
            expected = step()
        for x, y in zip(actual, expected):
            assert torch.isfinite(x).all()
            assert torch.equal(x.view(torch.int16), y.view(torch.int16))


def _padded_cu_seqlens(lengths, capacity):
    """cu_seqlens with `capacity` slots; unused trailing slots repeat the last offset."""
    cu = torch.zeros(capacity + 1, dtype=torch.int32)
    cu[1 : len(lengths) + 1] = torch.tensor(lengths).cumsum(0)
    cu[len(lengths) + 1 :] = cu[len(lengths)]
    return cu.cuda()
