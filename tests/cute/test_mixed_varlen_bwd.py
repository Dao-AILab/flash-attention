import os

import pytest
import torch

from flash_attn.cute import flash_attn_varlen_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SM100 mixed-length packed backward",
)
@pytest.mark.parametrize(
    "slots,min_seqlen_k", [(64, 1), (259, 1), (32, 0), (64, None), (64, "device")]
)
@maybe_fake_tensor_mode(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1")
def test_mixed_varlen_backward_replay(slots, min_seqlen_k):
    from unittest.mock import patch
    import flash_attn.cute.interface as fa

    if min_seqlen_k:
        boundary = [
            1,
            127,
            128,
            129,
            191,
            192,
            193,
            255,
            256,
            257,
            319,
            320,
            321,
            383,
            384,
        ]
        mixed = boundary + _even_lengths(4096 - sum(boundary), slots - len(boundary))
        layouts = [mixed, _even_lengths(4096, slots), mixed[::-1]]
        expected_configs = (
            [False] if torch.cuda.get_device_capability() == (10, 0) else [True, False]
        )
        if min_seqlen_k == "device":
            # Reading a device hint on the host would also break graph capture.
            min_seqlen_k = torch.tensor(1, device="cuda", dtype=torch.int32)
            expected_configs = [False]
        else:
            # Deliberately violate the min_seqlen_k=1 hint on replay. The split
            # path must still match the default when an interior slot is empty.
            layouts.append([sum(mixed[:2]), 0, *mixed[2:]])
    else:
        # Empty slots make the average at most 128 even with only long documents.
        layouts = [[256] * 16, [0, 256] * 16, [128] * 32, [64, 192] * 16]
        expected_configs = [False]
    assert all(sum(lengths) == 4096 for lengths in layouts)
    torch.manual_seed(382)
    cu = _padded_cu_seqlens(layouts[0], slots)
    q, k, v, dout = [
        torch.randn(4096, 4, 128, device="cuda", dtype=torch.bfloat16) for _ in range(4)
    ]

    def step():
        inputs = [x.detach().requires_grad_() for x in (q, k, v)]
        out, _ = flash_attn_varlen_func(
            *inputs,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=384,
            max_seqlen_k=384,
            min_seqlen_k=min_seqlen_k,
            causal=True,
            deterministic=True,
        )
        return torch.autograd.grad(out, inputs, dout)

    with patch.object(fa.utils, "_mixed_varlen_bwd_enabled", return_value=False):
        step()
    with patch.object(fa.utils, "_mixed_varlen_bwd_enabled", return_value=True):
        with patch.object(
            fa, "select_bwd_config", wraps=fa.select_bwd_config
        ) as choose:
            step()
        assert [
            call.args[0].disable_2cta for call in choose.call_args_list
        ] == expected_configs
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


def _even_lengths(total, slots):
    length, remainder = divmod(total, slots)
    return [length + 1] * remainder + [length] * (slots - remainder)


def _padded_cu_seqlens(lengths, capacity):
    """cu_seqlens with `capacity` slots; unused trailing slots repeat the last offset."""
    cu = torch.zeros(capacity + 1, dtype=torch.int32)
    cu[1 : len(lengths) + 1] = torch.tensor(lengths).cumsum(0)
    cu[len(lengths) + 1 :] = cu[len(lengths)]
    return cu.cuda()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="SM100 fused medium-length backward",
)
@maybe_fake_tensor_mode(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1")
def test_mixed_varlen_fused_medium_isolation(monkeypatch):
    import flash_attn.cute.interface as fa

    monkeypatch.setenv("FLASH_ATTENTION_MIXED_VARLEN_BWD", "1")
    lengths = [1, 127, 128, 129, 191, 192, 193, 255, 256, 257, 319, 320, 321, 383, 384]
    lengths += _even_lengths(4096 - sum(lengths), 64 - len(lengths))
    cu = _padded_cu_seqlens(lengths, 64)
    torch.manual_seed(192)
    q, k, v, dout = [
        torch.randn(4096, 4, 128, device="cuda", dtype=torch.bfloat16) for _ in range(4)
    ]
    opts = dict(
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=384,
        max_seqlen_k=384,
        causal=True,
    )
    out, lse, *_ = fa._flash_attn_fwd(q, k, v, return_lse=True, **opts)
    opts.update(deterministic=True, min_seqlen_k=1)
    original = fa._bwd_mixed_medium
    calls = []

    def track(*args):
        calls.append(1)
        return original(*args)

    track.compile_cache = original.compile_cache
    monkeypatch.setattr(fa, "_bwd_mixed_medium", track)
    clean = fa._flash_attn_bwd(q, k, v, out, dout, lse, **opts)
    assert len(calls) == 1
    if is_fake_mode():
        fa._flash_attn_bwd(q, k, v, out, dout, lse, softmax_scale=0.125, **opts)
        assert len(calls) == 1
        return
    for doc in (3, 9, 14):
        start = sum(lengths[:doc])
        stop = start + lengths[doc]
        keep = torch.ones(4096, device="cuda", dtype=torch.bool)
        keep[start:stop] = False
        for tensor in (q, dout):
            saved = tensor[start:stop].clone()
            tensor[start:stop] = float("nan")
            actual = fa._flash_attn_bwd(q, k, v, out, dout, lse, **opts)
            tensor[start:stop] = saved
            for x, y in zip(actual, clean):
                assert torch.isfinite(x[keep]).all()
                assert torch.equal(x[keep].view(torch.int16), y[keep].view(torch.int16))
    assert len(calls) == 7
    fa._flash_attn_bwd(q, k, v, out, dout, lse, softmax_scale=0.125, **opts)
    assert len(calls) == 7
