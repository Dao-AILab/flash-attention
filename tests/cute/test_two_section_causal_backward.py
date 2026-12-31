# Copyright (c) 2026, Tri Dao.

import math

import pytest
import torch

from flash_attn.cute.interface import (
    _adjacent_section_batch,
    _flash_attn_bwd,
    _flash_attn_bwd_two_section_causal,
    _flash_attn_fwd,
)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] not in (10, 11),
    reason="two-section causal backward requires SM100 or SM110",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize(
    "q_length,prefix1,prefix2,heads",
    [(1024, 1024, 2048, 20), (128, 256, 256, 2), (512, 256, 512, 2)],
)
def test_two_section_causal_backward_matches_independent_sections(
    dtype, deterministic, q_length, prefix1, prefix2, heads
):
    torch.manual_seed(20260722)
    head_dim = 128
    scale = 1.0 / math.sqrt(head_dim)
    device = torch.device("cuda")

    q = torch.randn(2, q_length, heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(1, prefix2, heads, head_dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    seqused_k = torch.tensor([prefix1, prefix2], device=device, dtype=torch.int32)
    out, lse, *_ = _flash_attn_fwd(
        q,
        k.expand(2, -1, -1, -1),
        v.expand(2, -1, -1, -1),
        causal=True,
        seqused_k=seqused_k,
        softmax_scale=scale,
        return_lse=True,
    )
    dout = torch.randn_like(out)

    def run_two_section():
        return _flash_attn_bwd_two_section_causal(
            q[:1],
            q[1:],
            k,
            v,
            out[:1],
            out[1:],
            dout[:1],
            dout[1:],
            lse[:1],
            lse[1:],
            prefix1,
            prefix2,
            softmax_scale=scale,
            deterministic=deterministic,
        )

    dq1, dq2, dk, dv = run_two_section()
    if deterministic:
        for first, replay in zip((dq1, dq2, dk, dv), run_two_section()):
            torch.testing.assert_close(first, replay, atol=0, rtol=0)

    ref_dq1, ref_dk1, ref_dv1 = _flash_attn_bwd(
        q[:1],
        k[:, :prefix1],
        v[:, :prefix1],
        out[:1],
        dout[:1],
        lse[:1],
        causal=True,
        softmax_scale=scale,
        deterministic=deterministic,
    )
    ref_dq2, ref_dk2, ref_dv2 = _flash_attn_bwd(
        q[1:],
        k,
        v,
        out[1:],
        dout[1:],
        lse[1:],
        causal=True,
        softmax_scale=scale,
        deterministic=deterministic,
    )
    ref_dk = ref_dk2.clone()
    ref_dv = ref_dv2.clone()
    ref_dk[:, :prefix1].add_(ref_dk1)
    ref_dv[:, :prefix1].add_(ref_dv1)

    for actual, expected in (
        (dq1, ref_dq1),
        (dq2, ref_dq2),
        (dk, ref_dk),
        (dv, ref_dv),
    ):
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    if heads == 2:
        # Independent math-SDPA reference, including empty causal query rows.
        q_ref = q.detach().float().requires_grad_()
        k_ref = k.detach().float().requires_grad_()
        v_ref = v.detach().float().requires_grad_()
        from torch.nn.attention import SDPBackend, sdpa_kernel

        for section, prefix in enumerate((prefix1, prefix2)):
            visible = torch.arange(prefix, device=device)[None, :] <= (
                torch.arange(q_length, device=device)[:, None] + prefix - q_length
            )
            with sdpa_kernel(SDPBackend.MATH):
                out_ref = torch.nn.functional.scaled_dot_product_attention(
                    q_ref[section : section + 1].transpose(1, 2),
                    k_ref[:, :prefix].transpose(1, 2),
                    v_ref[:, :prefix].transpose(1, 2),
                    attn_mask=visible,
                    scale=scale,
                ).transpose(1, 2)
            out_ref.backward(dout[section : section + 1].float())
        for actual, expected in (
            (torch.cat((dq1, dq2)), q_ref.grad),
            (dk, k_ref.grad),
            (dv, v_ref.grad),
        ):
            torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02)


def test_adjacent_section_batch_preserves_storage_and_offset():
    storage = torch.arange(24).reshape(3, 4, 2)
    first, second = storage[1:2], storage[2:3]
    batched = _adjacent_section_batch(first, second, "Q")
    assert batched.untyped_storage().data_ptr() == storage.untyped_storage().data_ptr()
    assert batched.storage_offset() == first.storage_offset()
    torch.testing.assert_close(batched, storage[1:])


@pytest.mark.parametrize(
    "case", ["separate_storage", "reversed", "gap", "noncontiguous", "shape"]
)
def test_adjacent_section_batch_rejects_invalid_views(case):
    storage = torch.empty(3, 4, 2)
    first, second = storage[:1], storage[1:2]
    if case == "separate_storage":
        second = second.clone()
    elif case == "reversed":
        first, second = second, first
    elif case == "gap":
        second = storage[2:3]
    elif case == "noncontiguous":
        first, second = first.transpose(1, 2), second.transpose(1, 2)
    else:
        second = second[:, :2]
    with pytest.raises(AssertionError):
        _adjacent_section_batch(first, second, "Q")


@pytest.mark.parametrize(
    "prefixes", [(0, 256), (512, 256), (128, 256), (256, 384), (256, 768)]
)
def test_two_section_rejects_invalid_prefixes(prefixes):
    q = torch.empty(2, 128, 2, 128)
    kv = torch.empty(1, 512, 2, 128)
    lse = torch.empty(2, 2, 128)
    with pytest.raises(AssertionError):
        _flash_attn_bwd_two_section_causal(
            q[:1],
            q[1:],
            kv,
            kv,
            q[:1],
            q[1:],
            q[:1],
            q[1:],
            lse[:1],
            lse[1:],
            *prefixes,
        )
