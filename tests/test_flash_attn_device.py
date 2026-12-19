import pytest
import torch

from flash_attn import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache
from flash_attn.flash_attn_interface import USE_TRITON_ROCM


@pytest.mark.skipif(not USE_TRITON_ROCM, reason="requires the ROCm Triton backend")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
@pytest.mark.parametrize("mode", ["fixed", "varlen", "kvcache"])
def test_attention_on_noncurrent_device(mode):
    device = torch.device("cuda", 1)
    shape = (128, 4, 64) if mode == "varlen" else (1, 128, 4, 64)
    q, k, v = [torch.randn(shape, device=device, dtype=torch.float16) for _ in range(3)]
    if mode != "kvcache":
        for tensor in (q, k, v):
            tensor.requires_grad_()
        grad = torch.randn_like(q)
    if mode == "varlen":
        cu = torch.tensor([0, 48, 128], device=device, dtype=torch.int32)

    def run():
        if mode == "kvcache":
            return (flash_attn_with_kvcache(q[:, :1], k, v, causal=True),)
        if mode == "varlen":
            out = flash_attn_varlen_func(q, k, v, cu, cu, 80, 80, causal=True)
        else:
            out = flash_attn_func(q, k, v, causal=True)
        return out, *torch.autograd.grad(out, (q, k, v), grad)

    with torch.cuda.device(device):
        expected = run()
    with torch.cuda.device(0):
        actual = run()
        assert torch.cuda.current_device() == 0
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)
