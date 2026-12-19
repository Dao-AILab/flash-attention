import pytest
import torch

from flash_attn import flash_attn_interface as fa2


@pytest.mark.skipif(not fa2.USE_TRITON_ROCM, reason="requires the ROCm Triton backend")
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("mode", ["fixed", "varlen", "kvcache"])
def test_attention_on_noncurrent_device(version, mode):
    if version == 3:
        from hopper import flash_attn_interface as fa
    else:
        fa = fa2

    caller = torch.cuda.current_device()
    device = torch.device("cuda", (caller + 1) % torch.cuda.device_count())
    shape = (128, 4, 64) if mode == "varlen" else (1, 128, 4, 64)

    def run():
        if mode == "kvcache":
            # Decode can modify the cache and sequence lengths in place.
            kc, vc = k.clone(), v.clone()
            lengths = torch.tensor([111], device=device, dtype=torch.int32)
            out = fa.flash_attn_with_kvcache(
                q[:, :1], kc, vc, k[:, :1], v[:, :1], cache_seqlens=lengths, causal=True, num_splits=1
            )
            torch.testing.assert_close(kc[:, 111:112], k[:, :1])
            torch.testing.assert_close(vc[:, 111:112], v[:, :1])
            return (out,)
        if mode == "varlen":
            out = fa.flash_attn_varlen_func(q, k, v, cu, cu, 80, 80, causal=True)
        else:
            out = fa.flash_attn_func(q, k, v, causal=True)
        return out, *torch.autograd.grad(out, (q, k, v), grad)

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        q, k, v = [
            torch.randn(shape, device=device, dtype=torch.float16, requires_grad=mode != "kvcache")
            for _ in range(3)
        ]
        if mode != "kvcache":
            grad = torch.randn_like(q)
        if mode == "varlen":
            cu = torch.tensor([0, 48, 128], device=device, dtype=torch.int32)

        expected = run()
        with torch.cuda.device(caller):
            actual = run()
            assert torch.cuda.current_device() == caller
            assert torch.cuda.current_stream(device) == stream
        torch.testing.assert_close(actual, expected)
