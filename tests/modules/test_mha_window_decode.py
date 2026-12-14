import pytest
import torch

from flash_attn.modules.mha import MHA
from flash_attn.utils.generation import InferenceParams


@pytest.mark.parametrize("cached", [None, (8, 6)])  # int offset, or per-sample cache lengths
@pytest.mark.parametrize("step", [1, 4])
@pytest.mark.parametrize("num_heads_kv", [4, 2])
@pytest.mark.parametrize("rotary_emb_dim", [0, 32])
def test_mha_window_size_kv_cache_decode(rotary_emb_dim, num_heads_kv, step, cached):
    """Decoding with a KV cache must see the same sliding window as the full forward."""
    torch.manual_seed(0)
    batch, seqlen, prompt, embed_dim, num_heads = 2, 32, 8, 256, 4
    model = MHA(
        embed_dim,
        num_heads,
        num_heads_kv=num_heads_kv,
        causal=True,
        layer_idx=0,
        rotary_emb_dim=rotary_emb_dim,
        window_size=(4, 0),
        use_flash_attn=True,
        device="cuda",
        dtype=torch.float16,
    )
    x = torch.randn(batch, seqlen, embed_dim, device="cuda", dtype=torch.float16)
    lengths = (prompt, prompt) if cached is None else cached

    with torch.no_grad():
        inference_params = InferenceParams(max_seqlen=seqlen, max_batch_size=batch)
        model(x[:, :prompt], inference_params=inference_params)
        inference_params.seqlen_offset = prompt
        if cached is not None:
            inference_params.lengths_per_sample = torch.tensor(
                cached, dtype=torch.int32, device="cuda"
            )
        decoded = []
        for i in range(prompt, seqlen, step):
            decoded.append(model(x[:, i : i + step], inference_params=inference_params))
            inference_params.seqlen_offset += step
            if cached is not None:
                inference_params.lengths_per_sample += step
        decoded = torch.cat(decoded, dim=1)

        for b, length in enumerate(lengths):
            # Sample b keeps the first `length` prompt tokens, then continues with the new ones.
            seq = torch.cat([x[b, :length], x[b, prompt:]])[None]
            torch.testing.assert_close(decoded[b], model(seq)[0, length:], rtol=1e-2, atol=1e-2)
