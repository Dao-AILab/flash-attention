import torch
from flash_attn_interface import flash_attn_func
from torch import nn


class EfficienctMultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads, dropout=0.0, use_flash_attn=True):
        super().__init__()
        assert embed_size % num_heads == 0, f"{embed_size=} {num_heads=}"

        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads
        self.use_flash_attn = use_flash_attn and (flash_attn_func is not None)

        self.qkv_proj = nn.Linear(embed_size, 3 * embed_size)
        self.out_proj = nn.Linear(embed_size, embed_size)
        self.dropout = dropout

    def forward(self, x, attention_mask=None):
        N, seq_length, _ = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(N, seq_length, self.num_heads, self.head_dim)
        k = k.view(N, seq_length, self.num_heads, self.head_dim)
        v = v.view(N, seq_length, self.num_heads, self.head_dim)

        if self.use_flash_attn and attention_mask is None:
            out = flash_attn_func(
                q, k, v
            )
        out = out.reshape(N, seq_length, self.embed_size)
        out = self.out_proj(out)
        return out


def create_model(batch_size=16, sequence_length=256, embedding_dim=2048, num_heads=16):
    model = EfficienctMultiHeadAttention(embedding_dim, num_heads).cuda().bfloat16()
    input_tensor = torch.randn(batch_size, sequence_length, embedding_dim).cuda().bfloat16()
    return model, input_tensor


def test_export_model():
    model, input_tensor = create_model()
    expected = torch.compile(model, backend="aot_eager")(input_tensor)
    loss = expected.sum()
    loss.backward()

    ep = torch.export.export(model, (input_tensor,))
    got = ep.module()(input_tensor,)
    assert torch.equal(expected, got)

    loss_2 = got.sum()
    loss_2.backward()

    assert torch.equal(loss, loss_2)


def test_compile_and_package_model():
    model, input_tensor = create_model()
    expected = torch.compile(model, backend="aot_eager")(input_tensor)

    exported = torch.export.export(model, (input_tensor,))
    torch._inductor.aoti_compile_and_package(
        exported,
        package_path="model.pt2",
    )

    compiled_model = torch._inductor.package.load_package("model.pt2")
    out = compiled_model(input_tensor,)
    assert torch.equal(expected, out)


def test_varlen_torch_compile_fwd_bwd():
    """Varlen symmetric self-attention through _flash_attn_forward with torch.compile fwd+bwd."""
    from flash_attn_interface import _flash_attn_forward, flash_attn_varlen_func

    torch.manual_seed(0)
    seqlens = [32, 64, 16]
    total = sum(seqlens)
    max_seq = max(seqlens)
    nheads, headdim = 8, 64
    cu = torch.tensor([0, 32, 96, total], device="cuda", dtype=torch.int32)

    q_ref = torch.randn(total, nheads, headdim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_ref = torch.randn(total, nheads, headdim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_ref = torch.randn(total, nheads, headdim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out_ref = flash_attn_varlen_func(q_ref, k_ref, v_ref, cu, cu, max_seq, max_seq, causal=True)
    dout = torch.randn_like(out_ref)
    out_ref.backward(dout)

    q = q_ref.detach().clone().requires_grad_(True)
    k = k_ref.detach().clone().requires_grad_(True)
    v = v_ref.detach().clone().requires_grad_(True)

    @torch.compile(backend="aot_eager")
    def fn(q, k, v, cu_q, cu_k):
        out, *_ = _flash_attn_forward(
            q, k, v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_seq,
            max_seqlen_k=max_seq,
            causal=True,
        )
        return out

    out = fn(q, k, v, cu, cu)
    out.backward(dout)

    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k.grad, k_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v.grad, v_ref.grad, atol=2e-2, rtol=2e-2)


def test_varlen_cross_attn_asymmetric_torch_compile_fwd_bwd():
    """Asymmetric varlen cross-attention (different cu_seqlens_q vs cu_seqlens_k & max_seqlen_q vs max_seqlen_k)."""
    from flash_attn_interface import _flash_attn_forward, flash_attn_varlen_func

    torch.manual_seed(1)
    seqlens_q = [17, 45, 29]
    seqlens_k = [64, 32, 80]
    total_q, total_k = sum(seqlens_q), sum(seqlens_k)
    max_q, max_k = max(seqlens_q), max(seqlens_k)
    nheads, headdim = 8, 64
    cu_q = torch.tensor([0, 17, 62, total_q], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 64, 96, total_k], device="cuda", dtype=torch.int32)

    q_ref = torch.randn(total_q, nheads, headdim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k_ref = torch.randn(total_k, nheads, headdim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v_ref = torch.randn(total_k, nheads, headdim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out_ref = flash_attn_varlen_func(q_ref, k_ref, v_ref, cu_q, cu_k, max_q, max_k, causal=False)
    dout = torch.randn_like(out_ref)
    out_ref.backward(dout)

    q = q_ref.detach().clone().requires_grad_(True)
    k = k_ref.detach().clone().requires_grad_(True)
    v = v_ref.detach().clone().requires_grad_(True)

    @torch.compile(backend="aot_eager")
    def fn(q, k, v, cu_q, cu_k):
        out, *_ = _flash_attn_forward(
            q, k, v,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            causal=False,
        )
        return out

    out = fn(q, k, v, cu_q, cu_k)
    out.backward(dout)

    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k.grad, k_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v.grad, v_ref.grad, atol=2e-2, rtol=2e-2)
