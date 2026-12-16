import torch

from flash_attn.bert_padding import unpad_input, unpad_input_for_concatenated_sequences


def test_unpad_input_empty_batch():
    x = torch.empty(0, 4, 3)
    mask = torch.empty(0, 4, dtype=torch.bool)
    out, indices, cu_seqlens, max_seqlen, used = unpad_input(x, mask)
    assert out.shape == (0, 3)
    assert indices.numel() == used.numel() == 0
    torch.testing.assert_close(cu_seqlens, torch.tensor([0], dtype=torch.int32))
    assert max_seqlen == 0


def test_unpad_concatenated_all_padding():
    x = torch.randn(2, 4, 3, requires_grad=True)
    lengths = torch.zeros(2, 4, dtype=torch.int32)
    out, indices, cu_seqlens, max_seqlen = unpad_input_for_concatenated_sequences(x, lengths)
    assert out.shape == (0, 3)
    assert indices.numel() == 0
    torch.testing.assert_close(cu_seqlens, torch.tensor([0], dtype=torch.int32))
    assert max_seqlen == 0
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))


def test_unpad_concatenated_mixed_lengths():
    x = torch.randn(2, 4, 3)
    lengths = torch.tensor([[0, 0, 0, 0], [1, 2, 0, 0]], dtype=torch.int32)
    out, indices, cu_seqlens, max_seqlen = unpad_input_for_concatenated_sequences(x, lengths)
    torch.testing.assert_close(out, x[1, :3])
    torch.testing.assert_close(indices, torch.tensor([4, 5, 6]))
    torch.testing.assert_close(cu_seqlens, torch.tensor([0, 1, 3], dtype=torch.int32))
    assert max_seqlen == 2
