import torch

from flash_attn.bert_padding import index_first_axis_residual


def test_index_first_axis_residual_sum_backward():
    x = torch.randn(4, 2, 3, requires_grad=True)
    indices = torch.tensor([2, 0, 2])
    selected, residual = index_first_axis_residual(x, indices)

    # sum() sends an expanded, zero-stride gradient down the residual path.
    (selected.sum() + residual.sum()).backward()

    expected = torch.ones_like(x)
    expected[0] += 1
    expected[2] += 2
    torch.testing.assert_close(x.grad, expected)


def test_index_first_axis_residual_keeps_incoming_gradient():
    x = torch.randn(4, 3, requires_grad=True)
    indices = torch.tensor([1, 3])
    selected, residual = index_first_axis_residual(x, indices)
    grad_residual = torch.randn_like(x)
    original = grad_residual.clone()

    (grad,) = torch.autograd.grad(
        (selected, residual), x, (torch.ones_like(selected), grad_residual)
    )

    torch.testing.assert_close(grad_residual, original)
    expected = original.clone()
    expected[indices] += 1
    torch.testing.assert_close(grad, expected)
