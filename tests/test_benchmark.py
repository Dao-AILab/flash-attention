import pytest
import torch

from flash_attn.utils.benchmark import benchmark_backward, benchmark_combined


@pytest.mark.parametrize("bench", [benchmark_backward, benchmark_combined])
def test_backward_resets_keyword_gradients(bench):
    x = torch.tensor([2.0], requires_grad=True)
    weight = torch.tensor([3.0], requires_grad=True)

    def scale(x, *, weight):
        return x * weight

    bench(scale, x, weight=weight, grad=torch.ones_like(x), repeats=3, verbose=False)
    torch.testing.assert_close(x.grad, weight.detach())
    torch.testing.assert_close(weight.grad, x.detach())
