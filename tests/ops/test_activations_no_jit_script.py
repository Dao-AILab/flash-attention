import runpy
from importlib.util import find_spec

import torch
import torch.nn.functional as F


def test_activations_without_jit_script(monkeypatch):
    # torch 2.16 removed torch.jit.script. Hide it so older versions cover this too.
    monkeypatch.delattr(torch.jit, "script", raising=False)
    ops = runpy.run_path(find_spec("flash_attn.ops.activations").origin)

    torch.manual_seed(0)
    x = torch.randn(16, 32)
    g = torch.randn(16, 32)
    bias = torch.randn(32)
    x_ref = x.clone().requires_grad_()

    torch.testing.assert_close(ops["bias_gelu"](x, bias), F.gelu(x + bias, approximate="tanh"))
    for fwd, bwd, ref in [
        (ops["gelu_fwd"], ops["gelu_bwd"], lambda t: F.gelu(t, approximate="tanh")),
        (ops["sqrelu_fwd"], ops["sqrelu_bwd"], lambda t: F.relu(t) ** 2),
        (F.relu, ops["relu_bwd"], F.relu),
    ]:
        out_ref = ref(x_ref)
        torch.testing.assert_close(fwd(x), out_ref.detach())
        torch.testing.assert_close(bwd(g, x), torch.autograd.grad(out_ref, x_ref, g)[0])
