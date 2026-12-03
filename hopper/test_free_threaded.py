import os
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from flash_attn_interface import flash_attn_func


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="needs free-threaded Python")
def test_import_keeps_gil_disabled():
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    code = "import sys, torch, flash_attn_3._C; print(sys._is_gil_enabled())"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.stdout.strip() == "False", result.stderr


def test_threads_match_single_thread():
    q, k, v = torch.randn(3, 2, 512, 8, 128, device="cuda", dtype=torch.bfloat16).unbind(0)
    ref = flash_attn_func(q, k, v, causal=False)
    # torch.cuda.synchronize makes the CUDA context current on each worker thread first.
    with ThreadPoolExecutor(4, initializer=torch.cuda.synchronize) as pool:
        outs = list(pool.map(lambda _: flash_attn_func(q, k, v, causal=False), range(16)))
    for out in outs:
        assert torch.equal(out, ref)
