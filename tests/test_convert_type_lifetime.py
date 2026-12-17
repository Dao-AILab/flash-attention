import os
import shutil
import subprocess
from pathlib import Path

import pytest
from torch.utils.cpp_extension import CUDA_HOME

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lifetime_binary(tmp_path_factory):
    """Compile the FA2 utils.h for the host with AddressSanitizer (no GPU needed)."""
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    cutlass = ROOT / "csrc" / "cutlass" / "include"
    if cxx is None or CUDA_HOME is None or not cutlass.is_dir():
        pytest.skip("needs a host C++ compiler, the CUDA headers and the CUTLASS submodule")
    cuda = Path(CUDA_HOME) / "include"
    includes = [cuda, cuda / "cccl", cutlass, ROOT / "csrc" / "flash_attn" / "src"]
    binary = tmp_path_factory.mktemp("lifetime") / "convert_type_lifetime"
    subprocess.run(
        [cxx, "-std=c++17", "-g", "-O1", "-fsanitize=address", "-DFLASH_NAMESPACE=flash"]
        + [f"-I{path}" for path in includes if path.is_dir()]
        + [str(ROOT / "tests" / "convert_type_lifetime.cpp"), "-o", str(binary)],
        check=True,
    )
    return binary


@pytest.mark.parametrize("function", ["convert_type", "convert_type_relu"])
def test_returned_tensor_outlives_call(lifetime_binary, function):
    env = dict(os.environ, ASAN_OPTIONS="detect_stack_use_after_return=1")
    result = subprocess.run([str(lifetime_binary), function], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
