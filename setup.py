# Copyright (c) 2023, Tri Dao.

import sys
import copy
import functools
import importlib.util
import warnings
import os
import re
import ast
import glob
import shutil
import tempfile
from pathlib import Path
from typing import Literal, Optional
from packaging.version import parse, Version
import platform

from setuptools import setup, find_packages
import subprocess

import urllib.request
import urllib.error
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

import torch
from torch.utils.cpp_extension import (
    BuildExtension,
    CppExtension,
    CUDAExtension,
    CUDA_HOME,
    ROCM_HOME,
    IS_HIP_EXTENSION,
)


with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()


# ninja build does not work unless include_dirs are abs path
this_dir = os.path.dirname(os.path.abspath(__file__))

BUILD_TARGET = os.environ.get("BUILD_TARGET", "auto")

if BUILD_TARGET == "auto":
    if IS_HIP_EXTENSION:
        IS_ROCM = True
    else:
        IS_ROCM = False
else:
    if BUILD_TARGET == "cuda":
        IS_ROCM = False
    elif BUILD_TARGET == "rocm":
        IS_ROCM = True

PACKAGE_NAME = "flash_attn"

BASE_WHEEL_URL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/{tag_name}/{wheel_name}"
)

# FORCE_BUILD: Force a fresh build locally, instead of attempting to find prebuilt wheels
# SKIP_CUDA_BUILD: Intended to allow CI to use a simple `python setup.py sdist` run to copy over raw files, without any cuda compilation
FORCE_BUILD = os.getenv("FLASH_ATTENTION_FORCE_BUILD", "FALSE") == "TRUE"
SKIP_CUDA_BUILD = os.getenv("FLASH_ATTENTION_SKIP_CUDA_BUILD", "FALSE") == "TRUE"
USE_SYSTEM_AITER = os.getenv("FLASH_ATTENTION_USE_SYSTEM_AITER", "FALSE") == "TRUE"
# For CI, we want the option to build with C++11 ABI since the nvcr images use C++11 ABI
FORCE_CXX11_ABI = os.getenv("FLASH_ATTENTION_FORCE_CXX11_ABI", "FALSE") == "TRUE"
USE_AITER_ROCM = os.getenv("FLASH_ATTENTION_AITER_ENABLE", "FALSE") == "TRUE"
USE_TRITON_ROCM = os.getenv("FLASH_ATTENTION_TRITON_AMD_ENABLE", "FALSE") == "TRUE"
ROCM_BACKEND: Optional[Literal["aiter", "triton", "ck"]] = None
if IS_ROCM:
    if USE_AITER_ROCM and USE_TRITON_ROCM:
        raise RuntimeError(
            "FLASH_ATTENTION_AITER_ENABLE and "
            "FLASH_ATTENTION_TRITON_AMD_ENABLE cannot both be TRUE"
        )
    if USE_AITER_ROCM:
        ROCM_BACKEND = "aiter"
    elif USE_TRITON_ROCM:
        ROCM_BACKEND = "triton"
    else:
        ROCM_BACKEND = "ck"
NVCC_THREADS = os.getenv("NVCC_THREADS") or "4"

@functools.lru_cache(maxsize=None)
def cuda_archs() -> str:
    return os.getenv("FLASH_ATTN_CUDA_ARCHS", "80;90;100;110;120").split(";")


def get_platform():
    """
    Returns the platform name as used in wheel filenames.
    """
    if sys.platform.startswith("linux"):
        return f'linux_{platform.uname().machine}'
    elif sys.platform == "darwin":
        mac_version = ".".join(platform.mac_ver()[0].split(".")[:2])
        return f"macosx_{mac_version}_x86_64"
    elif sys.platform == "win32":
        return "win_amd64"
    else:
        raise ValueError("Unsupported platform: {}".format(sys.platform))


def get_cuda_bare_metal_version(cuda_dir):
    raw_output = subprocess.check_output([cuda_dir + "/bin/nvcc", "-V"], universal_newlines=True)
    output = raw_output.split()
    release_idx = output.index("release") + 1
    bare_metal_version = parse(output[release_idx].split(",")[0])

    return raw_output, bare_metal_version


def add_cuda_gencodes(cc_flag, archs, bare_metal_version):
    """
    Adds -gencode flags based on nvcc capabilities:
      - sm_80/90 (regular)
      - sm_100/120 on CUDA >= 12.8
      - sm_121 on CUDA >= 12.9
      - Use family-specific virtual architectures on CUDA >= 12.9
      - Map requested 110 -> 101 if CUDA < 13.0 (Thor rename)
      - Embed PTX for the newest supported arch for forward compatibility
    """
    supported_archs = []

    # Always-regular 80
    if "80" in archs:
        cc_flag += ["-gencode", "arch=compute_80,code=sm_80"]
        supported_archs.append("80")

    # Hopper 9.0 needs >= 11.8
    if bare_metal_version >= Version("11.8") and "90" in archs:
        cc_flag += ["-gencode", "arch=compute_90,code=sm_90"]
        supported_archs.append("90")

    # Blackwell 10.x requires >= 12.8
    if bare_metal_version >= Version("12.8"):
        if "100" in archs:
            # CUDA 12.9 introduced "family-specific" for Blackwell (100f)
            if bare_metal_version >= Version("12.9"):
                cc_flag += ["-gencode", "arch=compute_100f,code=sm_100"]
            else:
                cc_flag += ["-gencode", "arch=compute_100,code=sm_100"]
            supported_archs.append("100")

        if "120" in archs:
            # sm_120 is supported in CUDA 12.8/12.9+ toolkits
            if bare_metal_version >= Version("12.9"):
                cc_flag += ["-gencode", "arch=compute_120f,code=sm_120"]
            else:
                cc_flag += ["-gencode", "arch=compute_120,code=sm_120"]
            supported_archs.append("120")

        if bare_metal_version >= Version("12.9") and "121" in archs:
            cc_flag += ["-gencode", "arch=compute_121f,code=sm_121"]
            supported_archs.append("121")

        # Thor rename: 12.9 uses sm_101; 13.0+ uses sm_110
        if "110" in archs:
            if bare_metal_version >= Version("13.0"):
                cc_flag += ["-gencode", "arch=compute_110f,code=sm_110"]
                supported_archs.append("110")
            else:
                # Provide Thor support for CUDA 12.9 via sm_101
                if bare_metal_version >= Version("12.8"):
                    cc_flag += ["-gencode", "arch=compute_101,code=sm_101"]
                    supported_archs.append("101")
                # else: no Thor support in older toolkits

    if not supported_archs:
        raise RuntimeError(
            f"None of the requested CUDA architectures {sorted(archs)} "
            f"are supported by CUDA {bare_metal_version}"
        )

    # PTX for newest supported requested arch (forward-compat)
    newest = max(supported_archs, key=int)
    cc_flag += ["-gencode", f"arch=compute_{newest},code=compute_{newest}"]

    return cc_flag


def get_hip_version():
    return parse(torch.version.hip.split()[-1].rstrip('-').replace('-', '+'))


def check_if_cuda_home_none(global_option: str) -> None:
    if CUDA_HOME is not None:
        return
    # warn instead of error because user could be downloading prebuilt wheels, so nvcc won't be necessary
    # in that case.
    warnings.warn(
        f"{global_option} was requested, but nvcc was not found.  Are you sure your environment has nvcc available?  "
        "If you're installing within a container from https://hub.docker.com/r/pytorch/pytorch, "
        "only images whose names contain 'devel' will provide nvcc."
    )


def check_if_rocm_home_none(global_option: str) -> None:
    if ROCM_HOME is not None:
        return
    # warn instead of error because user could be downloading prebuilt wheels, so hipcc won't be necessary
    # in that case.
    warnings.warn(
        f"{global_option} was requested, but hipcc was not found."
    )


def detect_hipify_v2():
    try:
        from torch.utils.hipify import __version__
        from packaging.version import Version
        if Version(__version__) >= Version("2.0.0"):
            return True
    except Exception as e:
        print("failed to detect pytorch hipify version, defaulting to version 1.0.0 behavior")
        print(e)
    return False


def append_nvcc_threads(nvcc_extra_args):
    return nvcc_extra_args + ["--threads", NVCC_THREADS]


def rename_cpp_to_cu(cpp_files, generated_rdna_bfloat16_override=None):
    for entry in cpp_files:
        dst = os.path.splitext(entry)[0] + ".cu"
        if (
            generated_rdna_bfloat16_override is not None
            and Path(entry).parent.name == "build"
            and Path(entry).name.startswith(("fmha_fwd", "fmha_bwd"))
            and re.search(r"_gfx1[12][^/]*\.cpp$", Path(entry).name)
        ):
            with open(entry, "r", encoding="utf-8") as src, open(dst, "w", encoding="utf-8") as out:
                out.write(
                    "#undef CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT\n"
                    f"#define CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT {generated_rdna_bfloat16_override}\n"
                )
                out.write(src.read())
        else:
            shutil.copy(entry, dst)


def validate_and_update_archs(archs):
    # List of allowed architectures
    allowed_archs = ["native", "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151", "gfx1200", "gfx1201", "gfx1250"]

    # Validate if each element in archs is in allowed_archs
    assert all(
        arch in allowed_archs for arch in archs
    ), f"Invalid archs: {archs}. Allowed: {allowed_archs}"

    if "native" in archs and len(archs) > 1:
        raise ValueError(
            f"'native' cannot be combined with explicit archs: {archs}. "
            "Use either GPU_ARCHS='native' or GPU_ARCHS='gfx942;gfx950'."
        )


def get_ck_tile_bfloat16_supported_modes(ck_dir):
    config_path = Path(this_dir) / ck_dir / "include" / "ck_tile" / "core" / "config.hpp"
    try:
        config_text = config_path.read_text(encoding="utf-8")
    except OSError:
        # Old vendored CK revisions support up to mode 4.
        return {"0", "1", "2", "3", "4"}

    supported_modes = set(
        re.findall(
            r"^#define\s+CK_TILE_FLOAT_TO_BFLOAT16_[A-Z0-9_]+\s+(\d+)\s*$",
            config_text,
            re.MULTILINE,
        )
    )
    if not supported_modes:
        raise RuntimeError(f"Failed to detect CK tile BF16 conversion modes from {config_path}.")

    return supported_modes


cmdclass = {}
ext_modules = []

def check_system_aiter(backend):
    """Check an installed aiter provides the selected backend without importing it."""
    spec = importlib.util.find_spec("aiter")
    locations = list(spec.submodule_search_locations or []) if spec is not None else []
    component = (
        os.path.join("ops", "mha.py")
        if backend == "aiter"
        else os.path.join("ops", "triton", "_triton_kernels", "flash_attn_triton_amd")
    )
    component_name = (
        "aiter.ops.mha"
        if backend == "aiter"
        else "aiter.ops.triton._triton_kernels.flash_attn_triton_amd"
    )
    if not any(os.path.exists(os.path.join(root, component)) for root in locations):
        raise RuntimeError(
            "FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE was set, but no installed aiter provides "
            f"{component_name}. Install a compatible aiter, or unset "
            "FLASH_ATTENTION_USE_SYSTEM_AITER to build the bundled third_party/aiter."
        )

    if backend == "aiter":
        meta_spec = importlib.util.find_spec("aiter_meta")
        meta_locations = (
            list(meta_spec.submodule_search_locations or [])
            if meta_spec is not None
            else []
        )
        installed_hsa = any(
            os.path.isfile(os.path.join(root, "hsa", "codegen.py"))
            for root in meta_locations
        )
        development_hsa = any(
            os.path.isfile(os.path.join(root, os.pardir, "hsa", "codegen.py"))
            for root in locations
        )
        if not installed_hsa and not development_hsa:
            raise RuntimeError(
                "FLASH_ATTENTION_USE_SYSTEM_AITER=TRUE with "
                "FLASH_ATTENTION_AITER_ENABLE=TRUE requires a full AITER installation, "
                "but the installed package is Triton-only. Install full AITER, or unset "
                "FLASH_ATTENTION_USE_SYSTEM_AITER to build the bundled third_party/aiter."
            )


# We want this even if SKIP_CUDA_BUILD because when we run python setup.py sdist we want the .hpp
# files included in the source distribution, in case the user compiles from source.
if IS_ROCM:
    if ROCM_BACKEND in ("aiter", "triton"):
        if USE_SYSTEM_AITER:
            check_system_aiter(ROCM_BACKEND)
        else:
            if os.path.isdir(".git"):
                submodule_command = ["git", "submodule", "update", "--init"]
                if ROCM_BACKEND == "aiter":
                    submodule_command.append("--recursive")
                submodule_command.append("third_party/aiter")
                subprocess.run(submodule_command, check=True)
            else:
                assert os.path.isdir("third_party/aiter"), (
                    "third_party/aiter is missing, please use source distribution or git clone"
                )
            aiter_env = os.environ.copy()
            if ROCM_BACKEND == "aiter":
                # FMHA v3 and AITER's CK fallback are disabled in Triton-only builds.
                aiter_env["AITER_TRITON_ONLY"] = "0"
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-build-isolation", "third_party/aiter"],
                check=True,
                env=aiter_env,
            )
    elif ROCM_BACKEND == "ck":
        if os.path.isdir(".git"):
            subprocess.run(["git", "submodule", "update", "--init", "csrc/composable_kernel"], check=True)
        else:
            assert os.path.exists("csrc/composable_kernel/example/ck_tile/01_fmha/generate.py"), (
                "csrc/composable_kernel is missing, please use source distribution or git clone"
            )
else:
    # CUDA: cutlass submodule
    if os.path.isdir(".git"):
        subprocess.run(["git", "submodule", "update", "--init", "csrc/cutlass"], check=True)
    else:
        assert os.path.exists("csrc/cutlass/include/cutlass/cutlass.h"), (
            "csrc/cutlass is missing, please use source distribution or git clone"
        )

if not SKIP_CUDA_BUILD and not IS_ROCM:
    print("\n\ntorch.__version__  = {}\n\n".format(torch.__version__))
    TORCH_MAJOR = int(torch.__version__.split(".")[0])
    TORCH_MINOR = int(torch.__version__.split(".")[1])

    check_if_cuda_home_none("flash_attn")
    # Check, if CUDA11 is installed for compute capability 8.0
    cc_flag = []
    if CUDA_HOME is not None:
        _, bare_metal_version = get_cuda_bare_metal_version(CUDA_HOME)
        if bare_metal_version < Version("11.7"):
            raise RuntimeError(
                "FlashAttention is only supported on CUDA 11.7 and above.  "
                "Note: make sure nvcc has a supported version by running nvcc -V."
            )
        # Build -gencode (regular + PTX + family-specific 'f' when available)
        add_cuda_gencodes(cc_flag, set(cuda_archs()), bare_metal_version)
    else:
        # No nvcc present; warnings already emitted above
        pass

    # HACK: The compiler flag -D_GLIBCXX_USE_CXX11_ABI is set to be the same as
    # torch._C._GLIBCXX_USE_CXX11_ABI
    # https://github.com/pytorch/pytorch/blob/8472c24e3b5b60150096486616d98b7bea01500b/torch/utils/cpp_extension.py#L920
    if FORCE_CXX11_ABI:
        torch._C._GLIBCXX_USE_CXX11_ABI = True

    # PyTorch 2.13+ requires C++20 for extensions that include ATen headers
    # (ATen raises "bit-field default initializer error" for 2.13,
    # "#error C++20 or later ... required" for 2.14+). Because we pass an
    # explicit -std flag below, PyTorch's build machinery cannot upgrade the
    # standard for us, so select it from the installed torch version. Older
    # torch keeps C++17 to avoid requiring a newer toolchain unnecessarily.
    cxx_standard = "c++20" if (TORCH_MAJOR, TORCH_MINOR) >= (2, 13) else "c++17"

    nvcc_flags = [
    "-O3",
    f"-std={cxx_standard}",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    # "--ptxas-options=-v",
    # "--ptxas-options=-O2",
    # "-lineinfo",
    # "-DFLASHATTENTION_DISABLE_BACKWARD",
    # "-DFLASHATTENTION_DISABLE_DROPOUT",
    # "-DFLASHATTENTION_DISABLE_ALIBI",
    # "-DFLASHATTENTION_DISABLE_SOFTCAP",
    # "-DFLASHATTENTION_DISABLE_UNEVEN_K",
    # "-DFLASHATTENTION_DISABLE_LOCAL",
    ]

    compiler_cxx_flag = ["-O3", f"-std={cxx_standard}"]
    # Add Windows-specific flags
    if sys.platform == "win32" and os.getenv('DISTUTILS_USE_SDK') == '1':
        nvcc_flags.extend([
            "-Xcompiler", "/Zc:__cplusplus",
            "-Xcompiler", "/Zc:preprocessor",
            "-D_USE_MATH_DEFINES",
        ])
        compiler_cxx_flag = [
            "-O2",
            f"/std:{cxx_standard}",
            "/Zc:__cplusplus",
            "/Zc:preprocessor",
            "/D_USE_MATH_DEFINES",
        ]
        # /std:c++20 implies /permissive-. MSVC 2022 (<19.50) then rejects CuTe
        # templates (C3545 in cute/stride.hpp) with CUDA 13.x, so relax conformance
        # for nvcc's host compilation only. Do not add it to the cl flags: torch's
        # C++20 headers fail to compile under /permissive (C2666/C2139).
        if cxx_standard == "c++20":
            nvcc_flags += ["-Xcompiler", "/permissive"]

    # Opt-in: disable building dropout and its dependent headers (ATen philox/RNG
    # headers) from the FA2 build. This flag must be shared across both cxx and nvcc
    # compilers, as FA2 is defined in both flash_api.cpp (cxx) and CUDA kernels.
    feature_flags = []
    if os.getenv("FLASH_ATTENTION_DISABLE_DROPOUT", "FALSE") == "TRUE":
        feature_flags.append("-DFLASHATTENTION_DISABLE_DROPOUT")

    ext_modules.append(
        CUDAExtension(
            name="flash_attn_2_cuda",
            sources=[
                "csrc/flash_attn/flash_api.cpp",
                "csrc/flash_attn/src/flash_fwd_hdim32_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim32_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim64_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim64_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim96_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim96_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim128_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim128_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim192_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim192_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim256_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim256_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim32_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim32_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim64_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim64_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim96_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim96_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim128_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim128_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim192_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim192_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim256_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_hdim256_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim32_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim32_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim64_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim64_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim96_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim96_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim128_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim128_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim192_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim192_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim256_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim256_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim32_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim32_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim64_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim64_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim96_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim96_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim128_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim128_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim192_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim192_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim256_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_bwd_hdim256_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim32_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim32_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim64_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim64_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim96_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim96_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim128_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim128_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim192_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim192_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim256_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim256_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim32_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim32_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim64_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim64_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim96_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim96_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim128_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim128_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim192_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim192_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim256_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_hdim256_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim32_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim32_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim64_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim64_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim96_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim96_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim128_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim128_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim192_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim192_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim256_fp16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim256_bf16_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim32_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim32_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim64_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim64_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim96_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim96_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim128_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim128_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim192_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim192_bf16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim256_fp16_causal_sm80.cu",
                "csrc/flash_attn/src/flash_fwd_split_align_hdim256_bf16_causal_sm80.cu",
            ],
            extra_compile_args={
                "cxx": compiler_cxx_flag + feature_flags,
                "nvcc": append_nvcc_threads(nvcc_flags + cc_flag + feature_flags),
            },
            include_dirs=[
                Path(this_dir) / "csrc" / "flash_attn",
                Path(this_dir) / "csrc" / "flash_attn" / "src",
                Path(this_dir) / "csrc" / "cutlass" / "include",
            ],
        )
    )
elif not SKIP_CUDA_BUILD and IS_ROCM:
    print("\n\ntorch.__version__  = {}\n\n".format(torch.__version__))
    TORCH_MAJOR = int(torch.__version__.split(".")[0])
    TORCH_MINOR = int(torch.__version__.split(".")[1])

    # Skip the in-tree CK extension when using an AITER-managed backend.
    if ROCM_BACKEND == "ck":
        ck_dir = "csrc/composable_kernel"

        #use codegen get code dispatch
        if not os.path.exists("./build"):
            os.makedirs("build")

        optdim = os.getenv("OPT_DIM", "32,64,128,256")
        archs = [arch.lower() for arch in os.getenv("GPU_ARCHS", "native").split(";")]
        validate_and_update_archs(archs)

        if archs != ["native"]:
            kernel_targets = archs
        else:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "GPU_ARCHS not set and no GPU detected. "
                    "Please set GPU_ARCHS (e.g. GPU_ARCHS='gfx942') to cross-compile."
                )
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            gcn_arch = getattr(props, "gcnArchName", None)
            if not gcn_arch:
                raise RuntimeError(
                    "GPU_ARCHS not set and current device does not expose gcnArchName. "
                    "This usually means the active PyTorch build is not ROCm. "
                    "Please set GPU_ARCHS explicitly."
                )
            detected_arch = gcn_arch.split(":")[0]
            kernel_targets = [detected_arch.lower()]
            validate_and_update_archs(kernel_targets)

        # NOTE: --targets requires CK >= 859acb5 (the submodule version pinned in this repo).
        # If generate.py fails with an unknown argument error, ensure the
        # composable_kernel submodule is up to date.
        targets_arg = ",".join(kernel_targets)
        for direction in ["fwd", "fwd_appendkv", "fwd_splitkv", "bwd"]:
            subprocess.run([sys.executable, f"{ck_dir}/example/ck_tile/01_fmha/generate.py", "-d", direction, "--output_dir", "build", "--receipt", "2", "--optdim", optdim, "--targets", targets_arg], check=True)

        # Check, if ATen/CUDAGeneratorImpl.h is found, otherwise use ATen/cuda/CUDAGeneratorImpl.h
        # See https://github.com/pytorch/pytorch/pull/70650
        generator_flag = []
        torch_dir = torch.__path__[0]
        if os.path.exists(os.path.join(torch_dir, "include", "ATen", "CUDAGeneratorImpl.h")):
            generator_flag = ["-DOLD_GENERATOR_PATH"]

        check_if_rocm_home_none("flash_attn")
        cc_flag = [f"--offload-arch={arch}" for arch in kernel_targets]
        # Match CK's configure-time target definition in both compiler passes.
        ck_target_ids = ",".join(f"0x{arch[3:]}" for arch in kernel_targets)
        ck_framework_flags = [f"-DCK_CMAKE_GPU_TARGET_IDS={ck_target_ids}"]
        # CK's unified framework selects device code from the first configured target
        # and does not yet support gfx1250, so use it only for single non-gfx1250 builds.
        # TODO: Revert to `"gfx1250" in kernel_targets` once CK selects the target per
        # kernel (ROCm/rocm-libraries#17264) and the CK submodule is bumped.
        if len(kernel_targets) > 1 or "gfx1250" in kernel_targets:
            ck_framework_flags += ["-DUSE_NEW_UNIFIED_FRAMEWORK=0"]
        cc_flag += ck_framework_flags

        # HACK: The compiler flag -D_GLIBCXX_USE_CXX11_ABI is set to be the same as
        # torch._C._GLIBCXX_USE_CXX11_ABI
        # https://github.com/pytorch/pytorch/blob/8472c24e3b5b60150096486616d98b7bea01500b/torch/utils/cpp_extension.py#L920
        if FORCE_CXX11_ABI:
            torch._C._GLIBCXX_USE_CXX11_ABI = True

        sources = ["csrc/flash_attn_ck/flash_api.cpp",
                "csrc/flash_attn_ck/flash_common.cpp",
                "csrc/flash_attn_ck/mha_bwd.cpp",
                "csrc/flash_attn_ck/mha_fwd_kvcache.cpp",
                "csrc/flash_attn_ck/mha_fwd.cpp",
                "csrc/flash_attn_ck/mha_varlen_bwd.cpp",
                "csrc/flash_attn_ck/mha_varlen_fwd.cpp"] + glob.glob(
            f"build/fmha_*wd*.cpp"
        )

        # Check if torch is using hipify v2. Until CK is updated with HIPIFY_V2 macro,
        # we must replace the incorrect APIs.
        maybe_hipify_v2_flag = []
        if detect_hipify_v2():
            maybe_hipify_v2_flag = ["-DHIPIFY_V2"]

        cc_flag += ["-O3","-std=c++20",
                    "-Wno-unknown-warning-option",
                    "-fbracket-depth=1024",
                    "-DCK_TILE_FMHA_FWD_FAST_EXP2=1",
                    "-fgpu-flush-denormals-to-zero",
                    "-DCK_ENABLE_BF16",
                    "-DCK_ENABLE_BF8",
                    "-DCK_ENABLE_FP16",
                    "-DCK_ENABLE_FP32",
                    "-DCK_ENABLE_FP64",
                    "-DCK_ENABLE_FP8",
                    "-DCK_ENABLE_INT8",
                    "-DCK_USE_XDL",
                    "-DUSE_PROF_API=1",
                    # "-DFLASHATTENTION_DISABLE_BACKWARD",
                    "-D__HIP_PLATFORM_HCC__=1"]

        supported_ck_tile_bfloat16_modes = get_ck_tile_bfloat16_supported_modes(ck_dir)
        has_gfx11_or_gfx12_target = any(
            arch.startswith(("gfx11", "gfx12")) for arch in kernel_targets
        )
        rdna_bfloat16_default = "5" if "5" in supported_ck_tile_bfloat16_modes else "0"

        ck_tile_float_to_bfloat16_default = os.environ.get("CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT")
        if ck_tile_float_to_bfloat16_default is None:
            ck_tile_float_to_bfloat16_default = "3"

        generated_rdna_bfloat16_override = None
        if has_gfx11_or_gfx12_target:
            generated_rdna_bfloat16_override = rdna_bfloat16_default
        cc_flag += [f"-DCK_TILE_FLOAT_TO_BFLOAT16_DEFAULT={ck_tile_float_to_bfloat16_default}"]

        rename_cpp_to_cu(sources, generated_rdna_bfloat16_override=generated_rdna_bfloat16_override)

        renamed_sources = ["csrc/flash_attn_ck/flash_api.cu",
                        "csrc/flash_attn_ck/flash_common.cu",
                        "csrc/flash_attn_ck/mha_bwd.cu",
                        "csrc/flash_attn_ck/mha_fwd_kvcache.cu",
                        "csrc/flash_attn_ck/mha_fwd.cu",
                        "csrc/flash_attn_ck/mha_varlen_bwd.cu",
                        "csrc/flash_attn_ck/mha_varlen_fwd.cu"] + glob.glob(f"build/fmha_*wd*.cu")

        # Imitate https://github.com/ROCm/composable_kernel/blob/c8b6b64240e840a7decf76dfaa13c37da5294c4a/CMakeLists.txt#L190-L214
        hip_version = get_hip_version()
        if hip_version > Version('5.5.00000'):
            cc_flag += ["-mllvm", "--lsr-drop-solution=1"]
        if hip_version > Version('5.7.23302'):
            cc_flag += ["-fno-offload-uniform-block"]
        if hip_version > Version('6.1.40090'):
            cc_flag += ["-mllvm", "-enable-post-misched=0"]
        if hip_version > Version('6.2.41132'):
            cc_flag += ["-mllvm", "-amdgpu-early-inline-all=true",
                        "-mllvm", "-amdgpu-function-calls=false"]
        if hip_version > Version('6.2.41133') and hip_version < Version('6.3.00000'):
            cc_flag += ["-mllvm", "-amdgpu-coerce-illegal-types=1"]

        extra_compile_args = {
            "cxx": ["-O3", "-std=c++20"] + ck_framework_flags + generator_flag + maybe_hipify_v2_flag,
            "nvcc": cc_flag + generator_flag + maybe_hipify_v2_flag,
        }

        include_dirs = [
            Path(this_dir) / "csrc" / "composable_kernel" / "include",
            Path(this_dir) / "csrc" / "composable_kernel" / "library" / "include",
            Path(this_dir) / "csrc" / "composable_kernel" / "example" / "ck_tile" / "01_fmha",
        ]

        ext_modules.append(
            CUDAExtension(
                name="flash_attn_2_cuda",
                sources=renamed_sources,
                extra_compile_args=extra_compile_args,
                include_dirs=include_dirs,
            )
        )


def get_package_version():
    with open(Path(this_dir) / "flash_attn" / "__init__.py", "r") as f:
        version_match = re.search(r"^__version__\s*=\s*(.*)$", f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))
    local_version = os.environ.get("FLASH_ATTN_LOCAL_VERSION")
    if local_version:
        return f"{public_version}+{local_version}"
    else:
        return str(public_version)


def get_wheel_url():
    torch_version_raw = parse(torch.__version__)
    python_version = f"cp{sys.version_info.major}{sys.version_info.minor}"
    platform_name = get_platform()
    flash_version = get_package_version()
    torch_version = f"{torch_version_raw.major}.{torch_version_raw.minor}"
    cxx11_abi = str(torch._C._GLIBCXX_USE_CXX11_ABI).upper()

    if IS_ROCM:
        torch_hip_version = get_hip_version()
        hip_version = f"{torch_hip_version.major}{torch_hip_version.minor}"
        wheel_filename = f"{PACKAGE_NAME}-{flash_version}+rocm{hip_version}torch{torch_version}cxx11abi{cxx11_abi}-{python_version}-{python_version}-{platform_name}.whl"
    else:
        # Determine the version numbers that will be used to determine the correct wheel
        # We're using the CUDA version used to build torch, not the one currently installed
        # _, cuda_version_raw = get_cuda_bare_metal_version(CUDA_HOME)
        torch_cuda_version = parse(torch.version.cuda)
        # For CUDA 11 we compile for 11.8, for CUDA 12 for 12.3, and for CUDA 13 for 13.0
        # to save CI time. Minor versions should be compatible.
        if torch_cuda_version.major == 11:
            torch_cuda_version = parse("11.8")
        elif torch_cuda_version.major == 12:
            torch_cuda_version = parse("12.3")
        else:
            torch_cuda_version = parse("13.0")
        # cuda_version = f"{cuda_version_raw.major}{cuda_version_raw.minor}"
        cuda_version = f"{torch_cuda_version.major}"

        # Determine wheel URL based on CUDA version, torch version, python version and OS
        wheel_filename = f"{PACKAGE_NAME}-{flash_version}+cu{cuda_version}torch{torch_version}cxx11abi{cxx11_abi}-{python_version}-{python_version}-{platform_name}.whl"

    wheel_url = BASE_WHEEL_URL.format(tag_name=f"v{flash_version}", wheel_name=wheel_filename)

    return wheel_url, wheel_filename


class CachedWheelsCommand(_bdist_wheel):
    """
    The CachedWheelsCommand plugs into the default bdist wheel, which is ran by pip when it cannot
    find an existing wheel (which is currently the case for all flash attention installs). We use
    the environment parameters to detect whether there is already a pre-built version of a compatible
    wheel available and short-circuits the standard full build pipeline.
    """

    def run(self):
        if FORCE_BUILD:
            return super().run()

        wheel_url, wheel_filename = get_wheel_url()
        print("Guessing wheel URL: ", wheel_url)
        try:
            urllib.request.urlretrieve(wheel_url, wheel_filename)

            # Make the archive
            # Lifted from the root wheel processing command
            # https://github.com/pypa/wheel/blob/cf71108ff9f6ffc36978069acb28824b44ae028e/src/wheel/bdist_wheel.py#LL381C9-L381C85
            if not os.path.exists(self.dist_dir):
                os.makedirs(self.dist_dir)

            impl_tag, abi_tag, plat_tag = self.get_tag()
            archive_basename = f"{self.wheel_dist_name}-{impl_tag}-{abi_tag}-{plat_tag}"

            wheel_path = os.path.join(self.dist_dir, archive_basename + ".whl")
            print("Raw wheel path", wheel_path)
            os.rename(wheel_filename, wheel_path)
        except (urllib.error.HTTPError, urllib.error.URLError):
            print("Precompiled wheel not found. Building from source...")
            # If the wheel could not be downloaded, build from source
            super().run()


class NinjaBuildExtension(BuildExtension):
    def __init__(self, *args, **kwargs) -> None:
        # do not override env MAX_JOBS if already exists
        if not os.environ.get("MAX_JOBS"):
            import psutil

            nvcc_threads = max(1, int(NVCC_THREADS))

            # calculate the maximum allowed NUM_JOBS based on cores
            max_num_jobs_cores = max(1, os.cpu_count() // 2)

            # calculate the maximum allowed NUM_JOBS based on free memory
            free_memory_gb = psutil.virtual_memory().available / (1024 ** 3)  # free memory in GB
            # Assume worst-case peak observed memory usage of ~5GB per NVCC thread.
            # Limit: peak_threads = max_jobs * nvcc_threads and peak_threads * 5GB <= free_memory.
            max_num_jobs_memory = max(1, int(free_memory_gb / (5 * nvcc_threads)))

            # pick lower value of jobs based on cores vs memory metric to minimize oom and swap usage during compilation
            max_jobs = max(1, min(max_num_jobs_cores, max_num_jobs_memory))
            print(
                f"Auto set MAX_JOBS to `{max_jobs}`, NVCC_THREADS to `{nvcc_threads}`. "
                "If you see memory pressure, please use a lower `MAX_JOBS=N` or `NVCC_THREADS=N` value."
            )
            os.environ["MAX_JOBS"] = str(max_jobs)

        super().__init__(*args, **kwargs)

    def build_extension(self, ext) -> None:
        # Match CK's per-instance scheduling options (fmha_fwd_source_flags.cmake).
        # LSE-producing pingpong instances must keep the default scheduling mode.
        ck_expert_sources = re.compile(
            r"^fmha_fwd_d(64|128|192)_(fp16|bf16)_.*_qr_tdm_"
            r"(sched|pingpong_.*_nlse)(_.*)?_gfx125\.(cu|hip)$"
        )
        expert_sources = sorted(
            source for source in ext.sources
            if IS_ROCM and ROCM_BACKEND == "ck"
            and ck_expert_sources.match(Path(source).name)
        )
        if expert_sources:
            # BuildExtension has configured the HIP compiler before this hook.
            # Keep this group's objects and Ninja cache separate from sources
            # that use the default scheduling mode.
            expert_args = copy.deepcopy(ext.extra_compile_args)
            expert_args["nvcc"] += ["-mllvm", "-amdgpu-expert-scheduling-mode"]
            expert_objects = self.compiler.compile(
                expert_sources,
                output_dir=os.path.join(self.build_temp, ext.name, "ck_expert"),
                macros=ext.define_macros + [(name,) for name in ext.undef_macros],
                include_dirs=ext.include_dirs,
                debug=self.debug,
                extra_postargs=expert_args,
                depends=ext.depends,
            )
            # Preserve the extension's source list for packaging. Let setuptools
            # compile the remaining sources and link both groups together.
            ext = copy.copy(ext)
            ext.sources = [source for source in ext.sources if source not in expert_sources]
            ext.extra_objects = list(ext.extra_objects or []) + expert_objects
            # Relink when an expert object changes, including non-Ninja builds.
            ext.depends = list(ext.depends or []) + expert_objects
        super().build_extension(ext)

    def build_extensions(self) -> None:
        original_spawn = None
        if sys.platform == "win32" and self.compiler.compiler_type == "msvc":
            original_spawn = self.compiler.spawn

            def spawn(cmd):
                if not cmd or Path(str(cmd[0])).name.lower() != "link.exe":
                    return original_spawn(cmd)
                cmd = [str(arg) for arg in cmd]
                if len(subprocess.list2cmdline(cmd)) <= 32767:
                    return original_spawn(cmd)
                # Temporary workaround adapted from https://github.com/pypa/distutils/pull/406
                # until setuptools/distutils ships response-file handling for long MSVC links.
                with tempfile.TemporaryDirectory() as tmpdir:
                    rsp_path = Path(tmpdir) / "cmdline.txt"
                    rsp_path.write_text(
                        "\n".join(subprocess.list2cmdline([arg]) for arg in cmd[1:]) + "\n",
                        encoding="ascii",
                    )
                    return original_spawn([cmd[0], f"@{rsp_path}"])

            self.compiler.spawn = spawn

        try:
            super().build_extensions()
        finally:
            if original_spawn is not None:
                self.compiler.spawn = original_spawn


# Build install_requires based on platform
if ROCM_BACKEND in ("aiter", "triton"):
    # Note: torch is excluded because pip resolves it to CUDA PyTorch from PyPI, overwriting any pre-installed ROCm PyTorch. Users must have torch installed.
    install_requires = [
        "einops",
        "triton>=3.6.0" if sys.platform != "win32" else "triton-windows>=3.6.0",
    ]
    if ROCM_BACKEND == "aiter":
        install_requires.append("pyyaml")
else:
    install_requires = [
        "torch",
        "einops",
    ]

setup(
    name=PACKAGE_NAME,
    version=get_package_version(),
    packages=find_packages(
        exclude=(
            "build",
            "csrc",
            "include",
            "tests",
            "dist",
            "docs",
            "benchmarks",
            "flash_attn.egg-info",
            "flash_attn.cute",
            "flash_attn.cute.*",
        )
    ),
    author="Tri Dao",
    author_email="tri@tridao.me",
    description="Flash Attention: Fast and Memory-Efficient Exact Attention",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Dao-AILab/flash-attention",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: BSD License",
        "Operating System :: Unix",
    ],
    ext_modules=ext_modules,
    cmdclass={"bdist_wheel": CachedWheelsCommand, "build_ext": NinjaBuildExtension}
    if ext_modules
    else {
        "bdist_wheel": CachedWheelsCommand,
    },
    python_requires=">=3.9",
    install_requires=install_requires,
    setup_requires=[
        "packaging",
        "psutil",
        "ninja",
    ],
)
