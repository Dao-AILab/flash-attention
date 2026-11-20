"""Flash Attention CUTE (CUDA Template Engine) implementation."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("fa4")
except PackageNotFoundError:
    __version__ = "0.0.0"

# Kernels here write `if const_expr(a) and <dynamic>:`. QuACK folds the leading const_expr
# of such tests (quack-kernels >= 0.6.2); newer QuACK does so only in packages that set this flag.
__quack_mixed_constexpr_if__ = True

from .interface import (
    BlockScales,
    TensorwiseScales,
    flash_attn_func,
    flash_attn_varlen_func,
)
from .mxfp8_attention import mxfp8_attn_func

__all__ = [
    "BlockScales",
    "TensorwiseScales",
    "flash_attn_func",
    "flash_attn_varlen_func",
    "mxfp8_attn_func",
]
