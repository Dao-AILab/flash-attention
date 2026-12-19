"""Host unit tests for opt-in prescaled FP16 TMA dQ accumulation on SM100."""

import cutlass
import pytest
from flash_attn.cute import copy_utils
from flash_attn.cute.bwd_accum_tile import AccumTileOrder
from flash_attn.cute.flash_bwd_postprocess import FlashAttentionBackwardPostprocess
from flash_attn.cute.flash_bwd_preprocess import FlashAttentionBackwardPreprocess


def test_fp16_dq_accum_helper_and_postprocess_config():
    """Verify FP16 dQ accumulation copy helper and postprocess dtype configuration."""
    assert hasattr(copy_utils, "cpasync_reduce_bulk_add_f16")
    pre = FlashAttentionBackwardPreprocess(
        cutlass.BFloat16, 128, 128, 128, dqaccum_dtype=cutlass.Float16
    )
    assert pre.dqaccum_dtype is cutlass.Float16
    post_2cta = FlashAttentionBackwardPostprocess(
        cutlass.BFloat16,
        128,
        arch=100,
        tile_m=128,
        num_threads=128,
        use_2cta_instrs=True,
        accum_order=AccumTileOrder.TMEM_FRAG_2CTA,
        dqaccum_dtype=cutlass.Float16,
    )
    assert post_2cta.dqaccum_dtype is cutlass.Float16
    post_1cta = FlashAttentionBackwardPostprocess(
        cutlass.BFloat16,
        64,
        arch=100,
        tile_m=128,
        num_threads=128,
        use_2cta_instrs=False,
        accum_order=AccumTileOrder.TMEM_FRAG_1CTA,
        dqaccum_dtype=cutlass.Float16,
    )
    assert post_1cta.dqaccum_dtype is cutlass.Float16
    with pytest.raises(AssertionError, match="SM100/SM110"):
        FlashAttentionBackwardPostprocess(
            cutlass.BFloat16,
            128,
            arch=90,
            tile_m=128,
            num_threads=128,
            dqaccum_dtype=cutlass.Float16,
        )
