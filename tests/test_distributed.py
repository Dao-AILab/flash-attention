import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flash_attn.utils.distributed import all_reduce

WORLD_SIZE = 2


def _check_all_reduce_does_not_mutate_input(rank, init_file, values):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE
    )
    try:
        value = values[rank]
        # Contiguous input: `.contiguous()` in all_reduce_raw is a no-op, so this is
        # the case that used to overwrite the caller's tensor.
        contiguous = torch.tensor([value], requires_grad=True)
        # Non-contiguous control: the raw op already copies this input.
        strided = torch.tensor([value, -1.0])[::2].detach().requires_grad_(True)

        for x in (contiguous, strided):
            sibling = x * x
            reduced = all_reduce(x, dist.group.WORLD)
            (sibling.sum() + reduced.sum()).backward()

            # d(x^2)/dx = 2x, d(sum(all_reduce(x)))/dx = 1.
            torch.testing.assert_close(x.grad, torch.tensor([2.0 * value + 1.0]))
            assert x.item() == value, "all_reduce mutated its autograd input"

        assert contiguous.item() == values[rank]
        assert strided.item() == values[rank]
    finally:
        dist.destroy_process_group()


def test_all_reduce_autograd_does_not_mutate_input():
    values = (1.0, 3.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        mp.spawn(
            _check_all_reduce_does_not_mutate_input,
            args=(os.path.join(tmpdir, "shared"), values),
            nprocs=WORLD_SIZE,
            join=True,
        )
