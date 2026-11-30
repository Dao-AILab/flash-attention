from itertools import islice

import torch

from src.datamodules.fault_tolerant_sampler import RandomFaultTolerantSampler


def test_random_sampler_checkpoint_boundaries():
    def sampler():
        return RandomFaultTolerantSampler(range(20), generator=torch.Generator().manual_seed(42))

    for consumed in (0, 5, 20):
        original = sampler()
        iterator = iter(original)
        if consumed == 20:
            list(iterator)
        else:
            list(islice(iterator, consumed))
        restored = sampler()
        restored.load_state_dict(original.state_dict())
        resumed = sampler()
        resumed.load_state_dict(restored.state_dict())
        expected = list(original) if consumed == 20 else list(iterator)
        assert list(resumed) == expected
