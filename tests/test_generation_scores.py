import weakref
from types import SimpleNamespace

import pytest
import torch

from flash_attn.utils import generation


class TinyDecoder(generation.GenerationMixin):
    def __call__(self, input_ids, **kwargs):
        next_id = (input_ids[:, -1:] + 1) % 5
        return SimpleNamespace(logits=torch.nn.functional.one_hot(next_id, 5).float())


@pytest.mark.parametrize("output_scores", [False, True])
def test_tensor_generation_releases_logits(monkeypatch, output_scores):
    refs = []
    sample = generation.sample

    def observe(logits, **kwargs):
        assert all(ref() is None for ref in refs)
        refs.append(weakref.ref(logits))
        return sample(logits, **kwargs)

    monkeypatch.setattr(generation, "sample", observe)
    ids = torch.tensor([[1], [4]])
    result = TinyDecoder().generate(ids, max_length=6, output_scores=output_scores)
    assert result.tolist() == [[1, 2, 3, 4, 0, 1], [4, 0, 1, 2, 3, 4]]
    assert len(refs) == 5


def test_decode_preserves_requested_scores():
    ids = torch.tensor([[1], [4]])
    model = TinyDecoder()
    direct = generation.decode(ids, model, max_length=6)
    result = model.generate(ids, max_length=6, return_dict_in_generate=True, output_scores=True)
    assert len(result.scores) == len(direct.scores) == 5
    torch.testing.assert_close(result.scores, direct.scores)
    torch.testing.assert_close(torch.stack(result.scores, 1).argmax(-1), result.sequences[:, 1:])
    compact = generation.decode(ids, model, max_length=6, output_scores=False)
    assert compact.scores is None
    torch.testing.assert_close(compact.sequences, result.sequences)
