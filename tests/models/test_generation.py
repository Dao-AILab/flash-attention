from types import SimpleNamespace

import pytest
import torch

from flash_attn.utils.generation import decode_speculative


@pytest.mark.parametrize("max_length", [8, 9, 11])
def test_speculative_decoding_respects_max_length(max_length):
    # Identical greedy models accept every draft token. After the first round
    # the sequence has seven tokens, but the draft cache is one token behind.
    def model(input_ids, num_last_tokens, **kwargs):
        logits = torch.tensor([0.0, 1.0]).expand(1, num_last_tokens, 2)
        return SimpleNamespace(logits=logits)

    prompt = torch.zeros((1, 3), dtype=torch.long)
    out = decode_speculative(prompt, model, model, max_length=max_length, speculative_lookahead=3)

    assert out.sequences.shape == (1, max_length)
    assert out.scores.shape == (1, max_length - prompt.shape[1], 2)
