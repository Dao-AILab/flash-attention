import torch

from flash_attn.utils.generation import (
    modify_logits_for_top_p_filtering,
    sample_speculative,
)


def test_top_p_filtering_accepts_3d_logits():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 8)
    expected = logits.clone()

    sorted_logits, sorted_indices = torch.sort(expected, descending=False)
    cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    to_remove = cumulative_probs <= 0.5
    indices_to_remove = to_remove.scatter(-1, sorted_indices, to_remove)
    expected.masked_fill_(indices_to_remove, float("-inf"))

    modify_logits_for_top_p_filtering(logits, 0.5)
    torch.testing.assert_close(logits, expected, equal_nan=True)


def test_sample_speculative_keeps_other_rows_accepted_tokens():
    torch.manual_seed(0)
    batch, seqlen, vocab = 2, 3, 8
    draft_ids = torch.tensor([[2, 3, 4], [2, 3, 4]])

    # One-hot draft distributions make every draft token equally "confident".
    logits_draft = torch.full((batch, seqlen, vocab), -100.0)
    logits_draft.scatter_(-1, draft_ids.unsqueeze(-1), 100.0)

    logits = torch.full((batch, seqlen + 1, vocab), -100.0)
    # Row 0 rejects at position 0: target puts no mass on the draft token 2.
    logits[0, 0, 5] = 100.0
    # Row 1 accepts all draft tokens.
    logits[1, :seqlen].scatter_(-1, draft_ids[1].unsqueeze(-1), 100.0)
    # Bonus token is always 7, so the resampled token is deterministic.
    logits[:, seqlen, 7] = 100.0

    tokens, num_generated = sample_speculative(
        logits, logits_draft, draft_ids, top_k=0, top_p=0.0
    )

    assert num_generated.tolist() == [1, seqlen + 1]
    # Row 0 resamples at position 0; its bonus slot stays zero.
    assert tokens[0, 0].item() in (5, 7)
    assert tokens[0, 1:].tolist() == [3, 4, 0]
    # Row 1 must keep its own accepted draft token at position 0.
    assert tokens[1].tolist() == [2, 3, 4, 7]
