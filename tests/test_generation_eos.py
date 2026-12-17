from types import SimpleNamespace

import pytest
import torch

from flash_attn.utils.generation import GenerationMixin


class TransitionModel(torch.nn.Module, GenerationMixin):
    """A tiny autoregressive model whose logits depend on the last input token."""

    def __init__(self):
        super().__init__()
        self.transitions = torch.nn.Embedding(10, 10)
        with torch.no_grad():
            self.transitions.weight.fill_(-torch.inf)
            # 1 -> EOS; 2 -> 3 -> EOS; EOS -> 4 -> 4; 5 -> EOS; 6 -> 6.
            next_tokens = torch.tensor([0, 9, 3, 9, 4, 9, 6, 7, 8, 4])
            self.transitions.weight[torch.arange(10), next_tokens] = 0

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {}

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.transitions(input_ids[:, -1:]))


@pytest.mark.parametrize("top_k", [1, 2])
def test_generate_stops_rows_independently(top_k):
    output = TransitionModel().generate(
        torch.tensor([[1], [2]]),
        max_length=6,
        eos_token_id=9,
        top_k=top_k,
        return_dict_in_generate=True,
        output_scores=True,
    )
    assert output.sequences.tolist() == [[1, 9, 9], [2, 3, 9]]
    assert len(output.scores) == 2
    assert output.scores[1].argmax(dim=-1).tolist() == [4, 9]


@pytest.mark.parametrize(
    "input_ids,eos_token_id,expected",
    [
        ([[1], [5]], 9, [[1, 9], [5, 9]]),
        ([[1], [6]], 9, [[1, 9, 9, 9], [6, 6, 6, 6]]),
        ([[6], [7]], 9, [[6, 6, 6, 6], [7, 7, 7, 7]]),
        ([[1], [2]], None, [[1, 9, 4, 4], [2, 3, 9, 4]]),
        ([[9], [2]], 9, [[9, 4, 4, 4], [2, 3, 9, 9]]),
        ([[1]], 9, [[1, 9]]),
    ],
)
def test_generate_eos_boundaries(input_ids, eos_token_id, expected):
    sequences = TransitionModel().generate(
        torch.tensor(input_ids),
        max_length=4,
        eos_token_id=eos_token_id,
        output_scores=True,
    )
    assert sequences.tolist() == expected


def test_generate_preserves_teacher_tokens_until_each_row_finishes():
    sequences = TransitionModel().generate(
        torch.tensor([[1], [2]]),
        max_length=6,
        eos_token_id=9,
        teacher_outputs=torch.tensor([[1, 9, 4], [2, 3, 9]]),
        output_scores=True,
    )
    assert sequences.tolist() == [[1, 9, 9], [2, 3, 9]]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graph requires a CUDA device"
)
def test_generate_eos_cuda_graph_matches_eager():
    model = TransitionModel().cuda()
    input_ids = torch.tensor([[1], [2]], device="cuda")
    kwargs = {
        "max_length": 6,
        "eos_token_id": 9,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    eager = model.generate(input_ids, **kwargs)
    captured = model.generate(input_ids, cg=True, **kwargs)
    assert (
        captured.sequences.tolist()
        == eager.sequences.tolist()
        == [[1, 9, 9], [2, 3, 9]]
    )
    torch.testing.assert_close(torch.stack(captured.scores), torch.stack(eager.scores))
