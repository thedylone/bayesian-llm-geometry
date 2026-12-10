"""Tests for src.data.extract and prompt template consistency."""

from types import SimpleNamespace

import numpy as np
import torch

from scripts.config import CONCEPTS
from src.data.extract import extract_residual_stream


class WordTokenizer:
    """One token per word; ' word' and 'word' are distinct tokens, as in
    BPE tokenisers, and token 1 begins every prompt."""

    pad_token_id = None
    eos_token_id = 0

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False):
        ids = []
        spaced = text.startswith(" ")
        for i, word in enumerate(text.strip(" ").split(" ")):
            key = " " + word if i > 0 or spaced else word
            ids.append(self.vocab.setdefault(key, len(self.vocab) + 2))
        return ([1] if add_special_tokens else []) + ids

    def __call__(self, text, return_tensors, add_special_tokens):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": torch.tensor([ids])}


class CausalModel:
    """Stand-in causal model whose hidden state at position i of layer l
    depends only on unmasked tokens <= i."""

    def __init__(self, d=4, layers=3):
        g = torch.Generator().manual_seed(0)
        self.embed = torch.randn(64, d, generator=g, dtype=torch.float64)
        self.layers = layers
        self.calls = 0

    def __call__(self, input_ids, attention_mask, **kwargs):
        self.calls += 1
        x = self.embed[input_ids] * attention_mask[..., None]
        h = x.cumsum(dim=1)
        hidden = tuple(layer * h for layer in range(self.layers + 1))
        return SimpleNamespace(hidden_states=hidden)


def test_batched_extraction_matches_one_prompt_at_a_time():
    prompts = [
        "Today is Monday.",
        "The meeting is scheduled for Tuesday.",
        "Nothing here.",
        "We always have dinner together on Friday.",
        "Classes resume on Sunday.",
    ]
    words = ["Monday.", "Tuesday.", "Wednesday.", "Friday.", "Sunday."]
    tokenizer = WordTokenizer()
    results = {}
    calls = {1: 4, 3: 2, 8: 1}
    for batch_size in (1, 3, 8):
        model = CausalModel()
        results[batch_size] = extract_residual_stream(
            model,
            tokenizer,
            prompts,
            words,
            template_ids=[0, 1, 2, 3, 4],
            layer=2,
            batch_size=batch_size,
            device="cpu",
        )
        assert model.calls == calls[batch_size]

    activations, kept, template_ids, indices = results[1]
    assert kept == ["Monday.", "Tuesday.", "Friday.", "Sunday."]
    assert template_ids == indices == [0, 1, 3, 4]
    for batch_size in (3, 8):
        np.testing.assert_array_equal(results[batch_size][0], activations)
        assert results[batch_size][1:] == (kept, template_ids, indices)

    model = CausalModel()
    ids = torch.tensor(tokenizer.encode(prompts[0], add_special_tokens=True))
    expected = 2 * model.embed[ids].sum(dim=0)
    np.testing.assert_allclose(activations[0], expected.numpy(), rtol=1e-6)


def test_all_concept_templates_place_target_mid_sentence():
    for name, concept in CONCEPTS.items():
        for template in concept["templates"]:
            assert not template.startswith("{"), (
                f"{name} template starts with placeholder: {template!r}"
            )
