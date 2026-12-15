# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the brute-force traversal verifier reference.

Traversal draws one token per depth from the fully processed target
distribution at the current row, descends iff it is a child of the current
node, and otherwise emits it and stops. These tests pin greedy behaviour, the
leaf-bonus path and the anchor-only case.
"""

import torch

from tests.v1.worker.gpu.spec_decode.tree.reference_verifier import (
    tree_verify_reference,
)


def _row_logits(argmax_token: int, vocab: int) -> torch.Tensor:
    """One-hot-ish row whose raw (and processed) argmax is ``argmax_token``."""
    logits = torch.zeros(vocab)
    logits[argmax_token] = 10.0
    return logits


def test_traversal_greedy_chain_then_mismatch():
    """Anchor -> token5 -> token9, then the argmax is not a child: exactly two
    tokens accepted, the mismatch token (== argmax at T=0) is emitted."""
    vocab = 256
    target_logits = torch.stack(
        [
            _row_logits(5, vocab),
            _row_logits(9, vocab),
            _row_logits(42, vocab),
            torch.zeros(vocab),
        ]
    )
    token_ids = torch.tensor([5, 9])
    parents = torch.tensor([-1, 0])

    out, num_accepted = tree_verify_reference(target_logits, token_ids, parents)

    assert num_accepted == 2
    assert out == [5, 9, 42]


def test_traversal_bonus_via_leaf():
    """A fully accepted chain exhausts the tree at a leaf; the same step emits
    the bonus token (== argmax of the leaf's processed row), no separate bonus
    path and no extra count."""
    vocab = 128
    target_logits = torch.stack(
        [
            _row_logits(5, vocab),
            _row_logits(9, vocab),
            _row_logits(13, vocab),
            _row_logits(88, vocab),
        ]
    )
    token_ids = torch.tensor([5, 9, 13])
    parents = torch.tensor([-1, 0, 1])

    out, num_accepted = tree_verify_reference(target_logits, token_ids, parents)

    assert num_accepted == 3
    assert out == [5, 9, 13, 88]


def test_traversal_anchor_only_emits_single():
    """An empty tree (no expanded children anywhere) emits one token at the
    anchor row with zero accepted."""
    vocab = 32
    target_logits = torch.stack([_row_logits(3, vocab)])
    out, num_accepted = tree_verify_reference(
        target_logits,
        torch.tensor([], dtype=torch.long),
        torch.tensor([], dtype=torch.long),
    )
    assert num_accepted == 0
    assert out == [3]
