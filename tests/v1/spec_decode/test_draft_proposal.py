# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The drafter-proposal interface used by alternative verification paths."""

import torch

from vllm.v1.worker.gpu.spec_decode.proposal import (
    CandidateHeadProposal,
    DraftProposal,
    LazyDraftProposal,
)


def test_draft_proposal_offers_top_k_marginals():
    logits = torch.tensor([[[0.0, 3.0, 1.0, 2.0], [5.0, 4.0, 0.0, 1.0]]])
    proposal = DraftProposal(logits)

    ids, values = proposal.candidates(2)

    assert ids.tolist() == [[[1, 3], [0, 1]]]
    assert values.tolist() == [[[3.0, 2.0], [5.0, 4.0]]]
    assert proposal.conditional(ids) is None


def test_lazy_draft_proposal_defers_logits():
    calls = 0

    def logits_fn() -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.zeros(1, 2, 4)

    hidden = torch.zeros(1, 2, 8)
    proposal = LazyDraftProposal(hidden, logits_fn)

    assert calls == 0
    assert proposal.num_positions == 2
    assert proposal.position_hidden() is hidden
    assert proposal.marginal_logits().shape == (1, 2, 4)
    assert proposal.marginal_logits().shape == (1, 2, 4)
    assert calls == 1


def test_candidate_head_proposal_exposes_edges():
    ids = torch.tensor([[[1, 2], [3, 4]]])
    scores = torch.arange(8, dtype=torch.float32).view(1, 2, 2, 2)
    proposal = CandidateHeadProposal(ids, scores)

    got_ids, got_values = proposal.candidates(2)

    assert torch.equal(got_ids, ids)
    assert torch.equal(got_values, scores[:, :, 0])
    assert torch.equal(proposal.conditional(ids), scores)
    assert proposal.marginal_logits() is None
