# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The drafter-proposal interface used by the forward/sample split."""

import torch

from vllm.v1.worker.gpu.spec_decode.proposal import (
    CandidateHeadProposal,
    DraftProposal,
)


def test_draft_proposal_carries_position_hidden():
    hidden = torch.zeros(1, 2, 8)
    proposal = DraftProposal(hidden)

    assert proposal.num_positions == 2
    assert proposal.position_hidden() is hidden


def test_candidate_head_proposal_carries_ids_and_scores():
    ids = torch.tensor([[[1, 2], [3, 4]]])
    scores = torch.arange(8, dtype=torch.float32).view(1, 2, 2, 2)
    proposal = CandidateHeadProposal(ids, scores)

    assert proposal.num_positions == 2
    assert torch.equal(proposal.ids, ids)
    assert torch.equal(proposal.scores, scores)
