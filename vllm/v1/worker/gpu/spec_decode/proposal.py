# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What a parallel drafter knows about one step's draft positions.

A drafter that proposes its whole block at once hands the chain sampler a
proposal describing where its draft positions live; the forward/sample split
that produces it is behavior-preserving.
"""

import torch


class DraftProposal:
    """A drafter's per-position rows.

    Args:
        hidden: ``[R, S, H]`` the drafter's hidden state per draft position,
            if it has one.

    """

    def __init__(self, hidden: torch.Tensor | None = None):
        self._hidden = hidden

    @property
    def num_positions(self) -> int:
        hidden = self._hidden
        assert hidden is not None
        return hidden.shape[1]

    def position_hidden(self) -> torch.Tensor | None:
        """``[R, S, H]`` the drafter's hidden state per draft position, or
        ``None``."""
        return self._hidden


class CandidateHeadProposal(DraftProposal):
    """A drafter whose candidate head fixes its candidates.

    Args:
        ids: ``[R, S, K]`` the head's candidates.
        scores: ``[R, S, K, K]`` conditional logits between them.
        hidden: ``[R, S, H]`` the drafter's hidden state per draft position,
            if it has one.

    """

    def __init__(
        self,
        ids: torch.Tensor,
        scores: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ):
        super().__init__(hidden)
        self._ids = ids
        self._scores = scores

    @property
    def num_positions(self) -> int:
        return self._ids.shape[1]

    @property
    def ids(self) -> torch.Tensor:
        """``[R, S, K]`` the head's candidates."""
        return self._ids

    @property
    def scores(self) -> torch.Tensor:
        """``[R, S, K, K]`` conditional logits between the candidates."""
        return self._scores
