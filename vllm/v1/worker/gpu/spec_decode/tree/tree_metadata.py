# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeDraft: per-request tree node SoA plus batched TreeBatch forms."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TreeDraft:
    # All shape (B,), int64, cuda.
    token_ids: torch.Tensor
    depths: torch.Tensor
    parents: torch.Tensor  # parent arena index; root's parent = -1
    arena: torch.Tensor  # == arange(B); kept for clarity
    words: torch.Tensor  # uint64 ancestor-or-self bitmask over arena
    # Live node count, shape (R,) integer cuda (batched builder / carry only).
    num_nodes: torch.Tensor | None = None


@dataclass
class TreeBatch:
    """A step's trees as batched ``[R, W]`` device tensors.

    One non-blocking host->device upload carries every request's tree, so the
    per-step consumers (verify-row rewrite, verifier, KV compaction) work on
    whole-batch tensors instead of per-request slices.
    Rows of requests without a tree are inert: zero width, zero ``num_nodes``,
    parents ``-2`` and zero words.
    """

    token_ids: torch.Tensor  # [R, W] int64
    depths: torch.Tensor  # [R, W] int64
    parents: torch.Tensor  # [R, W] int64
    arena: torch.Tensor  # [R, W] int64
    words: torch.Tensor  # [R, W] int64
    # [R] int64 live node count (clamped to the width; 0 = no tree).
    num_nodes: torch.Tensor
    # [R] int64 scheduled tree width (0 = no tree), and its host mirror.
    widths: torch.Tensor
    widths_np: np.ndarray
