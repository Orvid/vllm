# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeDraft: per-request tree node SoA plus a torch reference builder."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.outputs import StashedTree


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
    per-step consumers (verify-row rewrite, FA4 mask staging, verifier, KV
    compaction) work on whole-batch tensors instead of per-request slices.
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
    # Per-request views (``None`` = no tree), for the non-batched consumers.
    drafts: "list[TreeDraft | None]"

    @property
    def uniform_width(self) -> int | None:
        """The shared width when every request carries a tree of the same
        width (the uniform ``1 + B`` decode), else ``None``."""
        w = self.widths_np
        if w.size and w[0] > 0 and bool((w == w[0]).all()):
            return int(w[0])
        return None

    @classmethod
    def from_store(
        cls,
        store: torch.Tensor,
        idx_mapping: torch.Tensor,
        widths: np.ndarray,
    ) -> "TreeBatch":
        """Gather a batch from the device tree store.

        Args:
            store: ``[max_num_reqs, 4 * B + 1]`` packed rows per request state
                (tokens | depths | parents | words | num_nodes).
            idx_mapping: ``[R]`` batch -> request-state index.
            widths: ``[R]`` scheduled tree width per request (0 = no tree);
                a width below the drafted node count keeps the tree's first
                ``width`` nodes.

        """
        B = (store.shape[1] - 1) // 4
        rows = store.index_select(0, idx_mapping)
        widths = widths.astype(np.int64)
        W = int(widths.max())
        widths_t = async_tensor_h2d(widths, device=store.device)
        num_nodes = torch.minimum(rows[:, 4 * B], widths_t)
        token_ids = rows[:, :W]
        depths = rows[:, B : B + W]
        parents = rows[:, 2 * B : 2 * B + W]
        words = rows[:, 3 * B : 3 * B + W]
        arena = torch.arange(W, device=store.device).expand(rows.shape[0], W)
        drafts: list[TreeDraft | None] = []
        for r, n in enumerate(widths.tolist()):
            if n == 0:
                drafts.append(None)
                continue
            drafts.append(
                TreeDraft(
                    token_ids=token_ids[r, :n],
                    depths=depths[r, :n],
                    parents=parents[r, :n],
                    arena=arena[r, :n],
                    words=words[r, :n],
                    num_nodes=num_nodes[r : r + 1],
                )
            )
        return cls(
            token_ids=token_ids,
            depths=depths,
            parents=parents,
            arena=arena,
            words=words,
            num_nodes=num_nodes,
            widths=widths_t,
            widths_np=widths,
            drafts=drafts,
        )

    @classmethod
    def from_stashed(
        cls,
        stashed: "Sequence[StashedTree | None]",
        device: str | torch.device,
    ) -> "TreeBatch | None":
        """Upload ``[R]`` per-request ``StashedTree`` (batch order), or
        ``None`` when no request carries a tree."""
        R = len(stashed)
        widths = np.fromiter(
            (len(s.token_ids) if s is not None else 0 for s in stashed),
            dtype=np.int64,
            count=R,
        )
        W = int(widths.max()) if R else 0
        if W == 0:
            return None
        # One flat int64 upload: [5, R, W] fields, then [R] num_nodes and
        # [R] widths.
        flat = np.zeros(5 * R * W + 2 * R, dtype=np.int64)
        fields = flat[: 5 * R * W].reshape(5, R, W)
        fields[2] = -2
        nn = flat[5 * R * W : 5 * R * W + R]
        flat[5 * R * W + R :] = widths
        has_nn = np.zeros(R, dtype=bool)
        for r, s in enumerate(stashed):
            if s is None:
                continue
            n = widths[r]
            fields[0, r, :n] = s.token_ids
            # The slim carry keeps only tokens + parents; re-derive the
            # depths (parent-following) and zero the words.
            for i, p in enumerate(s.parents):
                fields[1, r, i] = fields[1, r, p] + 1 if p >= 0 else 1
            fields[2, r, :n] = s.parents
            fields[3, r, :n] = np.arange(n)
            nn[r] = n
        flat_t = async_tensor_h2d(flat, device=device)
        fields_t = flat_t[: 5 * R * W].view(5, R, W)
        nn_t = flat_t[5 * R * W : 5 * R * W + R]
        nn32 = nn_t.to(torch.int32)
        drafts: list[TreeDraft | None] = []
        for r in range(R):
            n = int(widths[r])
            if n == 0:
                drafts.append(None)
                continue
            drafts.append(
                TreeDraft(
                    token_ids=fields_t[0, r, :n],
                    depths=fields_t[1, r, :n],
                    parents=fields_t[2, r, :n],
                    arena=fields_t[3, r, :n],
                    words=fields_t[4, r, :n],
                    num_nodes=nn32[r : r + 1] if has_nn[r] else None,
                )
            )
        return cls(
            token_ids=fields_t[0],
            depths=fields_t[1],
            parents=fields_t[2],
            arena=fields_t[3],
            words=fields_t[4],
            num_nodes=nn_t,
            widths=flat_t[5 * R * W + R :],
            widths_np=widths,
            drafts=drafts,
        )


