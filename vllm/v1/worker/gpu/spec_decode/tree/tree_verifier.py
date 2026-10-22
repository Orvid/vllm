# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch TreeVerifier for tree speculative decoding.

Implements TRAVERSAL (not rejection) verification, vectorized across requests:
at the current node, draw ONE token from the fully processed target distribution
at the current row; descend iff it is a child of the current node in the tree;
otherwise emit it and stop. The SAME rule emits the bonus token at a leaf after
a fully accepted path — there is no separate greedy or bonus rule and no second
draw at any depth, and the drafter's probability buffers are never read.

Conventions mirror the test-tree oracle ``tests/.../reference_verifier.py``
(``tree_verify_reference``, kept as test material) exactly:

* ``target_logits`` is ``[num_reqs, 1 + B, vocab]`` in verify-layout order: row
  0 is the anchor, row ``1 + arena`` is tree node ``arena``.
* ``token_ids``/``parents`` are ``[num_reqs, B]`` per arena index: ``parents
  [r, i]`` is node ``i``'s parent arena index (``-1`` = child of the anchor).
  Nodes at or past ``num_nodes[r]`` are padding and can never be matched.
* ``_processed`` reproduces the reference's per-row convention bit-for-bit:
  logits/temperature when ``0 < t != 1``, then the vLLM ``apply_top_k_top_p``
  mask (top-k keeps every logit at least the k-th largest with boundary ties
  kept; top-p runs after top-k and keeps the smallest descending prefix whose
  cumulative mass reaches ``top_p``, at least one token), then softmax.
* ``greedy`` draws ``argmax``, so at T=0 every emitted token equals the argmax
  at its row (invariant 4); otherwise one categorical sample is drawn per depth.
  With per-request ``seeds``, each request draws through its own sequential
  ``torch.Generator`` exactly as the reference does, so a fixed seed is
  reproducible and bit-identical to ``tree_verify_reference``. A seed of ``-1``
  selects the global RNG (no generator); the model-runner path passes
  per-request ``-1`` for unseeded requests and derives per-step seeds for
  explicitly-seeded ones, so draws are independent across (request, step).

The output contract matches the rejection samplers so their plumbing consumes
it unchanged: ``sampled [num_reqs, 1 + B]`` (int64; ``sampled[r, :num_sampled
[r]]`` is the accepted draft prefix followed by the single terminal token) and
``num_sampled [num_reqs]`` (int32; depth traversed before stopping, i.e. the
number of emitted tokens, ``num_accepted + 1``).
"""

import torch

from vllm.triton_utils import tl, triton

_NEG_INF = float("-inf")


@triton.jit
def _tree_walk_kernel(
    row_tokens_ptr,  # [R, 1 + B] int64 drawn token per verify row
    token_ids_ptr,  # [R, B] int64, row stride ``tree_stride``
    parents_ptr,  # [R, B] int64, row stride ``tree_stride``
    num_nodes_ptr,  # [R] int64
    sampled_ptr,  # [max_num_reqs, persist_B + 1] int64 (persistent)
    num_sampled_ptr,  # [max_num_reqs] int32 (persistent)
    arena_ptr,  # [max_num_reqs, persist_B + 1] int64 (persistent)
    tree_stride,
    B: tl.constexpr,
    num_rounds: tl.constexpr,
    persist_B: tl.constexpr,
    ROW_P2: tl.constexpr,  # next power of two >= persist_B + 1
):
    """One tree walk per request (grid = R) over pre-drawn row tokens.

    Replicates the torch traversal exactly (bit-identical given the same
    draws): at round ``d`` take the token ``x`` drawn at the current row (row
    0 = anchor, row ``1 + arena`` = node), descend to the FIRST arena whose
    parent is the current node and token equals ``x``; else emit ``x`` and
    stop. The bonus is emitted at a leaf in the same round (a full chain never
    finds a child on its last round, so ``num_sampled = accepted + 1``
    always). The request's whole ``accepted_arenas`` row (-1 = none) and
    ``num_sampled`` (0 if it never stops) are written here, so no separate
    reset is needed.
    """
    r = tl.program_id(0)
    nn = tl.minimum(tl.maximum(tl.load(num_nodes_ptr + r), 0), B)
    base_a = r * (B + 1)
    base_b = r * tree_stride
    base_s = r * (persist_B + 1)
    cols = tl.arange(0, ROW_P2)
    arenas = tl.full((ROW_P2,), -1, tl.int64)
    n_sampled = tl.full((), 0, tl.int32)
    cur = tl.full((), -1, tl.int64)
    stopped = 0
    for d in range(num_rounds):
        if stopped == 0:
            row = cur + 1  # -1 -> row 0 (anchor); arena a -> row 1 + a
            x = tl.load(row_tokens_ptr + base_a + row)
            found = 0
            child = tl.full((), B, tl.int64)  # B = "no arena" sentinel (>= nn)
            for i in range(0, nn):
                p = tl.load(parents_ptr + base_b + i)
                t = tl.load(token_ids_ptr + base_b + i)
                if (p == cur) & (t == x) & (found == 0):
                    child = i
                    found = 1
            tl.store(sampled_ptr + base_s + d, x)
            if found == 0:
                n_sampled = d + 1
                stopped = 1
            else:
                arenas = tl.where(cols == tl.minimum(d + 1, B), child, arenas)
                cur = child
    tl.store(arena_ptr + base_s + cols, arenas, mask=cols < persist_B + 1)
    tl.store(num_sampled_ptr + r, n_sampled)


def _row_param(
    value: float | int | torch.Tensor | None,
    R: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    """Broadcast a scalar or per-request sampling parameter to an ``[R]`` row."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return torch.full((R,), float(value), dtype=dtype, device=device)
    if value.dim() == 0:
        return value.to(dtype=dtype, device=device).expand(R)
    if value.dim() == 1:
        if value.numel() == 1:
            return torch.full((R,), float(value[0]), dtype=dtype, device=device)
        assert value.numel() == R, f"per-request param {value.numel()} != {R}"
        return value.to(dtype=dtype, device=device)
    raise ValueError(f"cannot broadcast sampling param of shape {value.shape}")


class TreeVerifier:
    """Vectorized tree-traversal verifier, a sibling of
    :class:`RejectionSampler` with the same output contract, used only when
    tree verification is enabled."""

    def __init__(
        self,
        max_num_reqs: int,
        B: int,
        vocab_size: int,
        device: torch.device,
        num_rounds: int | None = None,
    ):
        self.max_num_reqs = max_num_reqs
        self.B = B
        self.vocab_size = vocab_size
        # Number of traversal rounds (one draw per depth): the depth loop bound.
        # Defaults to the node count ``B + 1`` (a full chain to the last node
        # plus its terminal). The runner sizes it to the real chain cap
        # ``max_tree_depth + 1`` so the fixed-shape device loop never wastes
        # rounds past any tree's depth.
        self._num_rounds = B + 1 if num_rounds is None else num_rounds
        self.sampled = torch.zeros(max_num_reqs, B + 1, dtype=torch.long, device=device)
        self.num_sampled = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # Accepted node arena index per depth (chain order), for the KV
        # compaction that relocates accepted-tree KV to canonical slots.
        self.accepted_arenas = torch.full(
            (max_num_reqs, B + 1), -1, dtype=torch.long, device=device
        )

    @property
    def device(self) -> torch.device:
        return self.sampled.device

    def walk(
        self,
        row_tokens: torch.Tensor,
        token_ids: torch.Tensor,
        parents: torch.Tensor,
        num_nodes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Traverse every request's tree with pre-drawn per-row tokens.

        ``row_tokens[r, row]`` is the token drawn at verify row ``row`` (0 =
        anchor, ``1 + arena`` = node). The traversal visits at most one row
        per depth and each row at most once, so drawing every row up front
        (independently, from that row's processed distribution) and reading
        only the visited ones is the same as drawing lazily: argmax rows give
        the T=0 walk, independent samples the sampled one. The fused kernel
        walks each request serially (grid = R) and writes its whole
        ``accepted_arenas`` row and ``num_sampled``.

        Args:
            row_tokens: ``[R, 1 + B]`` int64 drawn token per verify row.
            token_ids: ``[R, B]`` node token per arena (unit column stride).
            parents: ``[R, B]`` parent arena per node (same layout).
            num_nodes: ``[R]`` live node count per request.

        Returns:
            ``(sampled, num_sampled)`` as :meth:`__call__`.

        """
        R, nrows = row_tokens.shape
        B = nrows - 1
        assert row_tokens.is_contiguous()
        num_nodes = num_nodes.contiguous()
        assert token_ids.stride(0) == parents.stride(0)
        assert token_ids.stride(1) == parents.stride(1) == 1
        _tree_walk_kernel[(R,)](
            row_tokens,
            token_ids,
            parents,
            num_nodes,
            self.sampled,
            self.num_sampled,
            self.accepted_arenas,
            token_ids.stride(0),
            B=B,
            num_rounds=self._num_rounds,
            persist_B=self.B,
            ROW_P2=triton.next_power_of_2(self.B + 1),
        )
        return self.sampled[:R, : B + 1], self.num_sampled[:R]

