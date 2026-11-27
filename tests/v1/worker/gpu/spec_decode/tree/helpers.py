# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only tree machinery moved out of production modules.

These reference implementations and builders exist to pin the production
paths; nothing here is reachable from serving code.
"""

import heapq

import torch

from vllm.v1.worker.gpu.spec_decode.tree.tree_metadata import TreeDraft


def pack_ancestor_words(
    parents: torch.Tensor, arena: torch.Tensor, n: int
) -> torch.Tensor:
    words = torch.zeros(n, dtype=torch.int64)
    for i in range(n):
        if parents[i].item() >= 0:
            words[i] = words[parents[i].item()] | (1 << arena[i].item())
        else:
            words[i] = 1 << arena[i].item()
    return words


def _best_first_perm(logp: torch.Tensor) -> torch.Tensor:
    """Per-row best-first successor order: ``perm[d, p, r]`` is the original
    candidate index whose transition log-probability is the r-th largest in row
    (d, p).

    Builds the order by removing the row argmax K times (left-most ties),
    mirroring the masked-argmax pass in ``_tree_builder_kernel`` so the two
    implementations cannot re-order the same row differently.
    """
    remaining = logp.float().clone()
    perm = torch.empty_like(logp, dtype=torch.long)
    for r in range(logp.shape[-1]):
        best = torch.argmax(remaining, dim=-1, keepdim=True)
        perm[..., r : r + 1] = best
        remaining.scatter_(-1, best, float("-inf"))
    return perm


def _candidate_index(path: tuple[int, ...], perm: torch.Tensor) -> int:
    """Candidate index of the node at ``path`` (best-first ranks per depth):
    each rank is resolved in the row of its parent's candidate index, the
    anchor's row being 0."""
    idx = 0
    for depth, rank in enumerate(path):
        idx = int(perm[depth, idx, rank])
    return idx


def _paths_to_draft(
    paths: list[tuple[int, ...]], tokens: torch.Tensor, perm: torch.Tensor
) -> TreeDraft:
    n = len(paths)
    token_ids = torch.zeros(n, dtype=torch.long)
    depths = torch.zeros(n, dtype=torch.long)
    parents = torch.full((n,), -1, dtype=torch.long)
    arena = torch.arange(n)
    index: dict[tuple[int, ...], int] = {(): -1}
    for i, path in enumerate(paths):
        depth = len(path)
        row = _candidate_index(path[:-1], perm)
        token_ids[i] = tokens[depth - 1, row, path[-1]]
        depths[i] = depth
        parents[i] = index[path[:-1]]
        index[path] = i
    words = pack_ancestor_words(parents, arena, n)
    return TreeDraft(token_ids, depths, parents, arena, words)


def build_tree_naive(
    scores: torch.Tensor, cand: torch.Tensor, B: int, L: int
) -> TreeDraft:
    """Return the top-B tree prefixes ordered by transition mass.

    Args:
        scores: [L, K, K] successor logits for (depth, predecessor candidate
            index, candidate index); the predecessor of depth 0 is the anchor
            (row 0). Each row is re-ordered best-first internally so the lazy
            next-sibling advance stays monotone in mass.
        cand: [L, K] successor token ids per depth; the k-th candidate of a
            (depth, predecessor) row is ``cand[depth, k]``.
        B: number of emitted nodes (the implicit depth-0 anchor is excluded).
        L: depth cap; downgoing nodes past ``L`` are never expanded.

    Returns:
        A TreeDraft in emit order with all depths >= 1, parents[i] < i, and
        ancestor words packed over the arena. Tokens are read back through the
        per-row best-first permutation, so ``cand`` need not be pre-sorted.
        On already-best-first rows the permutation is the identity and the
        result matches the historical behaviour.

    """
    K = scores.shape[1]
    logp = torch.log_softmax(scores.float(), dim=-1)
    perm = _best_first_perm(logp)
    # Heap works over sorted positions; tokens are the original-indexed cands.
    sorted_logp = torch.gather(logp, -1, perm)
    tokens = torch.gather(
        cand[:, None, :].expand(logp.shape[0], K, K).contiguous(), -1, perm
    )
    # Heap of (-mass, -parent_mass, path); parent_mass is the mass of the node
    # above ``path`` (the anchor has mass 0.0), used to price the next sibling.
    heap: list[tuple[float, float, tuple[int, ...]]] = [(0.0, 0.0, ())]
    emitted: list[tuple[int, ...]] = []
    while len(emitted) < B and heap:
        neg, neg_pm, path = heapq.heappop(heap)
        mass, parent_mass = -neg, -neg_pm
        if path:
            emitted.append(path)
        depth = len(path)
        if path:
            parent_path = path[:-1]
            prow = _candidate_index(parent_path, perm)
            rank = path[-1] + 1
            if rank < K:
                sib_mass = parent_mass + float(sorted_logp[depth - 1, prow, rank])
                heapq.heappush(heap, (-sib_mass, -parent_mass, parent_path + (rank,)))
        if depth >= L:
            continue
        # best child of this node
        c_rank = 0
        row = _candidate_index(path, perm)
        child_mass = mass + float(sorted_logp[depth, row, c_rank])
        heapq.heappush(heap, (-child_mass, -mass, path + (c_rank,)))
    return _paths_to_draft(emitted, tokens, perm)


def make_slot_layer(num_blocks, block_size, num_heads, head_dim, device="cuda"):
    """Engine-style LBNHC per-layer view: ``(logical view, storage)``.

    Physical storage is contiguous ``[num_blocks, block_size, num_heads,
    head_dim]``; the view is the non-contiguous transpose
    ``[num_blocks, num_heads, block_size, head_dim]``, exactly what
    ``create_kv_cache_views`` yields under LBNHC. A physical slot ``s`` lives
    at ``storage[s // block_size, s % block_size]``, so tests seed and read
    through ``storage`` and hand ``view`` to the compactor.
    """
    storage = torch.zeros(
        num_blocks,
        block_size,
        num_heads,
        head_dim,
        dtype=torch.float32,
        device=device,
    )
    return storage.transpose(1, 2), storage


class FakeBlockTables:
    """Minimal stand-in for ``BlockTables.gather_block_tables``.

    Holds one row-major int64 block table per KV group, indexed by request
    (the identity gather on the rows under test).
    """

    def __init__(self, tables):
        self._tables = list(tables)

    def gather_block_tables(self, idx_mapping, num_reqs_padded=0):
        del idx_mapping
        return tuple(t[:num_reqs_padded] for t in self._tables)


def make_manager(
    *,
    max_num_reqs: int = 4,
    max_num_tokens: int = 256,
    max_model_len: int = 512,
    vocab_size: int = 128,
    device=None,
    use_pp: bool = False,
    is_last_pp_rank: bool = True,
    **overrides,
):
    """A ``TreeVerificationManager`` built through its real constructor, with
    per-test field overrides.

    Using the constructor (not ``object.__new__``) means every field exists and
    new fields are picked up automatically; tests override only the surface
    they drive (sampler, KV views, block tables, request states, verifier,
    compactor) and leave the rest at constructor defaults.
    """
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.spec_decode.tree.verification import (
        TreeVerificationManager,
    )

    if device is None:
        device = torch.device("cuda")
    cfg = SimpleNamespace(
        speculative_config=None,
        compilation_config=SimpleNamespace(
            static_forward_context={}, max_cudagraph_capture_size=None
        ),
    )
    mgr = TreeVerificationManager(
        vllm_config=cfg,  # type: ignore[arg-type]
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        max_model_len=max_model_len,
        vocab_size=vocab_size,
        device=device,
        use_pp=use_pp,
        is_last_pp_rank=is_last_pp_rank,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(),
    )
    mgr.speculative_config = None
    for key, value in overrides.items():
        setattr(mgr, key, value)
    return mgr
