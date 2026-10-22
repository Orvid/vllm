# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only tree machinery moved out of production modules.

These reference implementations and builders exist to pin the production
paths; nothing here is reachable from serving code.
"""

import heapq
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.outputs import StashedTree
from vllm.v1.worker.gpu.spec_decode.tree.tree_metadata import TreeBatch, TreeDraft
from vllm.v1.worker.gpu.spec_decode.tree.tree_verifier import (
    _row_param,
)

_CopyBlock = 256
_NEG_INF = float("-inf")
_CopyBlockBytes = 1024


@triton.jit
def _gather_kernel(
    src_off_ptr,  # [a] int64 flat source element offsets
    scratch_ptr,  # [a, NUM_EL]
    kv_ptr,  # flat per-layer cache [num_slots * NUM_EL]
    a,
    NUM_EL: tl.constexpr,  # elements per slot (num_heads * content)
    BLOCK: tl.constexpr,  # copy granularity
):
    node = tl.program_id(0).to(tl.int64)
    base_src = tl.load(src_off_ptr + node)
    offs = tl.arange(0, BLOCK)
    for start in tl.range(0, NUM_EL, BLOCK):
        inc = start + offs
        valid = inc < NUM_EL
        val = tl.load(kv_ptr + base_src + inc, mask=valid, other=0)
        tl.store(scratch_ptr + node * NUM_EL + inc, val, mask=valid)


@triton.jit
def _scatter_kernel(
    dst_off_ptr,  # [a] int64 flat destination element offsets
    scratch_ptr,  # [a, NUM_EL]
    kv_ptr,  # flat per-layer cache [num_slots * NUM_EL]
    a,
    NUM_EL: tl.constexpr,  # elements per slot (num_heads * content)
    BLOCK: tl.constexpr,  # copy granularity
):
    node = tl.program_id(0).to(tl.int64)
    base_dst = tl.load(dst_off_ptr + node)
    offs = tl.arange(0, BLOCK)
    for start in tl.range(0, NUM_EL, BLOCK):
        inc = start + offs
        valid = inc < NUM_EL
        val = tl.load(scratch_ptr + node * NUM_EL + inc, mask=valid, other=0)
        tl.store(kv_ptr + base_dst + inc, val, mask=valid)


@triton.jit
def _zero_kernel(
    off_ptr,  # [a] int64 flat element offsets of stale source slots
    stale_ptr,  # [a] int1: 1 when the source is stale and must be zeroed
    kv_ptr,  # flat per-layer cache [num_slots * NUM_EL]
    a,
    NUM_EL: tl.constexpr,  # elements per slot (num_heads * content)
    BLOCK: tl.constexpr,  # copy granularity
):
    node = tl.program_id(0).to(tl.int64)
    do_zero = tl.load(stale_ptr + node)
    base = tl.load(off_ptr + node)
    offs = tl.arange(0, BLOCK)
    for start in tl.range(0, NUM_EL, BLOCK):
        inc = start + offs
        tl.store(kv_ptr + base + inc, 0, mask=(inc < NUM_EL) & do_zero)


def compact_accepted_chain(
    accept_arenas: Tensor,
    accept_depths: Tensor,
    slot_mapping: Tensor,
    kv_caches: Sequence[Tensor],
    C: int,
    num_accepted: int | None = None,
) -> None:
    """Relocate accepted-tree KV to canonical slots, zeroing the stale source.

    Args:
        accept_arenas: [a] int64 cuda arena indices of the accepted nodes, in
            chain order (depth 1 first).
        accept_depths: [a] int64 cuda depths of the accepted nodes.
        slot_mapping: int64 block-slot -> physical KV slot for the request's
            verify block, covering ``C + 1 + max(arena)`` and ``C + max(depth)``.
        kv_caches: per-layer KV caches, each the logical ``[num_blocks,
            num_heads, tokens_per_block, content]`` view (as
            ``create_kv_cache_views`` returns, ``content`` channels per head)
            in the LBNHC physical layout, i.e. strided ``(tokens_per_block *
            num_heads * content, content, num_heads * content, 1)``. A physical
            slot holds one contiguous ``num_heads * content`` run per layer.
        C: anchor block-slot of the request's tree verify block.
        num_accepted: number of accepted nodes; defaults to
            ``accept_arenas.shape[0]`` so padded buffers can be sliced.

    Accepted node ``j`` whose KV lives at scattered block-slot
    ``C + 1 + arena`` (the tree-verify layout) is copied to block-slot
    ``C + depth`` and its scattered slot is zeroed. A node with
    ``depth == 1 + arena`` already lives at its canonical slot and is left
    untouched. Nothing is launched (or written) when ``num_accepted == 0``.

    Scattered and canonical slots of different accepted nodes may coincide (a
    node whose canonical slot ``C + depth`` is another node's scattered slot
    ``C + 1 + arena``), so the copies go through a scratch buffer (all sources
    are read before any destination is written) and only sources that are not
    any destination are zeroed — otherwise the stale-slot zero would clobber an
    accepted node's relocated KV.

    """
    a = int(num_accepted) if num_accepted is not None else int(accept_arenas.shape[0])
    if a == 0 or not kv_caches:
        return
    arenas = accept_arenas[:a]
    depths = accept_depths[:a]
    assert arenas.shape == depths.shape == (a,)

    c = int(C)
    src_block_slot = c + 1 + arenas
    dst_block_slot = c + depths
    src_phys = slot_mapping.gather(0, src_block_slot)
    dst_phys = slot_mapping.gather(0, dst_block_slot)
    move = src_phys != dst_phys
    if not bool(move.any().item()):
        # Every accepted node already lives at its canonical slot.
        return
    stale = move & ~torch.isin(src_phys, dst_phys)

    for layer in kv_caches:
        if layer.ndim != 4:
            raise ValueError(
                "tree compaction needs 4D [B, H, N, C] per-layer caches; "
                f"got shape {tuple(layer.shape)}"
            )
        _, num_heads, tokens_per_block, content = layer.shape
        elems = num_heads * content
        # Flat ``physical_slot * elems`` addressing over the raw storage is
        # valid only when a slot's KV is one contiguous elems-sized run and
        # slots sit back-to-back: the LBNHC logical-view stride pattern. Any
        # other physical layout (e.g. LBHNC, where heads are strided by N*C)
        # would read/write head-strided positions instead, so reject it.
        if layer.stride() != (tokens_per_block * elems, content, elems, 1):
            raise ValueError(
                "tree compaction requires per-slot-contiguous (LBNHC) layer "
                f"caches; got strides {layer.stride()} for shape "
                f"{tuple(layer.shape)}"
            )
        src_off = src_phys * elems
        dst_off = dst_phys * elems
        # Read every source before any destination write so overlapping
        # scattered/canonical slots cannot read a half-written slot.
        scratch = torch.empty(a, elems, dtype=layer.dtype, device=layer.device)
        grid = (a,)
        _gather_kernel[grid](
            src_off,
            scratch,
            layer,
            a,
            NUM_EL=elems,
            BLOCK=_CopyBlock,
        )
        _scatter_kernel[grid](
            dst_off,
            scratch,
            layer,
            a,
            NUM_EL=elems,
            BLOCK=_CopyBlock,
        )
        _zero_kernel[grid](
            src_off,
            stale,
            layer,
            a,
            NUM_EL=elems,
            BLOCK=_CopyBlock,
        )


_ScratchBudgetBytes = 256 * 1024 * 1024


def tree_draft_to_lists(tree) -> StashedTree:
    """Portable python-list form for the scheduler hop (not GPU tensors).

    The carry keeps only what the grammar steer reads (node tokens and
    parent arenas); the device side keeps its own packed form.
    """
    return StashedTree(
        token_ids=tree.token_ids.tolist(),
        parents=tree.parents.tolist(),
    )


def tree_draft_from_lists(
    stashed: StashedTree, device: str | torch.device
) -> "TreeDraft":
    """Re-materialize the tensors back on ``device`` (int64). Depths are
    re-derived from the parents (depth(child) = depth(parent) + 1), arena
    is arange and words zeroed."""
    parents = torch.tensor(stashed.parents, dtype=torch.long, device=device)
    n = parents.shape[0]
    depths = torch.empty(n, dtype=torch.long, device=device)
    for i in range(n):
        p = int(parents[i])
        depths[i] = depths[p] + 1 if p >= 0 else 1
    token_ids = torch.tensor(stashed.token_ids, dtype=torch.long, device=device)
    return TreeDraft(
        token_ids=token_ids,
        depths=depths,
        parents=parents,
        arena=torch.arange(n, dtype=torch.long, device=device),
        words=torch.zeros(n, dtype=torch.long, device=device),
        num_nodes=torch.tensor([n], dtype=torch.int32, device=device),
    )


def tree_batch_from_stashed(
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
    return TreeBatch(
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


def tree_draft_from_lists_batched(
    stashed: "Sequence[StashedTree | None]",
    device: str | torch.device,
) -> "list[TreeDraft | None]":
    """Rebuild a batch of stashed trees as per-request views of one
    batched host->device copy (see :func:`tree_batch_from_stashed`).

    Requests without a tree stay ``None``.
    """
    batch = tree_batch_from_stashed(stashed, device)
    return batch.drafts if batch is not None else [None] * len(stashed)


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


def _processed(
    verifier,
    logits: torch.Tensor,
    temperature: torch.Tensor | None = None,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
) -> torch.Tensor:
    """Full-vocab processed distribution over ``[.., V]`` rows, matching
    ``reference_verifier._processed`` (the test oracle) per row (see
    module docstring)."""
    n_e = torch.tensor(_NEG_INF, dtype=logits.dtype, device=logits.device)
    if temperature is not None:
        mask = (temperature > 0) & (temperature != 1.0)
        if bool(mask.any()):
            logits = torch.where(mask[:, None], logits / temperature[:, None], logits)
    if top_k is not None:
        do_k = top_k < logits.shape[-1]
        if bool(do_k.any()):
            v = logits.shape[-1]
            k = top_k.clamp(min=1, max=v)
            thr_val = torch.topk(logits, int(k.max()), dim=-1).values
            thr = torch.gather(thr_val, -1, (k - 1).unsqueeze(-1)).squeeze(-1)
            thr = torch.where(do_k, thr, torch.full_like(thr, _NEG_INF))
            logits = torch.where(logits < thr[:, None], n_e, logits)
    if top_p is not None:
        do_p = (top_p > 0) & (top_p < 1.0)
        if bool(do_p.any()):
            srt, idx = torch.sort(logits, dim=-1, descending=True)
            cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
            n_keep = (cum < top_p[:, None]).sum(dim=-1) + 1
            arange = torch.arange(
                logits.shape[-1], device=logits.device, dtype=torch.long
            )
            kept = torch.where(arange[None, :] < n_keep[:, None], srt, n_e)
            restored = torch.empty_like(logits)
            restored.scatter_(-1, idx, kept)
            logits = torch.where(do_p[:, None], restored, logits)
    return torch.softmax(logits, dim=-1)


def _draw(
    verifier,
    p: torch.Tensor,
    greedy_mask: torch.Tensor,
    gens: list[torch.Generator | None] | None,
    lids: torch.Tensor,
) -> torch.Tensor:
    """Draw one token per live row: argmax when greedy, otherwise a single
    categorical sample per depth (never two draws)."""
    x = torch.argmax(p, dim=-1)
    want_sample = ~greedy_mask
    if not bool(want_sample.any()):
        return x
    if gens is not None:
        for j in torch.nonzero(want_sample, as_tuple=False).squeeze(-1).tolist():
            r = int(lids[j].item())
            g = gens[r]
            if g is None:
                # No generator for this request (unseeded in a mixed batch,
                # or the caller's -1 sentinel): draw from the global RNG so
                # it stays independent across steps and batches.
                x[j] = torch.multinomial(p[j], 1)
            else:
                x[j] = torch.multinomial(p[j], 1, generator=g)
    else:
        x[want_sample] = torch.multinomial(p[want_sample], 1).squeeze(-1)
    return x


def sampled_verify(
    verifier,
    target_logits: torch.Tensor,
    token_ids: torch.Tensor,
    parents: torch.Tensor,
    num_nodes: torch.Tensor,
    greedy: bool | torch.Tensor = True,
    temperature: float | torch.Tensor | None = None,
    top_k: int | torch.Tensor | None = None,
    top_p: float | torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    all_greedy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run multi-round traversal verification for a batch of requests.

    Args:
        target_logits: ``[num_reqs, 1 + B, vocab]`` target logits per row
            (row 0 = anchor, row ``1 + arena`` = node ``arena``).
        token_ids: ``[num_reqs, B]`` node token per arena index.
        parents: ``[num_reqs, B]`` parent arena index per node (``-1`` =
            anchor child; entries at/after ``num_nodes`` are never matched).
        num_nodes: ``[num_reqs]`` real node count per request.
        greedy: draw ``argmax`` (scalar, or per-request bool tensor).
        temperature: target temperature (scalar or ``[num_reqs]``; ``None``
            means no scaling, i.e. temperature 1).
        top_k: target top-k keep per request, kept by value with boundary
            ties kept (scalar or ``[num_reqs]``).
        top_p: target nucleus mass applied after top-k (scalar or
            ``[num_reqs]``).
        seeds: optional ``[num_reqs]`` generator seeds making the per-depth
            draws reproducible. A value of ``-1`` requests the global RNG
            for that request (no generator), so an unseeded request in a
            mixed batch is never pinned to a fixed per-step stream; the
            caller derives per-step seeds for explicitly-seeded requests
            (e.g. mixing the raw seed with the anchor position) so
            successive steps draw independent streams.
        all_greedy: host-computed batch flag: every request is greedy
            (T=0). The device loop then draws argmax only, skipping the
            per-round softmax and the discarded batched multinomial (no
            global RNG consumed), so a T=0 batch skips ~16 full-vocab
            passes.

    Returns:
        ``(sampled, num_sampled)``: ``sampled [R, 1 + B]`` with each row's
        accepted draft prefix followed by exactly one terminal token, and
        ``num_sampled [R]`` (int32) the number of emitted tokens.

    """
    R, nrows, _ = target_logits.shape
    B = nrows - 1
    assert token_ids.shape == (R, B), token_ids.shape
    assert parents.shape == (R, B), parents.shape
    assert num_nodes.shape == (R,), num_nodes.shape
    assert B <= verifier.B, f"verifier sized for {verifier.B} nodes, got {B}"
    device = target_logits.device
    if (
        all_greedy
        and seeds is None
        and temperature is None
        and top_k is None
        and top_p is None
    ):
        return _verify_greedy(verifier, target_logits, token_ids, parents, num_nodes)

    temperature = _row_param(temperature, R, device, torch.float32)
    top_k = _row_param(top_k, R, device, torch.long)
    top_p = _row_param(top_p, R, device, torch.float32)
    if isinstance(greedy, bool):
        greedy_mask = torch.full((R,), greedy, dtype=torch.bool, device=device)
    elif greedy.dim() == 0:
        greedy_mask = greedy.to(torch.bool).expand(R).to(device)
    else:
        greedy_mask = greedy.to(torch.bool).to(device)[:R]

    gens: list[torch.Generator | None] | None = None
    if seeds is not None:
        seeds = seeds.to(torch.long).to(device)
        gens = []
        for r in range(R):
            s = int(seeds[r].item())
            if s == -1:
                gens.append(None)
            else:
                gens.append(torch.Generator(device=device).manual_seed(s))

    if seeds is None and temperature is None and top_k is None and top_p is None:
        # Production shape (the runner applies temperature/top-k/top-p
        # through the ordinary sampling pipeline and never passes seeds):
        # a fixed-round, host-sync-free device loop. ``all_greedy`` is a
        # host-computed batch flag (temperature == 0 for every request);
        # when set, the loop draws argmax only — no per-round softmax and
        # no batched multinomial that would be discarded by the greedy
        # mask — so a T=0 batch skips ~16 full-vocab softmax+multinomial
        # passes per step (see the fast path in :meth:`_verify_device`).
        return _verify_device(
            verifier,
            target_logits,
            token_ids,
            parents,
            num_nodes,
            greedy_mask,
            all_greedy=all_greedy,
        )
    # Seeded/parametrized verification (reproducibility and oracle tests):
    # per-request sequential generators. Kept verbatim so a fixed seed is
    # reproducible and bit-identical to the reference.
    return _verify_loop(
        verifier,
        target_logits,
        token_ids,
        parents,
        num_nodes,
        greedy_mask,
        temperature,
        top_k,
        top_p,
        gens,
    )


def _verify_greedy(
    verifier,
    target_logits: torch.Tensor,
    token_ids: torch.Tensor,
    parents: torch.Tensor,
    num_nodes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """T=0 traversal: one block-wide argmax plus one fused walk kernel.

    argmax is monotone-invariant (``argmax(x) == argmax(softmax(x))`` per
    row), so the walk only needs each verify row's argmax.
    """
    return verifier.walk(
        torch.argmax(target_logits, dim=-1), token_ids, parents, num_nodes
    )


def _verify_device(
    verifier,
    target_logits: torch.Tensor,
    token_ids: torch.Tensor,
    parents: torch.Tensor,
    num_nodes: torch.Tensor,
    greedy_mask: torch.Tensor,
    all_greedy: bool = False,
    fused: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-shape, host-sync-free traversal over ``num_rounds`` depths.

    Every round processes the full batch with device masks, so the
    per-depth ``nonzero``/``numel`` early-break, the ``bool(...any())``
    draw gate and the per-request generator reads of :meth:`_verify_loop`
    never appear here (no host scalar is ever read in the loop). Draws are
    ``argmax`` on greedy rows and a batched global-RNG ``multinomial`` on
    the rest (dummy uniform probability feeds the non-greedy rows of the
    same batched draw and is discarded by the greedy mask), so a T=0 batch
    never samples and is bit-identical to the reference; done requests are
    masked out of every write and later round. The round count is
    ``verifier._num_rounds`` (the runner sizes it to the chain cap + 1), so no
    data-dependent host loop bound exists.

    The loop writes through full-batch masked updates only (no data-
    dependent ``torch.nonzero`` compaction), so every intermediate is a
    fixed-size ``[R]``/``[R, B]``/``[R, V]`` tensor.

    When ``all_greedy`` is set the per-round softmax and the batched
    ``multinomial`` are skipped entirely: ``argmax`` is monotone-
    equivalent on raw logits (``argmax(x) == argmax(softmax(x))``), so the
    emitted tokens are bit-identical while a T=0 batch avoids the ~16
    full-vocab softmax + multinomial passes (and no global RNG is
    consumed).
    """
    if all_greedy and fused:
        return _verify_greedy(verifier, target_logits, token_ids, parents, num_nodes)
    R, nrows, _ = target_logits.shape
    B = nrows - 1
    device = target_logits.device
    verifier.num_sampled[:R].zero_()
    verifier.accepted_arenas[:R].fill_(-1)
    nn = num_nodes.to(torch.long).clamp(0, B)
    # The unfused all_greedy loop is the torch reference oracle for the
    # fused walk (see _verify_greedy).
    argmax_block = torch.argmax(target_logits, dim=-1) if all_greedy else None
    cur = torch.full((R,), -1, dtype=torch.long, device=device)
    done = torch.zeros(R, dtype=torch.bool, device=device)
    arena = torch.arange(B, device=device)
    arange_r = torch.arange(R, device=device)
    want = ~greedy_mask
    # One block-wide log-softmax for the sampled path instead of a
    # per-round softmax over the drawn row: graded once, gathered per
    # round. exp(log_softmax) is the same distribution as the per-row
    # softmax up to fp rounding.
    logp = None
    if not all_greedy:
        logp = torch.log_softmax(target_logits, dim=-1)
    for d in range(verifier._num_rounds):
        rows = torch.where(cur == -1, torch.zeros_like(cur), cur + 1)
        active = ~done
        if all_greedy:
            assert argmax_block is not None
            x = argmax_block[arange_r, rows]
        else:
            assert logp is not None
            row_logp = logp[arange_r, rows]
            p_draw = torch.where(
                want[:, None],
                row_logp.exp(),
                torch.ones((), dtype=logp.dtype, device=device),
            )
            x = torch.argmax(row_logp, dim=-1)
            x = torch.where(want, torch.multinomial(p_draw, 1).squeeze(-1), x)
        m = (
            (parents == cur[:, None])
            & (token_ids == x[:, None])
            & (arena[None, :] < nn[:, None])
        )
        child_ok = m.any(dim=-1)
        child_arena = m.to(torch.long).argmax(dim=-1)
        stop = active & ~child_ok
        # Full-batch masked writes: inactive rows keep their current
        # (init/final) values so don't-care columns stay 0 / -1 exactly as
        # the pre-rewrite per-active-row writes left them.
        verifier.sampled[:R, d] = torch.where(active, x, verifier.sampled[:R, d])
        verifier.num_sampled[:R] = torch.where(stop, d + 1, verifier.num_sampled[:R])
        accept = active & child_ok
        verifier.accepted_arenas[:R, min(d + 1, B)] = torch.where(
            accept, child_arena, verifier.accepted_arenas[:R, min(d + 1, B)]
        )
        cur = torch.where(accept, child_arena, cur)
        done = done | stop
    return verifier.sampled[:R, : B + 1], verifier.num_sampled[:R]


def _verify_loop(
    verifier,
    target_logits: torch.Tensor,
    token_ids: torch.Tensor,
    parents: torch.Tensor,
    num_nodes: torch.Tensor,
    greedy_mask: torch.Tensor,
    temperature: torch.Tensor | None,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    gens: list[torch.Generator | None] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-depth live-subset traversal with per-request generators.

    The reference-exact path: gathers the live (not-yet-done) requests each
    depth, processes their rows, and draws through the per-request
    ``torch.Generator``s (or the global RNG) in request order exactly as
    ``tree_verify_reference`` does. Used for explicit-seed batches and for
    the oracle tests that pass temperature/top-k/top-p; it keeps its host
    scalar reads (they are the price of the sequential-generator contract
    and are off the per-step path, which only ever takes the device loop).
    """
    R, nrows, _ = target_logits.shape
    B = nrows - 1
    device = target_logits.device
    cur = torch.full((R,), -1, dtype=torch.long, device=device)
    done = torch.zeros(R, dtype=torch.bool, device=device)
    verifier.num_sampled[:R].zero_()
    verifier.accepted_arenas[:R].fill_(-1)
    arena = torch.arange(B, device=device)

    for d in range(verifier._num_rounds):
        live = ~done
        lids = torch.nonzero(live, as_tuple=False).squeeze(-1)
        if lids.numel() == 0:
            break
        nl = lids.numel()
        rows_l = torch.where(cur[lids] == -1, 0, cur[lids] + 1)
        sub = target_logits[lids]
        p = _processed(
            verifier,
            sub[torch.arange(nl, device=device), rows_l],
            None if temperature is None else temperature[lids],
            None if top_k is None else top_k[lids],
            None if top_p is None else top_p[lids],
        )
        x_l = _draw(verifier, p, greedy_mask[lids], gens, lids)
        valid = arena[None, :] < num_nodes[lids].unsqueeze(-1)
        m = (
            (parents[lids] == cur[lids].unsqueeze(-1))
            & (token_ids[lids] == x_l.unsqueeze(-1))
            & valid
        )
        child_ok_l = m.any(dim=-1)
        child_arena_l = m.to(torch.long).argmax(dim=-1)
        verifier.sampled[lids, d] = x_l
        stop_l = ~child_ok_l
        stop_lids = lids[stop_l]
        if stop_lids.numel():
            verifier.num_sampled[stop_lids] = d + 1
            done[stop_lids] = True
        cur[lids] = torch.where(child_ok_l, child_arena_l, cur[lids])
        # Record each accepted arena for the next depth (compaction input).
        accept_lids = lids[child_ok_l]
        if accept_lids.numel():
            verifier.accepted_arenas[accept_lids, d + 1] = child_arena_l[child_ok_l]

    return verifier.sampled[:R, : B + 1], verifier.num_sampled[:R]


def _prepare_tree_inputs_cpu(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    slot_positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    cu_num_logits: torch.Tensor,
    logits_indices: torch.Tensor,
    trees: "Sequence[TreeDraft | None]",
    num_new_sampled_tokens: int = 1,
) -> None:
    """CPU reference of the tree-block rewrite (tests only; GPU uses the
    triton kernel below so no host scalar round-trip gates the rewrite)."""
    num_reqs = idx_mapping.shape[0]
    for req_idx in range(num_reqs):
        tree = trees[req_idx]
        if tree is None:
            continue
        num_nodes = tree.token_ids.shape[0]
        num_logits = int(cu_num_logits[req_idx + 1].item()) - int(
            cu_num_logits[req_idx].item()
        )
        block_start = int(query_start_loc[req_idx + 1].item()) - num_logits
        assert num_logits == num_nodes + num_new_sampled_tokens, (
            f"scheduled {num_logits} logit rows for a {num_nodes}-node tree"
        )
        anchor_pos = int(positions[block_start].item())
        node_rows = slice(block_start + 1, block_start + 1 + num_nodes)
        positions[node_rows] = anchor_pos + tree.depths
        slot_positions[block_start] = anchor_pos
        slot_positions[node_rows] = anchor_pos + 1 + tree.arena
        logits_start = int(cu_num_logits[req_idx].item())
        logits_indices[logits_start : logits_start + num_logits] = torch.arange(
            block_start, block_start + num_logits, device=logits_indices.device
        )
        req_state_idx = int(idx_mapping[req_idx].item())
        if int(seq_lens[req_idx].item()) > int(prefill_len[req_state_idx].item()):
            input_ids[block_start] = last_sampled_tokens[req_state_idx]
            input_ids[node_rows] = tree.token_ids
