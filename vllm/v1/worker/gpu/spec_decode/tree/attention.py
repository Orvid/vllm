# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlexAttention tree-apportionment mask for the tree verify forward.

The tree verify block occupies logical slots ``C .. C + B`` of a request
(context ``< C``, anchor at ``C``, node with arena ``a`` at ``C + 1 + a``), and
the Flex logical q/kv indices equal those block slots. ``build_flex_tree_mask``
returns a ``logical_mask_mod`` closure that attends only to context + anchor +
ancestor-or-self nodes, plus a ``BlockSparsityHint`` pruning the node-region KV
blocks that a given query can never reach.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.flex_attention import (
    BlockSparsityHint,
    FlexAttentionMetadata,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.tree.context import TreeVerifyContext
    from vllm.v1.worker.gpu.spec_decode.tree.tree_metadata import (
        TreeBatch,
        TreeDraft,
    )


def _fill_tree_mask_kernel(
    words_out_ptr,  # [max_num_reqs, OUT_W] int64
    c_out_ptr,  # [max_num_reqs] int32
    depths_out_ptr,  # [max_num_reqs, OUT_W] int32
    words_ptr,  # [num_reqs, >= width] int64, row stride ``src_stride``
    depths_ptr,  # [num_reqs, >= width] int64, row stride ``src_stride``
    src_stride,
    widths_ptr,  # [num_reqs] tree width per request (0 = no tree)
    c_ptr,  # anchor context length per request state
    idx_ptr,  # [num_reqs] batch -> c_ptr row
    num_reqs,
    OUT_W,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    active = r < num_reqs
    w = tl.load(widths_ptr + r, mask=active, other=0)
    live = cols < w
    words = tl.load(words_ptr + r * src_stride + cols, mask=live, other=0)
    depths = tl.load(depths_ptr + r * src_stride + cols, mask=live, other=0)
    state = tl.load(idx_ptr + r, mask=active, other=0)
    c = tl.load(c_ptr + state, mask=active, other=0)
    out = cols < OUT_W
    tl.store(words_out_ptr + r * OUT_W + cols, words, mask=out)
    tl.store(depths_out_ptr + r * OUT_W + cols, depths.to(tl.int32), mask=out)
    tl.store(c_out_ptr + r, c.to(tl.int32))


@triton.jit
def _flex_mask_inputs_from_context_kernel(
    row_parent_ptr,  # [max_tokens] int32 per-row parent arena (-1 = anchor child)
    row_depth_ptr,  # [max_tokens] int32 per-row depth
    positions_ptr,  # [max_tokens] int64 anchor positions (= context length)
    widths_ptr,  # [num_reqs] int32 per-request tree width (0 = no tree)
    qsl_ptr,  # [num_reqs + 1] int32 row offsets
    c_out_ptr,  # [max_num_reqs] int32
    words_out_ptr,  # [max_num_reqs, W] int64 (row stride W)
    depths_out_ptr,  # [max_num_reqs, W] int32 (row stride W)
    W,
):
    """Fill the persistent flex-tree mask pools from the TreeVerifyContext.

    One program per request derives, per node arena ``j`` of the request's
    verify block: the anchor context length ``C`` (the anchor row's
    position), the ancestor-or-self word (``1 << j`` or-ed with the parent
    arena's word — parents precede children), and the node's depth. Rows
    past a request's tree width are zeroed.
    """
    r = tl.program_id(0).to(tl.int64)
    q0 = tl.load(qsl_ptr + r)
    c = tl.load(positions_ptr + q0)
    tl.store(c_out_ptr + r, c.to(tl.int32))
    w = tl.load(widths_ptr + r)
    base = r * W
    one = tl.full((), 1, tl.int64)
    for j in tl.range(0, W):
        if j < w:
            # row_parent holds absolute row ids: the anchor (q0) or a parent
            # node (q0 + 1 + its arena); parents precede children, so the
            # parent's word is already stored.
            p = tl.load(row_parent_ptr + q0 + 1 + j)
            pa = p - q0 - 1
            parent = tl.load(
                words_out_ptr + base + pa, mask=(p >= 0) & (pa >= 0), other=0
            )
            word = parent | (one << j)
            tl.store(words_out_ptr + base + j, word)
            tl.store(
                depths_out_ptr + base + j, tl.load(row_depth_ptr + q0 + 1 + j)
            )
        else:
            tl.store(words_out_ptr + base + j, 0)
            tl.store(depths_out_ptr + base + j, 0)


def fill_flex_mask_inputs_from_verify_context(
    words_out: torch.Tensor,
    c_per_req_out: torch.Tensor,
    depths_out: torch.Tensor,
    tree_ctx: "TreeVerifyContext",
    num_reqs: int,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Fill the persistent flex-tree mask pools from the step's tree context.

    ``words_out``/``depths_out`` rows past ``num_reqs`` are zeroed so a
    captured closure never reads stale data; the rest derive from the
    context's per-row parents/depths and the anchor positions.
    """
    words_out.zero_()
    depths_out.zero_()
    if num_reqs == 0:
        c_per_req_out.zero_()
        return
    W = words_out.shape[1]
    _flex_mask_inputs_from_context_kernel[(num_reqs,)](
        tree_ctx.row_parent,
        tree_ctx.row_depth,
        positions,
        tree_ctx.tree_width,
        query_start_loc,
        c_per_req_out,
        words_out,
        depths_out,
        W,
    )
    if c_per_req_out.numel() > num_reqs:
        c_per_req_out[num_reqs:].zero_()


def fill_tree_mask_inputs_batched(
    words_out: torch.Tensor,
    c_per_req_out: torch.Tensor,
    depths_out: torch.Tensor,
    tree_batch: "TreeBatch",
    num_computed: torch.Tensor,
    idx_mapping: torch.Tensor,
) -> None:
    """One-launch :func:`fill_tree_mask_inputs` for a ``TreeBatch``: rows
    ``< num_reqs`` get each request's words/depths (zero past its width) and
    its anchor length ``num_computed[idx_mapping[r]]``; every other row of the
    persistent buffers is zeroed."""
    num_reqs = idx_mapping.shape[0]
    out_w = words_out.shape[1]
    assert words_out.is_contiguous() and depths_out.is_contiguous()
    assert depths_out.shape == words_out.shape
    assert tree_batch.words.stride(0) == tree_batch.depths.stride(0)
    _fill_tree_mask_kernel[(words_out.shape[0],)](  # type: ignore[misc]
        words_out,
        c_per_req_out,
        depths_out,
        tree_batch.words,
        tree_batch.depths,
        tree_batch.words.stride(0),
        tree_batch.widths,
        num_computed,
        idx_mapping,
        num_reqs,
        out_w,
        BLOCK=triton.next_power_of_2(out_w),
    )


def fill_tree_mask_inputs(
    words_out: torch.Tensor,
    c_per_req_out: torch.Tensor,
    trees: "list[TreeDraft | None] | None",
    num_reqs: int,
    B: int,
    c_per_req: torch.Tensor,
    depths_out: torch.Tensor | None = None,
) -> None:
    """Fill a persistent ``[>= num_reqs, B]`` ancestor-words buffer and its
    per-request anchor-length buffer for this step, in place.

    The FA4 tree ``mask_mod`` reads its aux tensors by scalar index, so under
    CUDA graphs those aux tensors must be stable graph-input buffers whose
    contents are refreshed between replays (same addresses, new values). This
    helper writes into pre-allocated persistent buffers (``words_out`` /
    ``c_per_req_out``) instead of allocating per step.

    Args:
        words_out: [max_num_reqs, B] int64, zeroed then filled for the first
            ``num_reqs`` rows with each request's ancestor-or-self words;
            requests without a tree (or below the tree's node count) keep zero
            rows, whose bits never match.
        c_per_req_out: [max_num_reqs] int32, filled for the first
            ``num_reqs`` rows with each request's anchor context length ``C``.
        trees: [num_reqs] per-request ``TreeDraft`` or None for requests
            without a tree.
        num_reqs: Batch size (rows populated; the rest are zeroed).
        B: Node-count ceiling (``max_tree_budget``).
        c_per_req: [num_reqs] anchor context lengths (int64 or int32).
        depths_out: optional [max_num_reqs, B] node-depth buffer filled for the
            first ``num_reqs`` rows with each tree's per-arena depths (the
            windowed FA4 mask's positional-window aux); zeroed when None-able
            rows run past a tree's node count.

    """
    words_out.zero_()
    # The runner's source (req_states.num_computed_tokens.gpu) is int32, so the
    # dtype cast is a no-op self-return in the hot path and allocates only if a
    # caller ever feeds a different dtype.
    c_per_req_out[:num_reqs].copy_(c_per_req.to(c_per_req_out.dtype))
    if c_per_req_out.numel() > num_reqs:
        c_per_req_out[num_reqs:].zero_()
    if depths_out is not None:
        depths_out.zero_()
        if depths_out.numel() > num_reqs * depths_out.shape[1]:
            depths_out[num_reqs:].zero_()
    if trees is None:
        return
    for r, tree in enumerate(trees[:num_reqs]):
        if tree is not None:
            words_out[r, : tree.words.shape[0]] = tree.words
            if depths_out is not None:
                depths_out[r, : tree.depths.shape[0]] = tree.depths


def build_flex_tree_mask(
    num_reqs: int,
    C_per_req: torch.Tensor,
    words: torch.Tensor,
    B: int,
    request_lookup: torch.Tensor,
    window: int | None = None,
    depths: torch.Tensor | None = None,
) -> tuple[Callable, BlockSparsityHint]:
    """Build the tree verify ``logical_mask_mod`` and block-sparsity hint.

    Args:
        num_reqs: Number of requests in the batch.
        C_per_req: [num_reqs] int anchor context length (block-slot ``C``) per
            request (the request's decode ``num_computed_tokens``).
        words: [num_reqs, B] int64 ancestor-or-self bitmask over arena indices:
            bit ``j`` of ``words[r, q]`` is set iff node ``j`` is an ancestor
            or itself of query node ``q`` of request ``r``.
        B: Node-count ceiling (the width of ``words``). Requests with fewer
            nodes keep zero padding bits, which never match.
        request_lookup: [num_tokens] int32 packed query index -> request index
            (the Flex metadata's ``doc_ids``), used to fetch per-request data.
        window: The target's sliding window; ``None`` (default) keeps the
            window-less ancestor-or-self mask (fully-causal target). A window
            composes the positional ``q_pos - k_pos < window`` term into the
            mask (positions: context ``k`` at ``k``, anchor at ``C``, node
            ``j`` at ``C + depths[j]``), so a windowed target's tree rows
            respect the target's window instead of widening to full context.
        depths: [num_reqs, B] per-request node depths, required iff ``window``
            is set.

    Returns:
        A ``(logical_mask_mod, block_sparsity_hint)`` pair for
        ``FlexAttentionMetadata``. ``logical_mask_mod`` follows the flex
        ``(b, h, q_idx, kv_idx) -> bool`` convention where ``b`` is the packed
        query index (vLLM's ``get_paged_mask_mod`` passes the raw query index,
        not the batch index) and ``q_idx``/``kv_idx`` are *logical*
        (block-slot) indices. A key is allowed iff it is context (``< C``), the
        anchor (``== C``), or a node (``C + 1 + j``) whose bit ``j`` is set in
        the query node's word -- each additionally subject to the positional
        window when one is set. A request without a tree this step (a prefill
        chunk, fresh or continuing after cached context, co-scheduled with a
        tree decode) falls back to per-request (windowed) causal attention over
        its context and its own rows. Tree presence is ``words[r, 0] != 0``:
        node 0's ancestor-or-self word always contains itself. All inputs
        broadcast elementwise, matching the other flex mask mods
        (``causal_mask_mod`` et al).

    """
    assert C_per_req.shape == (num_reqs,)
    assert words.shape == (num_reqs, B)

    def logical_mask_mod(
        b: torch.Tensor,
        h: torch.Tensor,
        q_idx: torch.Tensor,
        kv_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Elementwise tree mask; ``b`` is the packed query index."""
        del h
        r = request_lookup[b]
        C = C_per_req[r]
        in_context = kv_idx < C
        is_anchor = kv_idx == C
        node = kv_idx - (C + 1)
        is_node_key = (node >= 0) & (node < B)
        node_j = torch.clamp(node, 0, 63)
        arena = torch.clamp(q_idx - (C + 1), 0, B - 1)
        is_node_query = (q_idx >= C + 1) & (q_idx < C + 1 + B)
        bit = ((words[r, arena] >> node_j) & 1) != 0
        node_allowed = is_node_query & is_node_key & bit
        # A treeless request (a prefill chunk co-scheduled with a tree decode)
        # attends causally over its context and its own rows.
        causal = (words[r, 0] == 0) & (kv_idx <= q_idx)
        keep = in_context | is_anchor | node_allowed | causal
        if window is not None:
            # Positional window term. Positions equal the block slot for
            # context/anchor/treeless rows and ``C + depth`` for tree nodes:
            # a pure slot-distance window would misapply itself to the
            # depth-decoupled node rows (siblings at mirrored depths).
            assert depths is not None, "a windowed flex tree mask requires depths"
            is_treeless = words[r, 0] == 0
            q_pos = torch.where(
                is_treeless,
                q_idx,
                torch.where(is_node_query, C + depths[r, arena], q_idx),
            )
            k_arena = torch.clamp(node, 0, B - 1)
            k_pos = torch.where(
                is_treeless,
                kv_idx,
                torch.where(is_node_key, C + depths[r, k_arena], kv_idx),
            )
            keep = keep & ((q_pos - k_pos) < window)
        return keep

    def hint_fn(
        q_idx: torch.Tensor,
        logical_q_idx: torch.Tensor,
        kv_block_idx: torch.Tensor,
        block_size: int,
    ) -> torch.Tensor:
        """Prune KV blocks holding no key the query could attend.

        A kv block (logical block ``K``, logical keys ``[K*block_size,
        (K+1)*block_size)``) stays visible for a query iff it carries a context
        or anchor key, or the query is a node query whose ancestor-or-self word
        has a bit set among the block's node columns. Exact: a block containing
        an allowed key is never pruned.
        """
        r = request_lookup[q_idx.long()]
        C = C_per_req[r]
        block_start = kv_block_idx * block_size
        context_or_anchor = block_start <= C[:, None]
        # Treeless requests attend causally; keep every block at or before the
        # query's block (the causal keys live there), mirroring
        # logical_mask_mod.
        treeless = (words[r, 0] == 0)[:, None] & (block_start <= logical_q_idx[:, None])
        arena = torch.clamp(logical_q_idx - (C + 1), 0, B - 1)
        is_node_query = (logical_q_idx >= C + 1) & (logical_q_idx < C + 1 + B)
        word_scalar = words[r, arena]
        node_lo = torch.clamp(block_start - (C + 1)[:, None], 0, B)
        node_hi = torch.clamp(block_start + block_size - (C + 1)[:, None], 0, B)
        # Node columns j in [node_lo, node_hi) of the block; when the whole 64
        # columns fit use all-ones so bit 63 (the int64 sign bit) stays covered.
        span = (node_hi - node_lo).clamp(0, 64)
        node_bits = torch.where(span < 64, (1 << span) - 1, -span.new_full((), 1))
        node_bits = node_bits << node_lo
        node_visible = is_node_query[:, None] & (
            (word_scalar[:, None] & node_bits) != 0
        )
        return context_or_anchor | treeless | node_visible

    return logical_mask_mod, BlockSparsityHint(hint_fn)


def attach_tree_flex_mask(
    metadata: FlexAttentionMetadata,
    num_reqs: int,
    C_per_req: torch.Tensor,
    words: torch.Tensor,
    B: int,
    window: int | None = None,
    depths: torch.Tensor | None = None,
    mask_mod: Callable | None = None,
    hint: BlockSparsityHint | None = None,
) -> None:
    """Attach the tree mask to a built ``FlexAttentionMetadata``.

    Sets ``logical_mask_mod`` and ``block_sparsity_hint`` from
    ``build_flex_tree_mask`` (using the metadata's own ``doc_ids`` as the
    request lookup) and rebuilds ``mask_mod`` and the block mask so the next
    forward runs tree-apportioned attention.

    When ``window`` is set the tree mask already ANDs the positional window, so
    the metadata's built-in *index-based* sliding-window term (``|q_idx -
    kv_idx| < sliding_window``, valid only where block-slot == position) is
    neutralized: composing both would apply the window twice and misapply it
    to the depth-decoupled node rows.

    Args:
        metadata: A fully built ``FlexAttentionMetadata`` whose ``doc_ids``
            host the packed query index -> request lookup.
        num_reqs: Number of requests in the batch.
        C_per_req: [num_reqs] per-request anchor context length.
        words: [num_reqs, B] per-request ancestor-or-self words.
        B: Node-count ceiling (width of ``words``).
        window: The target's sliding window (see ``build_flex_tree_mask``);
            ``None`` keeps the window-less tree mask.
        depths: [num_reqs, B] per-request node depths, required iff ``window``
            is set.
        mask_mod: Prebuilt tree mask mod (see ``build_flex_tree_mask``); when
            provided it must close over stable pool tensors (the runner's
            persistent pools and doc_ids buffer), so torch compile guards
            hold across steps. Rebuilt from the per-step tensors otherwise.
        hint: The prebuilt ``BlockSparsityHint`` paired with ``mask_mod``.

    """
    if mask_mod is None or hint is None:
        mask_mod, hint = build_flex_tree_mask(
            num_reqs,
            C_per_req,
            words,
            B,
            metadata.doc_ids,
            window=window,
            depths=depths,
        )
    metadata.logical_mask_mod = mask_mod
    metadata.block_sparsity_hint = hint
    if window is not None:
        # The tree mask carries the (positional) window itself.
        metadata.sliding_window = None
    metadata.mask_mod = metadata.get_mask_mod()
    if metadata.direct_build:
        metadata.block_mask = metadata._build_block_mask_direct()
    else:
        metadata.block_mask = metadata.build_block_mask()
