# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for compacting the accepted chain's KV into canonical slots.

The KV-compaction primitive: after the tree verify accepts a chain,
accepted nodes' K/V still live at their scattered tree-block slots
``C + 1 + arena`` while inference reads context by ``position -> slot`` (slot
``C + depth``). These tests pin the batched ``TreeKVCompaction`` on GPU with
fake per-layer caches mirroring the engine's logical ``[B, H, N, C]`` LBNHC
view (physical storage ``[B, N, H, C]``): relocation, the already-canonical
skip, aliasing, kernel blocks, split slots, treeless requests, the slab
sizing and the reservation, all against a plain-torch reference.
"""

from types import SimpleNamespace

import pytest
import torch


def _make_batched_cache(group_specs, block_size, num_blocks, dtype=torch.float32):
    """Multi-group / multi-layer LBNHC cache sharing one raw backing.

    Each layer's view is ``as_strided`` over one ``buf`` exactly like
    ``create_kv_cache_views``: logical ``[num_blocks, heads, tokens_per_block,
    content]`` with per-slot-contiguous LBNHC strides. Returns ``(views,
    buf)`` where a physical slot ``s`` of a layer sits at flat element offset
    ``s * elems`` from the layer's base.
    """
    layers = [(name, h, d) for grp in group_specs for name, h, d in grp]
    total = sum(h * d for _, h, d in layers) * block_size * num_blocks
    buf = torch.zeros(total, dtype=dtype, device="cuda")
    views = {}
    offset = 0
    for name, h, d in layers:
        elems = h * d
        views[name] = torch.as_strided(
            buf,
            (num_blocks, h, block_size, d),
            (block_size * elems, d, elems, 1),
            storage_offset=offset,
        )
        offset += elems * block_size * num_blocks
    return views, buf


def _seed_kv(views, group_specs, block_size, num_slots):
    """Fill each layer's phys slots [0, num_slots) with a layer/slot-unique
    nonzero value, so a misplaced relocation (a moved slot's payload landing
    on the wrong physical slot) is detectable by ``torch.equal``."""
    layer_idx = 0
    for grp in group_specs:
        for name, h, d in grp:
            if name not in views:
                continue
            v = views[name]
            base = float(layer_idx * 100000)
            for s in range(num_slots):
                v[s // block_size, :, s % block_size, :].fill_(base + s + 1)
            layer_idx += 1


def _rand_chain_batch(R, W, num_blocks, seed):
    """Random realistic accepted chains.

    The verifier's accepted nodes are one tree path: distinct arenas with
    strictly increasing tree depths, so canonical slots ``C + depth`` are
    distinct and the gather->scatter result is deterministic (no two nodes
    write the same canonical slot). Existing non-path depth collisions (two
    accepted nodes sharing a depth) cannot come out of the verifier and would
    make "bit-identical to the reference" a racy, ill-defined assertion.
    """
    torch.manual_seed(seed)
    num_sampled = torch.randint(1, W + 1, (R,), dtype=torch.int32, device="cuda")
    accepted_arenas = torch.full((R, W + 1), -1, dtype=torch.long, device="cuda")
    num_computed = torch.randint(
        0, num_blocks - 2, (R,), dtype=torch.int32, device="cuda"
    )
    block_tables = torch.randint(0, num_blocks, (R, 6), dtype=torch.long, device="cuda")
    trees = []
    for r in range(R):
        n = int(num_sampled[r].item()) - 1
        depths = torch.zeros(W, dtype=torch.long, device="cuda")
        arena_order = torch.randperm(W)
        for j in range(1, n + 1):
            arena = int(arena_order[j - 1].item())
            accepted_arenas[r, j] = arena
            depths[arena] = j
        trees.append(SimpleNamespace(depths=depths))
    return num_sampled, accepted_arenas, num_computed, block_tables, trees


def _trees_batch(trees, R):
    """A TreeBatch-shaped stand-in for the compactor: widths (1 = has a tree)
    and the per-request depths the compact kernels read in place (per-request
    prefixes padded to the widest row, as the verifier's batches are)."""
    widths = torch.tensor(
        [1 if t is not None else 0 for t in trees],
        dtype=torch.int32,
        device="cuda",
    )
    w = max((t.depths.numel() if t is not None else 0 for t in trees), default=0) or 1
    rows = []
    for t in trees:
        row = (
            t.depths
            if t is not None
            else torch.zeros(0, dtype=torch.long, device="cuda")
        )
        if row.numel() < w:
            row = torch.cat(
                [row, torch.zeros(w - row.numel(), dtype=torch.long, device="cuda")]
            )
        rows.append(row)
    return SimpleNamespace(widths=widths, depths=torch.stack(rows))


def _old_compact_reference(
    views_by_name,
    group_specs,
    block_size,
    num_sampled,
    accepted_arenas,
    num_computed,
    block_tables,
    trees,
    R,
):
    """Plain-torch per-(request, group, layer) reference: gather each accepted
    node's payload from its scattered ``C + 1 + arena`` slot, scatter it to the
    canonical ``C + depth`` slot, and zero the scattered slots that are not
    themselves destinations."""
    for r in range(R):
        n_sampled = int(num_sampled[r].item())
        if n_sampled <= 1:
            continue
        n_acc = n_sampled - 1
        arenas = [int(a) for a in accepted_arenas[r, 1 : 1 + n_acc].tolist()]
        depths = [int(trees[r].depths[a].item()) for a in arenas]
        c = int(num_computed[r].item())
        bt = [int(b) for b in block_tables[r].tolist()]

        src = [
            bt[(c + 1 + a) // block_size] * block_size + (c + 1 + a) % block_size
            for a in arenas
        ]
        dst = [
            bt[(c + d) // block_size] * block_size + (c + d) % block_size
            for d in depths
        ]
        for grp in group_specs:
            for name, _, _ in grp:
                view = views_by_name.get(name)
                if view is None:
                    continue
                payload = [
                    view[s // block_size, :, s % block_size, :].clone() for s in src
                ]
                for d, val in zip(dst, payload):
                    view[d // block_size, :, d % block_size, :] = val
                for s in src:
                    if s not in dst:
                        view[s // block_size, :, s % block_size, :] = 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_compaction_matches_reference_bit_identical():
    """``TreeKVCompaction.compact`` (two fixed-shape all-layer launches) is
    bit-identical to the plain-torch per-(request, group, layer) reference on
    a multi-group / multi-layer LBNHC cache, across randomized batches that
    exercise relocation, the already-canonical skip, and the aliasing
    protection."""
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 5, 7
    block_size, num_blocks = 16, 64
    group_specs = [
        [("l.2", 2, 3), ("l.8", 2, 3), ("l.14", 2, 3)],
        [("l.4", 1, 5), ("l.10", 1, 5)],
        [("l.1", 4, 4)],
    ]
    for seed in range(6):
        views, buf = _make_batched_cache(group_specs, block_size, num_blocks)
        num_sampled, accepted_arenas, num_computed, block_tables, trees = (
            _rand_chain_batch(R, W, num_blocks, seed)
        )
        groups = [
            SimpleNamespace(
                layer_names=[n for n, _, _ in grp],
                kv_cache_spec=SimpleNamespace(block_size=block_size),
            )
            for grp in group_specs
        ]
        num_slots = int(num_computed.max().item()) + W + 2
        _seed_kv(views, group_specs, block_size, num_slots)
        torch.accelerator.synchronize()
        initial = buf.clone()
        _old_compact_reference(
            views,
            group_specs,
            block_size,
            num_sampled,
            accepted_arenas,
            num_computed,
            block_tables,
            trees,
            R,
        )
        torch.accelerator.synchronize()
        reference = buf.clone()
        buf.copy_(initial)
        torch.accelerator.synchronize()
        compactor = TreeKVCompaction(R, W, views, groups, torch.device("cuda"))
        compactor.compact(
            num_sampled,
            accepted_arenas,
            num_computed,
            [block_tables] * len(groups),
            R,
            _trees_batch(trees, R),
        )
        torch.accelerator.synchronize()
        assert torch.equal(buf, reference), f"seed {seed} diverged"
        # A single (slab, L)-grid pair covers the whole batch, and slabs tile
        # at whole-request boundaries (a W-multiple).
        assert compactor._slab >= R * W
        assert compactor._slab % W == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_compaction_head_major_blocks_match_slot_major():
    """A head-major block (each head's run for every slot in turn, e.g. b12x's
    separate K and V planes) compacts to the same logical cache as the
    slot-major LBNHC block, and the reservation for the head-major layout is
    exactly what it holds."""
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 5, 7
    block_size, num_blocks = 16, 64
    group_specs = [[("l.0", 2, 6), ("l.1", 2, 6)], [("l.2", 4, 3)]]
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=block_size),
        )
        for grp in group_specs
    ]
    for seed in range(4):
        slot_major, _ = _make_batched_cache(group_specs, block_size, num_blocks)
        head_major = {
            name: torch.zeros_like(view.contiguous())
            for name, view in slot_major.items()
        }
        assert head_major["l.0"].stride()[1] == block_size * 6
        num_sampled, accepted_arenas, num_computed, block_tables, trees = (
            _rand_chain_batch(R, W, num_blocks, seed)
        )
        num_slots = int(num_computed.max().item()) + W + 2
        _seed_kv(slot_major, group_specs, block_size, num_slots)
        for name, view in head_major.items():
            view.copy_(slot_major[name])
        compactors = []
        for views in (slot_major, head_major):
            compactors.append(
                TreeKVCompaction(R, W, views, groups, torch.device("cuda"))
            )
            compactors[-1].compact(
                num_sampled,
                accepted_arenas,
                num_computed,
                [block_tables] * len(groups),
                R,
                _trees_batch(trees, R),
            )
        torch.accelerator.synchronize()
        for name in slot_major:
            assert torch.equal(head_major[name], slot_major[name]), (seed, name)
    for compactor, layout in zip(
        compactors, (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)
    ):
        assert compactor._reserved_bytes == TreeKVCompaction.reserved_bytes(
            max_num_reqs=R,
            nodes_max=W,
            kv_cache_groups=_spec_groups(group_specs, block_size),
            kv_cache_layout=layout,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_compaction_kernel_blocks_smaller_than_group_blocks():
    """A backend whose kernel block is smaller than the group's block (b12x's
    64-slot pages in a hybrid model's larger attention blocks) gets block
    tables in kernel-block units; compaction must address slots through them,
    matching the reference on kernel blocks."""
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 5, 7
    kernel_block, num_blocks = 16, 64
    group_specs = [[("l.0", 2, 3), ("l.1", 2, 3)], [("l.2", 1, 4)]]
    # The groups' own blocks hold three kernel blocks each.
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=3 * kernel_block),
        )
        for grp in group_specs
    ]
    for seed in range(4):
        views, buf = _make_batched_cache(group_specs, kernel_block, num_blocks)
        num_sampled, accepted_arenas, num_computed, block_tables, trees = (
            _rand_chain_batch(R, W, num_blocks, seed)
        )
        num_slots = int(num_computed.max().item()) + W + 2
        _seed_kv(views, group_specs, kernel_block, num_slots)
        torch.accelerator.synchronize()
        initial = buf.clone()
        _old_compact_reference(
            views,
            group_specs,
            kernel_block,
            num_sampled,
            accepted_arenas,
            num_computed,
            block_tables,
            trees,
            R,
        )
        torch.accelerator.synchronize()
        reference = buf.clone()
        buf.copy_(initial)
        TreeKVCompaction(R, W, views, groups, torch.device("cuda")).compact(
            num_sampled,
            accepted_arenas,
            num_computed,
            [block_tables] * len(groups),
            R,
            _trees_batch(trees, R),
        )
        torch.accelerator.synchronize()
        assert torch.equal(buf, reference), f"seed {seed} diverged"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_compaction_treeless_requests_untouched():
    """Requests without a tree (or with no accepted chain) must leave their KV
    byte-for-byte untouched even when the batch otherwise compacts."""
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 4, 6
    block_size, num_blocks = 16, 64
    group_specs = [[("l.0", 2, 3)], [("l.1", 1, 4)]]
    views, buf = _make_batched_cache(group_specs, block_size, num_blocks)
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=block_size),
        )
        for grp in group_specs
    ]
    buf.fill_(3.5)
    snapshot = buf.clone()
    torch.manual_seed(9)
    accepted_arenas = torch.full((R, W + 1), -1, dtype=torch.long, device="cuda")
    num_computed = torch.zeros(R, dtype=torch.int32, device="cuda")
    block_tables = torch.zeros(R, 4, dtype=torch.long, device="cuda")
    num_sampled = torch.tensor([1, 3, 1, 1], dtype=torch.int32, device="cuda")
    trees = [
        None,
        SimpleNamespace(depths=torch.arange(W, device="cuda")),
        None,
        None,
    ]
    compactor = TreeKVCompaction(R, W, views, groups, torch.device("cuda"))
    compactor.compact(
        num_sampled,
        accepted_arenas,
        num_computed,
        [block_tables] * len(groups),
        R,
        _trees_batch(trees, R),
    )
    torch.accelerator.synchronize()
    assert torch.equal(buf, snapshot)


def _force_slab_budget(budget: int):
    """Context manager overriding TreeKVCompaction's scratch-budget class attr."""
    from contextlib import contextmanager

    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    @contextmanager
    def _cm():
        prev = TreeKVCompaction._ScratchBudgetBytes
        TreeKVCompaction._ScratchBudgetBytes = budget
        try:
            yield
        finally:
            TreeKVCompaction._ScratchBudgetBytes = prev

    return _cm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_compaction_multi_slab_aliasing_at_boundary():
    """Critical regression: a batch spanning several slabs must keep every
    intra-request aliased pair exact. Node A's canonical slot equals node B's
    scattered slot; with non-request-aligned slab tiling the earlier slab's
    scatter overwrites the later slab's source before its gather (moves
    already-moved bytes). Slabs now tile at whole-request (W-multiple)
    boundaries, so each aliased pair stays in one slab and the gather ->
    scatter ordering holds; the result must be byte-for-byte the per-request
    reference."""
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 24, 4
    block_size, num_blocks = 16, 256
    nb = 16  # C up to 23*6 + 6 -> slot < 152 -> block index < 10.
    # max_el = 4 (2x2 / 1x4), L = 2 -> row_bytes = 2 * 4 * 4 = 32.
    group_specs = [[("l.0", 2, 2)], [("l.1", 1, 4)]]
    views, buf = _make_batched_cache(group_specs, block_size, num_blocks)
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=block_size),
        )
        for grp in group_specs
    ]
    # Distinct C per request keeps every request's slots disjoint.
    num_computed = torch.arange(R, dtype=torch.int32, device="cuda") * 6
    block_tables = (
        torch.arange(0, nb * block_size, block_size, device="cuda")
        .unsqueeze(0)
        .expand(R, nb)
        .contiguous()
    )
    # num_sampled = 1 + the accepted nodes listed per request: a -1 arena
    # inside the accepted count would give two nodes the same canonical slot,
    # which the verifier never produces and which makes the result racy.
    num_sampled = torch.full((R,), 3, dtype=torch.int32, device="cuda")
    num_sampled[[6, 13, 19]] = 4
    accepted_arenas = torch.full((R, W + 1), -1, dtype=torch.long, device="cuda")
    trees = []
    for r in range(R):
        depths = torch.zeros(W, dtype=torch.long, device="cuda")
        if r in (6, 13, 19):
            # Requests straddling the old non-aligned boundaries (26/52/78 in
            # the pre-fix tiling). A realistic chain (distinct arenas,
            # strictly increasing depths) where BOTH nodes are real movers and
            # A's canonical slot equals B's scattered slot: A (entry 24/52/76,
            # pre-fix earlier slab) scatters C+1 over B's source, then B (entry
            # 26/54/78, pre-fix later slab) gathers C+1 -- so the pre-fix
            # tiling reads A's payload for B. Under request-aligned slabs the
            # pair stays in one gather->scatter slab and both relocations are
            # exact.
            accepted_arenas[r, 1] = 1
            accepted_arenas[r, 2] = 2
            accepted_arenas[r, 3] = 0  # B: src C+1 == A's dst C+1
            depths[1] = 1
            depths[2] = 2
            depths[0] = 3
        else:
            accepted_arenas[r, 1] = 0
            accepted_arenas[r, 2] = 1
            depths[0] = 1
            depths[1] = 2
        trees.append(SimpleNamespace(depths=depths))

    num_slots = int(num_computed.max().item()) + W + 2
    _seed_kv(views, group_specs, block_size, num_slots)
    torch.accelerator.synchronize()
    initial = buf.clone()
    _old_compact_reference(
        views,
        group_specs,
        block_size,
        num_sampled,
        accepted_arenas,
        num_computed,
        block_tables,
        trees,
        R,
    )
    torch.accelerator.synchronize()
    reference = buf.clone()
    buf.copy_(initial)
    torch.accelerator.synchronize()

    # L=2, max_el=4, itemsize=4 -> row_bytes=32; budget=26*32 -> raw slab 26
    # (< a=96, multi-slab) and NOT a W-multiple pre-fix.
    with _force_slab_budget(26 * 32):
        compactor = TreeKVCompaction(R, W, views, groups, torch.device("cuda"))
        assert compactor._slab < R * W  # the batch really spans slabs
        assert compactor._slab % W == 0  # and tiles at request boundaries
        compactor.compact(
            num_sampled,
            accepted_arenas,
            num_computed,
            [block_tables] * len(groups),
            R,
            _trees_batch(trees, R),
        )
    torch.accelerator.synchronize()
    bad = (buf != reference).nonzero().flatten()[:12].tolist()
    assert not bad, (
        f"elems {bad}: got {buf[bad].tolist()} want {reference[bad].tolist()} "
        f"initial {initial[bad].tolist()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_compaction_multi_slab_random_stress():
    """Randomized multi-slab stress: a batch spanning several request-aligned
    slabs must stay byte-for-byte identical to the per-request reference
    across seeds (relocation, already-canonical, and same-request aliasing
    included)."""
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 40, 5
    block_size, num_blocks = 16, 512
    nb = 24  # C up to 39*8 + 6 -> slot < 320 -> block index < 20.
    # max_el = 4 (2x2 / 1x4), L = 2 -> row_bytes = 32.
    group_specs = [[("l.0", 2, 2)], [("l.1", 1, 4)]]
    views, buf = _make_batched_cache(group_specs, block_size, num_blocks)
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=block_size),
        )
        for grp in group_specs
    ]
    block_tables = (
        torch.arange(0, nb * block_size, block_size, device="cuda")
        .unsqueeze(0)
        .expand(R, nb)
        .contiguous()
    )
    for seed in range(4):
        torch.manual_seed(seed)
        num_computed = torch.arange(R, dtype=torch.int32, device="cuda") * 8
        num_sampled = torch.randint(2, W + 1, (R,), dtype=torch.int32, device="cuda")
        accepted_arenas = torch.full((R, W + 1), -1, dtype=torch.long, device="cuda")
        trees = []
        for r in range(R):
            n = int(num_sampled[r].item()) - 1
            depths = torch.zeros(W, dtype=torch.long, device="cuda")
            # Realistic chain: distinct arenas, strictly increasing depths.
            arena_order = torch.randperm(W)
            for j in range(1, n + 1):
                arena = int(arena_order[j - 1].item())
                accepted_arenas[r, j] = arena
                depths[arena] = j
            trees.append(SimpleNamespace(depths=depths))
        _seed_kv(
            views,
            group_specs,
            block_size,
            int(num_computed.max().item()) + W + 2,
        )
        torch.accelerator.synchronize()
        initial = buf.clone()
        _old_compact_reference(
            views,
            group_specs,
            block_size,
            num_sampled,
            accepted_arenas,
            num_computed,
            block_tables,
            trees,
            R,
        )
        torch.accelerator.synchronize()
        reference = buf.clone()
        buf.copy_(initial)
        torch.accelerator.synchronize()
        # L=2, max_el=4, itemsize=4 -> row_bytes=32; budget=17*32=544 ->
        # raw slab 17, W-aligned to 15 (multiple of 5) < a=200 (multi-slab).
        with _force_slab_budget(17 * 32):
            compactor = TreeKVCompaction(R, W, views, groups, torch.device("cuda"))
            assert compactor._slab < R * W
            assert compactor._slab % W == 0
            compactor.compact(
                num_sampled,
                accepted_arenas,
                num_computed,
                [block_tables] * len(groups),
                R,
                _trees_batch(trees, R),
            )
        torch.accelerator.synchronize()
        assert torch.equal(buf, reference), f"seed {seed} diverged"


def _spec_groups(group_specs: list[list[tuple[str, int, int]]], block_size: int):
    """``kv_cache_groups`` stand-ins carrying the spec surface
    ``TreeKVCompaction.reserved_bytes`` reads, mirroring the fake views the
    tests build (per-group uniform ``num_heads``/``content``, float32)."""
    groups = []
    for grp in group_specs:
        heads, content = grp[0][1], grp[0][2]
        groups.append(
            SimpleNamespace(
                layer_names=[n for n, _, _ in grp],
                kv_cache_spec=SimpleNamespace(
                    block_size=block_size,
                    num_heads=heads,
                    state_content_size_bytes=content * 4,
                    dtype=torch.float32,
                ),
            )
        )
    return groups


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compaction_scratch_sized_precisely_one_shot():
    """The scratch is sized precisely from the model's real per-slot bytes and
    the ``max_num_reqs``-scaled plan, not the blanket 256 MB budget: on a
    typical batch the scratch covers the WHOLE max batch in one slab (``_slab
    == max_a``, a single ``(slab, L)`` gather -> scatter pair), and its element
    count equals ``slab * L * max_el``."""
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 8, 4
    block_size, num_blocks = 16, 64
    # L=3, max_el=6 (2*3), itemsize=4 -> row_bytes=72; max_a=32 -> one-shot
    # scratch of 32*72 = 2304 bytes, far below the 256 MB budget.
    group_specs = [
        [("l.0", 2, 3), ("l.1", 2, 3)],
        [("l.2", 1, 4)],
    ]
    views, _ = _make_batched_cache(group_specs, block_size, num_blocks)
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=block_size),
        )
        for grp in group_specs
    ]
    compactor = TreeKVCompaction(R, W, views, groups, torch.device("cuda"))
    max_a = R * W
    assert compactor._slab == max_a
    assert compactor._scratch.numel() == max_a * compactor._L * compactor._max_el
    assert compactor._scratch.numel() * compactor._scratch.element_size() == (
        max_a * 3 * 6 * 4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compaction_reserved_bytes_matches_actual():
    """The profiling reservation (:meth:`TreeKVCompaction.reserved_bytes`,
    computed from KV cache group specs BEFORE any KV tensor exists) must equal
    exactly what :meth:`__init__` carves/allocs for the equivalent views — the
    memory-profiling pass and the runtime compactor can never disagree."""
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 16, 5
    block_size, num_blocks = 16, 64
    # max_el = max(2*3, 1*4, 4*2) = 8; L = 2+1+2 = 5; itemsize 4.
    group_specs = [
        [("l.0", 2, 3), ("l.1", 2, 3)],
        [("l.2", 1, 4)],
        [("l.3", 4, 2), ("l.4", 4, 2)],
    ]
    views, _ = _make_batched_cache(group_specs, block_size, num_blocks)
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=block_size),
        )
        for grp in group_specs
    ]
    compactor = TreeKVCompaction(R, W, views, groups, torch.device("cuda"))
    # The spec-derived reservation (the "before the KV cache exists" number).
    spec_reserved = TreeKVCompaction.reserved_bytes(
        max_num_reqs=R,
        nodes_max=W,
        kv_cache_groups=_spec_groups(group_specs, block_size),
    )
    assert spec_reserved == compactor._reserved_bytes
    # The one-shot slab (R*W entries) fits in the default budget here.
    assert compactor._slab == R * W


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compaction_storage_carving_bit_identical():
    """The compactor built by carving its persistent buffers out of the
    profiling-phase storage (the serving path) is byte-for-byte identical to
    the per-(request, group, layer) reference, and every carved tensor lives
    inside that storage (zero net GPU memory beyond the reservation)."""
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W = 5, 7
    block_size, num_blocks = 16, 64
    group_specs = [
        [("l.2", 2, 3), ("l.8", 2, 3), ("l.14", 2, 3)],
        [("l.4", 1, 5), ("l.10", 1, 5)],
        [("l.1", 4, 4)],
    ]
    views, buf = _make_batched_cache(group_specs, block_size, num_blocks)
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=block_size),
        )
        for grp in group_specs
    ]
    seed = 3
    num_sampled, accepted_arenas, num_computed, block_tables, trees = _rand_chain_batch(
        R, W, num_blocks, seed
    )
    num_slots = int(num_computed.max().item()) + W + 2
    _seed_kv(views, group_specs, block_size, num_slots)
    torch.accelerator.synchronize()
    initial = buf.clone()
    _old_compact_reference(
        views,
        group_specs,
        block_size,
        num_sampled,
        accepted_arenas,
        num_computed,
        block_tables,
        trees,
        R,
    )
    torch.accelerator.synchronize()
    reference = buf.clone()
    buf.copy_(initial)
    torch.accelerator.synchronize()

    storage = torch.empty(
        TreeKVCompaction.reserved_bytes(
            max_num_reqs=R,
            nodes_max=W,
            kv_cache_groups=_spec_groups(group_specs, block_size),
        ),
        dtype=torch.uint8,
        device=torch.device("cuda"),
    )
    compactor = TreeKVCompaction(
        R, W, views, groups, torch.device("cuda"), storage=storage
    )
    # Every persistent buffer is a view into the reservation, at its layout
    # byte offset (data_ptr is the unambiguous byte-address check).
    base = storage.data_ptr()
    for name in (
        "src",
        "dst",
        "enter",
        "stale",
        "tree_depth",
        "has_tree",
        "scratch",
        "group_of",
        "elems",
        "layer_off",
    ):
        t = getattr(compactor, f"_{name}")
        off = compactor._layout[name][0]
        assert base + off <= t.data_ptr() < base + storage.numel(), name
        assert t.data_ptr() - base == off, name
        assert t.untyped_storage().data_ptr() == base, name
    compactor.compact(
        num_sampled,
        accepted_arenas,
        num_computed,
        [block_tables] * len(groups),
        R,
        _trees_batch(trees, R),
    )
    torch.accelerator.synchronize()
    assert torch.equal(buf, reference), "carved compactor diverged from reference"
    with pytest.raises(ValueError, match="reservation is too small"):
        TreeKVCompaction(
            R,
            W,
            views,
            groups,
            torch.device("cuda"),
            storage=storage[: max(1, storage.numel() // 2)],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_compaction_chain_width_vs_arena_span():
    """The plan is sized to the real accepted-chain width while the per-arena
    depth table keeps the full arena span — and the stale-scan aliasing check
    must index the depth table by the ARENA stride, not the chain width.

    A plan built with W (chain width) < arena_span (node arena space) must
    still relocate accepted nodes at deep arenas (>= W) bit-identically to the
    per-request reference. Request 1's accepted chain uses a deep arena (5)
    whose canonical slot equals the SOURCE slot of a later accepted node, so the
    reference must NOT zero that source (its data is an accepted destination).
    The depth-table read inside the aliasing scan is the discriminating detail:
    a chain-width stride (r*W + arena) would read another request's row for
    r >= 1 and misjudge the alias as stale, zeroing relocated KV.
    """
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
        TreeKVCompaction,
    )

    R, W, arena_span = 2, 2, 8
    block_size, num_blocks = 1, 128
    group_specs = [[("l.0", 2, 3), ("l.1", 1, 4)], [("l.2", 4, 2)]]
    views, buf = _make_batched_cache(group_specs, block_size, num_blocks)
    groups = [
        SimpleNamespace(
            layer_names=[n for n, _, _ in grp],
            kv_cache_spec=SimpleNamespace(block_size=block_size),
        )
        for grp in group_specs
    ]
    num_sampled = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    accepted_arenas = torch.full((R, W + 1), -1, dtype=torch.long, device="cuda")
    # Request 1 accepts node 5 (deep arena, past the chain width) at depth 2
    # (canonical slot C+2 == the next accepted node's source slot C+1+1), then
    # node 1 at depth 1 (canonical slot C+1). Node 1's source (C+2) holds the
    # relocated KV of node 5 and must NOT be zeroed by the stale scan.
    accepted_arenas[1, 1] = 5
    accepted_arenas[1, 2] = 1
    num_computed = torch.tensor([0, 0], dtype=torch.int32, device="cuda")
    # block tables: physical slot == block slot (identity map, block size 1).
    # Contiguous (a stride-0 expanded view would be indexed flat inside the
    # plan kernel and read the wrong row).
    block_tables = torch.arange(num_blocks, device="cuda").repeat(R, 1)
    trees: list[SimpleNamespace | None] = [
        None,
        SimpleNamespace(
            depths=torch.tensor(
                [0, 1, 0, 0, 0, 2, 0, 0], dtype=torch.long, device="cuda"
            )
        ),
    ]
    num_slots = arena_span + 2
    _seed_kv(views, group_specs, block_size, num_slots)
    torch.accelerator.synchronize()
    initial = buf.clone()
    _old_compact_reference(
        views,
        group_specs,
        block_size,
        num_sampled,
        accepted_arenas,
        num_computed,
        block_tables,
        trees,
        R,
    )
    torch.accelerator.synchronize()
    reference = buf.clone()
    buf.copy_(initial)
    torch.accelerator.synchronize()

    compactor = TreeKVCompaction(
        R, W, views, groups, torch.device("cuda"), arena_span=arena_span
    )
    assert compactor._tree_depth.shape == (R, arena_span)
    assert compactor._src.shape == (len(groups), R * W)
    compactor.compact(
        num_sampled,
        accepted_arenas,
        num_computed,
        [block_tables] * len(groups),
        R,
        _trees_batch(trees, R),
    )
    torch.accelerator.synchronize()
    assert torch.equal(buf, reference), "deep-arena accepted nodes diverged"
    # The reservation must agree with the split sizing.
    assert (
        TreeKVCompaction.reserved_bytes(
            max_num_reqs=R,
            nodes_max=arena_span,
            chain_w=W,
            kv_cache_groups=_spec_groups(group_specs, block_size),
        )
        == compactor._reserved_bytes
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compaction_moves_split_slots_and_accepted_scratch_entries():
    """Slots whose block stores each part for all slots in turn (values,
    then scales: DeepSeek-V4's fp8_ds_mla / indexer caches) move part by
    part; a compressed group (2 positions per entry, in-tree entries in
    per-node scratch) moves only the accepted boundary node's scratch entry
    to its canonical entry.

    Anchor C = 9, nodes: arena 0 and 1 at depth 1, arena 2 under arena 1 at
    depth 2; the walk accepts arenas 1, 2. Per-token slots 11, 12 move to 10,
    11 (slot 12 is zeroed). Arena 2 (position 11) completes entry
    (9 + 2) // 2 = 5; with 3 nodes its scratch entry is
    (9 + 1 + 3) // 2 + 1 + 2 = 9. The same group's ratio-4 layer (blocks of
    2 entries) moves its entry 3 + 1 + 2 = 6 to 11 // 4 = 2.
    """
    from vllm.v1.worker.gpu.spec_decode.tree.compaction import TreeKVCompaction

    torch.manual_seed(0)
    token_runs, entry_runs = (8, 4), (4, 2)
    token_cache = torch.randint(0, 256, (4, 4, 12), dtype=torch.uint8, device="cuda")
    entry_cache = torch.randint(0, 256, (4, 4, 6), dtype=torch.uint8, device="cuda")
    entry4_cache = torch.randint(0, 256, (4, 2, 6), dtype=torch.uint8, device="cuda")
    groups = [
        SimpleNamespace(
            layer_names=["tok"], kv_cache_spec=SimpleNamespace(block_size=4)
        ),
        SimpleNamespace(
            layer_names=["ent", "ent4"],
            kv_cache_spec=SimpleNamespace(
                block_size=8,
                kv_cache_specs={
                    "ent": SimpleNamespace(tokens_per_state=2),
                    "ent4": SimpleNamespace(tokens_per_state=4),
                },
            ),
        ),
    ]
    token_table = torch.tensor([[3, 1, 0, 2]], dtype=torch.int32, device="cuda")
    entry_table = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device="cuda")

    def slot_bytes(cache, runs, table, slot, n=4):
        """Byte views of each run of ``slot`` (one block = ``n`` slots)."""
        block = cache[int(table[0, slot // n])].flatten()
        out, off = [], 0
        for run in runs:
            out.append(block[off + (slot % n) * run : off + (slot % n + 1) * run])
            off += n * run
        return out

    expected_token = token_cache.clone()
    for src, dst in ((11, 10), (12, 11)):
        for d, s in zip(
            slot_bytes(expected_token, token_runs, token_table, dst),
            slot_bytes(token_cache, token_runs, token_table, src),
        ):
            d.copy_(s)
    for part in slot_bytes(expected_token, token_runs, token_table, 12):
        part.zero_()
    expected_entry = entry_cache.clone()
    for d, s in zip(
        slot_bytes(expected_entry, entry_runs, entry_table, 5),
        slot_bytes(entry_cache, entry_runs, entry_table, 9),
    ):
        d.copy_(s)
    expected_entry4 = entry4_cache.clone()
    for d, s in zip(
        slot_bytes(expected_entry4, entry_runs, entry_table, 2, n=2),
        slot_bytes(entry4_cache, entry_runs, entry_table, 6, n=2),
    ):
        d.copy_(s)

    segments = {"tok": token_runs, "ent": entry_runs, "ent4": entry_runs}
    compactor = TreeKVCompaction(
        1,
        2,
        {"tok": token_cache, "ent": entry_cache, "ent4": entry4_cache},
        groups,
        torch.device("cuda"),
        arena_span=3,
        layer_segments=segments,
        scratch_ratios=(2, 4),
        max_nodes=3,
    )
    compactor.compact(
        torch.tensor([3], dtype=torch.int32, device="cuda"),
        torch.tensor([[-1, 1, 2]], device="cuda"),
        torch.tensor([9], dtype=torch.int32, device="cuda"),
        [token_table, entry_table],
        1,
        _trees_batch(
            [SimpleNamespace(depths=torch.tensor([1, 1, 2], device="cuda"))], 1
        ),
    )
    assert torch.equal(token_cache, expected_token)
    assert torch.equal(entry_cache, expected_entry)
    assert torch.equal(entry4_cache, expected_entry4)
    assert (
        TreeKVCompaction.reserved_bytes(
            max_num_reqs=1,
            nodes_max=3,
            chain_w=2,
            kv_cache_groups=groups,
            layer_segments=segments,
            scratch_ratios=(2, 4),
        )
        == compactor._reserved_bytes
    )
