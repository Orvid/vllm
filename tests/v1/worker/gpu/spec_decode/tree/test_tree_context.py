# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The model-agnostic tree verify context: row parents and committed paths."""

import pytest
import torch

from vllm.v1.attention.ops.tree_context import TreeVerifyContext
from vllm.v1.worker.gpu.spec_decode.tree.mixers import TreeRecurrentLayers

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEVICE = torch.device("cuda")


def _batch(ctx: TreeVerifyContext) -> torch.Tensor:
    """Request 0: a 3-row prefill chunk. Request 1: a tree of 4 nodes, node 0
    and 2 under the anchor, node 1 under 0, node 3 under 1."""
    qsl = torch.tensor([0, 3, 8], dtype=torch.int32, device=DEVICE)
    parents = torch.tensor(
        [[-2, -2, -2, -2], [-1, 0, -1, 1]], dtype=torch.int64, device=DEVICE
    )
    widths = torch.tensor([0, 4], dtype=torch.int64, device=DEVICE)
    ctx.fill(qsl, 2, parents, widths)
    return qsl


def test_row_parents_chain_rows_and_tree_rows():
    """Chain rows continue the previous row (the first continues the
    committed state); tree nodes continue their parent node's row, and the
    anchor's children continue the anchor row."""
    ctx = TreeVerifyContext(16, 4, max_depth=3, device=DEVICE)
    _batch(ctx)
    #  rows:            0   1  2 | 3(anchor) 4(n0) 5(n1) 6(n2) 7(n3)
    expected = [-1, 0, 1, -1, 3, 4, 3, 5]
    assert ctx.row_parent[:8].tolist() == expected
    assert ctx.tree_width[:2].tolist() == [0, 4]


def test_tree_rows_know_their_depth_anchor_and_path():
    """A tree row's path lists its ancestors by depth, ending with itself, so
    position-keyed lookups can resolve positions inside the tree; chain rows
    and anchors have no path."""
    ctx = TreeVerifyContext(16, 4, max_depth=3, device=DEVICE)
    _batch(ctx)
    assert ctx.row_depth[:8].tolist() == [0, 0, 0, 0, 1, 2, 1, 3]
    assert ctx.row_anchor[:8].tolist() == [-1, -1, -1, -1, 3, 3, 3, 3]
    paths = {
        row: ctx.path_rows[row, : ctx.row_depth[row]].tolist() for row in range(4, 8)
    }
    assert paths == {4: [4], 5: [4, 5], 6: [6], 7: [4, 5, 7]}


def test_row_mask_hides_only_non_ancestor_nodes():
    """A row's relative mask clears exactly the bits of the earlier tree nodes
    that are not its ancestors, and its position delta is how far its arena
    slot lies past its anchor-plus-depth position; chain rows see every
    earlier slot at their own position."""
    ctx = TreeVerifyContext(16, 4, max_depth=3, device=DEVICE)
    _batch(ctx)
    # n2 (row 6) hides n0 and n1 (1 and 2 slots back); n3 (row 7) hides n2.
    assert ctx.row_mask[:8].tolist() == [-1, -1, -1, -1, -1, -1, -1 ^ 0b110, -1 ^ 0b10]
    assert ctx.row_pos_delta[:8].tolist() == [0, 0, 0, 0, 0, 0, 2, 1]


def test_row_mask_of_the_64th_node_sees_its_anchor_by_distance():
    """Node arena 63 sits 64 slots past its anchor, beyond the mask's bits:
    the anchor stays visible through the always-visible far range, while the
    non-ancestor nodes inside the 64-slot span stay hidden."""
    ctx = TreeVerifyContext(80, 1, max_depth=64, device=DEVICE, max_width=64)
    qsl = torch.tensor([0, 65], dtype=torch.int32, device=DEVICE)
    parents = torch.full((1, 64), -1, dtype=torch.int64, device=DEVICE)
    ctx.fill(qsl, 1, parents, torch.tensor([64], dtype=torch.int64, device=DEVICE))
    assert ctx.row_mask[64].item() == 1
    assert ctx.row_pos_delta[64].item() == 63


def test_commit_lists_anchor_then_accepted_nodes():
    """The committed rows of a tree request are its anchor then the accepted
    nodes shallowest first; a request without a tree commits nothing."""
    ctx = TreeVerifyContext(16, 4, max_depth=3, device=DEVICE)
    qsl = _batch(ctx)
    accepted = torch.full((2, 5), -1, dtype=torch.int64, device=DEVICE)
    accepted[1, 1] = 0  # node 0 at depth 1
    accepted[1, 2] = 1  # node 1 at depth 2
    # Request 1's anchor sits at position 20; nodes at 20 + depth.
    positions = torch.arange(16, dtype=torch.int64, device=DEVICE)
    positions[3:8] = torch.tensor([20, 21, 22, 21, 23])
    commit = ctx.build_commit(accepted, qsl, positions)
    assert commit.num_rows.tolist() == [0, 3]
    assert commit.cu_rows.tolist() == [0, 0, 3]
    assert commit.rows[:3].tolist() == [3, 4, 5]
    assert commit.positions[:3].tolist() == [20, 21, 22]


def test_commit_after_a_larger_step_reads_only_this_steps_rows():
    """Commit buffers keep earlier, larger steps' rows past the valid ones;
    a smaller step's positions must not be read through them."""
    ctx = TreeVerifyContext(16, 4, max_depth=3, device=DEVICE)
    accepted = torch.full((2, 5), -1, dtype=torch.int64, device=DEVICE)
    accepted[1, 1:3] = torch.tensor([0, 1])
    ctx.build_commit(accepted, _batch(ctx), torch.arange(16, device=DEVICE))
    qsl = torch.tensor([0, 2], dtype=torch.int32, device=DEVICE)
    parents = torch.tensor([[-1]], dtype=torch.int64, device=DEVICE)
    ctx.fill(qsl, 1, parents, torch.tensor([1], dtype=torch.int64, device=DEVICE))
    accepted = torch.full((1, 5), -1, dtype=torch.int64, device=DEVICE)
    positions = torch.tensor([40, 41], dtype=torch.int64, device=DEVICE)
    commit = ctx.build_commit(accepted, qsl, positions)
    torch.accelerator.synchronize()
    assert commit.cu_rows.tolist() == [0, 1]
    assert commit.positions[:1].tolist() == [40]
    # The earlier step's rows (4, 5) are gone, so gathering any prefix of the
    # buffer stays inside this batch.
    assert (commit.rows[1:] == 0).all()


def test_rows_past_a_smaller_step_are_chain_rows():
    """A padded CUDA graph replays tree kernels over rows past the step's
    batch; an earlier, larger step's tree rows left there would pair a stale
    anchor row with this step's positions (DeepSeek-V4's indexer then reads
    far outside its cache)."""
    ctx = TreeVerifyContext(16, 4, max_depth=3, device=DEVICE)
    _batch(ctx)
    qsl = torch.tensor([0, 2], dtype=torch.int32, device=DEVICE)
    parents = torch.tensor([[-1]], dtype=torch.int64, device=DEVICE)
    ctx.fill(qsl, 1, parents, torch.tensor([1], dtype=torch.int64, device=DEVICE))
    assert ctx.row_depth.tolist() == [0, 1] + [0] * 14
    assert ctx.row_anchor.tolist() == [-1, 0] + [-1] * 14
    assert (ctx.row_mask[2:] == -1).all()
    assert (ctx.row_pos_delta[2:] == 0).all()


def test_commit_never_reads_past_a_narrow_trees_arenas():
    """A drafter deeper than the tree is wide (depth 8, 3 nodes): each
    request's accepted-arena row has 1 + 3 columns, and reading 1 + 8 of
    them would take the next request's column 0 for an accepted node."""
    ctx = TreeVerifyContext(16, 2, max_depth=8, device=DEVICE, max_width=3)
    assert ctx.max_depth == 3
    qsl = torch.tensor([0, 4, 8], dtype=torch.int32, device=DEVICE)
    parents = torch.tensor([[-1, 0, 1], [-1, 0, 1]], dtype=torch.int64, device=DEVICE)
    widths = torch.tensor([3, 3], dtype=torch.int64, device=DEVICE)
    ctx.fill(qsl, 2, parents, widths)
    accepted = torch.full((2, 4), -1, dtype=torch.int64, device=DEVICE)
    accepted[0, 1:] = torch.tensor([0, 1, 2])  # a full chain
    accepted[1, 0] = 2  # column 0 is unused; must not count for request 0
    positions = torch.arange(16, device=DEVICE)
    commit = ctx.build_commit(accepted, qsl, positions)
    assert commit.num_rows.tolist() == [4, 1]
    assert commit.rows[:5].tolist() == [0, 1, 2, 3, 4]


class _Recurrent:
    def __init__(self):
        self.stash = None
        self.commits: list = []

    def tree_stash_spec(self):
        return 8, torch.bfloat16

    def bind_tree_stash(self, stash):
        self.stash = stash

    def tree_commit(self, commit, attn_metadata, block_table, block_size):
        self.commits.append((block_table, block_size))


def test_recurrent_layers_get_stashes_and_their_groups_block_tables():
    """Each stateful layer gets a stash, and its commit receives its own
    kv-cache group's block table and state block size."""
    from types import SimpleNamespace

    layer = _Recurrent()
    layer.commits = []
    layers = TreeRecurrentLayers({"l0": layer}, max_rows=32, device=DEVICE)
    assert layer.stash is not None
    assert layer.stash.shape == (32, 8) and layer.stash.dtype == torch.bfloat16
    groups = [
        SimpleNamespace(layer_names=["attn"], kv_cache_spec=SimpleNamespace()),
        SimpleNamespace(
            layer_names=["l0"], kv_cache_spec=SimpleNamespace(block_size=16)
        ),
    ]
    layers.bind_kv_cache_groups(groups)
    tables = [torch.zeros(1), torch.ones(1)]
    layers.commit(None, None, tables)  # type: ignore[arg-type]
    assert layer.commits == [(tables[1], 16)]


def test_stateful_layer_without_tree_support_fails_closed():
    """A stateful mixer that cannot verify a tree would scan sibling branches
    as one sequence; refuse to serve rather than return wrong tokens."""
    with pytest.raises(ValueError, match="TreeRecurrentLayer"):
        TreeRecurrentLayers({"l0": object()}, max_rows=4, device=DEVICE)
