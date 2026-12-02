# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Round-trip tests for carrying a per-request ``TreeDraft`` beside draft tokens.


The tree verify step needs the tree structure one engine step after it
is proposed. It rides the same hop as ``DraftTokenIds`` (worker -> scheduler ->
scheduled spec tokens) as plain python lists, so these tests pin the
list-ification and the set -> get -> recover seam.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.worker.gpu.spec_decode.tree.helpers import (
    build_tree_naive,
)
from vllm.v1.worker.gpu.spec_decode.tree.tree_metadata import TreeDraft
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler


def _tree(num_nodes: int = 4) -> TreeDraft:
    """A TreeDraft in real df2t shape: 1D int64 tensors plus num_nodes."""
    torch.manual_seed(0)
    scores = torch.randn(4, 4, 4)
    cand = torch.arange(4, dtype=torch.long).repeat(4, 1)
    tree = build_tree_naive(scores, cand, num_nodes, L=4)
    tree.num_nodes = torch.tensor([num_nodes], dtype=torch.int32)
    return tree


def _tree_on(device: str) -> TreeDraft:
    tree = _tree()
    num_nodes = tree.num_nodes
    assert num_nodes is not None
    return TreeDraft(
        token_ids=tree.token_ids.to(device),
        depths=tree.depths.to(device),
        parents=tree.parents.to(device),
        arena=tree.arena.to(device),
        words=tree.words.to(device),
        num_nodes=num_nodes.to(device),
    )


def _tree_with_token(tok: int, device: str) -> TreeDraft:
    """A one-node tree whose single token is ``tok`` (for stash tests)."""
    return TreeDraft(
        token_ids=torch.tensor([tok], dtype=torch.long, device=device),
        depths=torch.tensor([1], dtype=torch.long, device=device),
        parents=torch.tensor([-1], dtype=torch.long, device=device),
        arena=torch.tensor([0], dtype=torch.long, device=device),
        words=torch.tensor([1], dtype=torch.long, device=device),
        num_nodes=torch.tensor([1], dtype=torch.int32, device=device),
    )


def _packed(trees: list[TreeDraft]) -> torch.Tensor:
    """The builder's packed carry rows: tokens | depths | parents | words |
    num_nodes."""
    rows = []
    for t in trees:
        num_nodes = t.num_nodes
        assert num_nodes is not None
        rows.append(
            torch.cat(
                [
                    t.token_ids,
                    t.depths,
                    t.parents,
                    t.words,
                    num_nodes.to(torch.long).reshape(1),
                ]
            )
        )
    return torch.stack(rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tree_draft_carry_through_handler():
    h = DraftTokensHandler()
    tree = _tree_on("cuda")
    batch = SimpleNamespace(req_ids=["0"], has_structured_output_reqs=False)
    h.set_draft_tokens(
        batch,
        torch.zeros(1, 4, device="cuda", dtype=torch.long),
        tree_packed=_packed([tree]),
    )

    res = h.get_draft_tokens()
    assert res is not None
    assert res.req_ids == ["0"]
    assert res.draft_parents == [tree.parents.tolist()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_no_tree_path_returns_placeholders_unchanged():
    h = DraftTokensHandler()
    batch = SimpleNamespace(req_ids=["0", "1"], has_structured_output_reqs=False)
    h.set_draft_tokens(batch, torch.zeros(2, 3, device="cuda", dtype=torch.long))

    res = h.get_draft_tokens()
    assert res is not None
    assert res.req_ids == ["0", "1"]
    assert res.draft_token_ids == [[-1, -1, -1], [-1, -1, -1]]
    assert res.draft_parents is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tree_draft_carry_through_handler_batched():
    """The packed tree carry (worker -> scheduler) must produce exactly the
    drafted trees' parent lists per request, in batch order."""
    h = DraftTokensHandler()
    trees = [_tree_on("cuda"), _tree_on("cuda")]
    arrays = _packed(trees)
    batch = SimpleNamespace(req_ids=["0", "1"], has_structured_output_reqs=False)
    h.set_draft_tokens(
        batch, torch.zeros(2, 4, device="cuda", dtype=torch.long), tree_packed=arrays
    )

    res = h.get_draft_tokens()
    assert res is not None
    assert res.req_ids == ["0", "1"]
    assert res.draft_parents is not None
    for got, tree in zip(res.draft_parents, trees):
        assert got == tree.parents.tolist()

    # The stash is consumed by the take: a second take returns no trees.
    res2 = h.get_draft_tokens()
    assert res2 is not None and res2.draft_parents is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tree_draft_stash_overwrite_before_take_raises():
    """Stashing a second step's trees before the previous step's stash was
    taken must raise: the single pinned buffer is reused, so silently
    overwriting it would hand step N+1's trees to step N. The staged->taken
    ordering is the engine's graft contract, and this keeps it fail-closed."""
    h = DraftTokensHandler()
    batch = SimpleNamespace(req_ids=["a"], has_structured_output_reqs=False)
    nt = torch.zeros(1, 1, device="cuda", dtype=torch.long)

    def _arrays(tok: int):
        return _packed([_tree_with_token(tok, "cuda")])

    h.set_draft_tokens(batch, nt, tree_packed=_arrays(7))
    with pytest.raises(RuntimeError, match="never taken"):
        h.set_draft_tokens(batch, nt, tree_packed=_arrays(9))
    # The first stash is still intact; consuming it succeeds normally.
    res = h.get_draft_tokens()
    assert res is not None
    assert res.draft_parents is not None and res.draft_parents[0] == [-1]
    # And the normal set -> take -> set -> take cycle stays legal.
    h.set_draft_tokens(batch, nt, tree_packed=_arrays(11))
    res = h.get_draft_tokens()
    assert res is not None
    assert res.draft_parents is not None and res.draft_parents[0] == [-1]
