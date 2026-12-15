# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the torch TreeVerifier (traversal rule).


The verifier must reproduce ``tree_verify_reference`` exactly but vectorized
across requests: at each depth draw ONE token from the fully processed target
distribution at the current row, descend iff it is a child of the current node,
else emit it and stop (the same rule emits the leaf bonus on a fully accepted
path). Requests that stop early are masked out of later depths. The output
contract matches the rejection samplers: ``sampled [num_reqs, 1 + B]`` and
``num_sampled [num_reqs]`` (per-request accepted-emitted length).
"""

import numpy as np
import pytest
import torch

from tests.v1.worker.gpu.spec_decode.tree.reference_verifier import (
    tree_verify_reference,
)
from vllm.v1.worker.gpu.spec_decode.tree.tree_metadata import TreeBatch
from vllm.v1.worker.gpu.spec_decode.tree.tree_verifier import (
    TreeVerifier,
)


def _compute_tree_depths(parents: torch.Tensor) -> torch.Tensor:
    """A valid depth per arena (parents precede children; ``-1`` = anchor)."""
    b = parents.shape[0]
    depths = torch.empty(b, dtype=torch.long)
    for i in range(b):
        p = int(parents[i])
        depths[i] = depths[p] + 1 if p >= 0 else 1
    return depths


def _random_trees(
    num_reqs: int, B: int, vocab: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-request random valid trees with variable node counts.

    Node ``i`` gets a parent in ``[-1, i-1]`` (arena-order parents before
    children, ``-1`` = anchor child) and a token unique among its siblings.
    Unused arena rows carry the ``-2`` padding sentinel so they can never match
    a live node during traversal.
    """
    rng = torch.Generator().manual_seed(seed)
    token_ids = torch.zeros(num_reqs, B, dtype=torch.long)
    parents = torch.full((num_reqs, B), -2, dtype=torch.long)
    num_nodes = torch.zeros(num_reqs, dtype=torch.long)
    for r in range(num_reqs):
        b = int(torch.randint(1, B + 1, (1,), generator=rng).item())
        used: dict[int, set[int]] = {p: set() for p in range(-1, b)}
        for i in range(b):
            p = -1 if i == 0 else int(torch.randint(-1, i, (1,), generator=rng).item())
            tok = int(torch.randint(0, vocab, (1,), generator=rng).item())
            while tok in used[p]:
                tok = int(torch.randint(0, vocab, (1,), generator=rng).item())
            used[p].add(tok)
            token_ids[r, i] = tok
            parents[r, i] = p
        num_nodes[r] = b
    return token_ids, parents, num_nodes


def _reference_runs(
    target_logits: torch.Tensor,
    token_ids: torch.Tensor,
    parents: torch.Tensor,
    num_nodes: torch.Tensor,
    greedy: bool,
    seed: int | None = None,
    **sampling,
) -> tuple[list[list[int]], list[int]]:
    """Run ``tree_verify_reference`` per request on the unpadded rows."""
    out_lists: list[list[int]] = []
    num_accepted: list[int] = []
    for r in range(target_logits.shape[0]):
        b = int(num_nodes[r].item())
        out, nacc = tree_verify_reference(
            target_logits[r],
            token_ids[r, :b],
            parents[r, :b],
            greedy=greedy,
            seed=seed + r if seed is not None else None,
            **sampling,
        )
        out_lists.append(out)
        num_accepted.append(nacc)
    return out_lists, num_accepted


def _fake_tree_batch(entries, device):
    """Build a TreeBatch from per-request SimpleNamespace drafts."""
    n = len(entries)
    widths = np.array(
        [
            (e.token_ids.shape[0] if hasattr(e, "token_ids") else e.depths.shape[0])
            if e is not None
            else 0
            for e in entries
        ],
        dtype=np.int64,
    )
    W = int(widths.max()) if widths.size else 0
    tok = torch.zeros(n, W, dtype=torch.long, device=device)
    dep = torch.zeros(n, W, dtype=torch.long, device=device)
    par = torch.full((n, W), -2, dtype=torch.long, device=device)
    for r, e in enumerate(entries):
        if e is None:
            continue
        k = widths[r]
        tok[r, :k] = getattr(e, "token_ids", tok.new_zeros(k))
        dep[r, :k] = e.depths
        par[r, :k] = getattr(e, "parents", par[r, :k])
    arena = torch.arange(W, device=device).expand(n, W)
    words = torch.zeros(n, W, dtype=torch.long, device=device)
    num_nodes = torch.from_numpy(widths).to(device)
    return TreeBatch(
        token_ids=tok,
        depths=dep,
        parents=par,
        arena=arena,
        words=words,
        num_nodes=num_nodes,
        widths=num_nodes,
        widths_np=widths,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tree_verifier_matches_reference_greedy():
    torch.manual_seed(0)
    num_reqs, B, vocab = 7, 8, 96
    device = "cuda"
    token_ids, parents, num_nodes = _random_trees(num_reqs, B, vocab, seed=11)
    target_logits = torch.randn(num_reqs, 1 + B, vocab, device=device)
    token_ids = token_ids.to(device)
    parents = parents.to(device)
    num_nodes = num_nodes.to(device)

    tv = TreeVerifier(num_reqs, B, vocab, device)
    # Production path: draw every verify row (greedy = argmax), then walk.
    row_tokens = torch.argmax(target_logits, dim=-1).to(torch.long)
    sampled, num_sampled = tv.walk(row_tokens, token_ids, parents, num_nodes)

    out_lists, num_accepted = _reference_runs(
        target_logits, token_ids, parents, num_nodes, greedy=True
    )
    for r in range(num_reqs):
        assert int(num_sampled[r].item()) - 1 == num_accepted[r]
        assert sampled[r, : int(num_sampled[r].item())].tolist() == out_lists[r]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_builder_partial_tree_wide_buffer_verifies_losslessly():
    """A tree that exhausts its prefix space emits fewer live nodes than its
    buffer width; the STASHED 30-wide row must still verify losslessly because
    the verifier delimits by the live ``num_nodes`` (the inert tail is never
    matched). This is the per-request-width-below-ceiling decoupling: a
    request whose B_i is below the step's graph width lays out fewer nodes and
    the padding is inert."""
    from vllm.v1.worker.gpu.spec_decode.tree.selection.df2t import TreeBuilder

    torch.manual_seed(0)
    R, L, K, B, vocab = 2, 2, 2, 30, 128
    # K=2, L=2 -> 2 + 4 = 6 live prefixes, far below the B=30 buffer.
    scores = torch.randn(R, L, K, K, device="cuda")
    cand = torch.randint(0, vocab, (R, L, K), device="cuda")
    tb = TreeBuilder(R, L, K, B)
    tree = tb.build(scores, cand)
    assert tree.num_nodes is not None
    assert tree.token_ids.shape == (R, B)
    for r in range(R):
        assert int(tree.num_nodes[r].item()) <= 6 < B
        # Sanitize exactly as get_latest_tree_drafts does (inert tail).
        live = int(tree.num_nodes[r].item())
        tree.token_ids[r, live:].fill_(0)
        tree.depths[r, live:].zero_()
        tree.parents[r, live:].fill_(-2)
        tree.words[r, live:].zero_()

        target_logits = torch.randn(1, 1 + B, vocab, device="cuda")
        tv = TreeVerifier(1, B, vocab, torch.device("cuda"))
        row_tokens = torch.argmax(target_logits, dim=-1).to(torch.long)
        sampled, num_sampled = tv.walk(
            row_tokens,
            tree.token_ids[r : r + 1],
            tree.parents[r : r + 1],
            tree.num_nodes[r : r + 1],
        )
        # Lossless: the reference on the live rows matches the tree verify.
        out_ref, nacc_ref = tree_verify_reference(
            target_logits[0],
            tree.token_ids[r, :live].cpu(),
            tree.parents[r, :live].cpu(),
            greedy=True,
        )
        n = int(num_sampled[0].item())
        assert n - 1 == nacc_ref
        assert sampled[0, :n].tolist() == out_ref


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tree_verifier_chain_equals_greedy_walk_t0():
    """A chain-shaped tree (B=L, node i's parent is i-1) at T=0 reproduces the
    DFlash2 greedy-walk accepted sequence: walk positions, accept while the
    target argmax equals the drafted token, else emit the argmax and stop."""
    torch.manual_seed(3)
    device = "cuda"
    num_reqs, B, vocab = 4, 7, 80
    # Chain draft tokens (distinct) in arena order, token of node i.
    chain_tokens = torch.randint(0, vocab, (num_reqs, B), device=device)
    token_ids = chain_tokens.clone()
    parents = torch.stack(
        [torch.arange(-1, B - 1, dtype=torch.long, device=device)] * num_reqs
    )
    num_nodes = torch.full((num_reqs,), B, dtype=torch.long, device=device)
    target_logits = torch.randn(num_reqs, 1 + B, vocab, device=device)

    tv = TreeVerifier(num_reqs, B, vocab, device)
    row_tokens = torch.argmax(target_logits, dim=-1).to(torch.long)
    sampled, num_sampled = tv.walk(row_tokens, token_ids, parents, num_nodes)

    for r in range(num_reqs):
        # DFlash2 greedy walk, re-derived without any tree machinery.
        expected: list[int] = []
        u = -1
        for _d in range(B + 1):
            row = 0 if u == -1 else 1 + u
            a = int(torch.argmax(target_logits[r, row]).item())
            expected.append(a)
            if u + 1 < B and chain_tokens[r, u + 1].item() == a:
                u += 1
                continue
            break
        assert int(num_sampled[r].item()) == len(expected)
        assert sampled[r, : len(expected)].tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tree_verifier_stops_and_masks_early_done_requests():
    """A request whose anchor draw matches no tree child emits exactly one
    token (the anchor row draw) and is masked out of every later depth, so
    num_sampled == 1 and only the anchor column of its sampled row is written."""
    device = "cuda"
    # One request has an anchor whose argmax never matches any drafted token:
    # it emits exactly one token and num_sampled == 1.
    num_reqs, B, vocab = 2, 4, 32
    token_ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], device=device)
    parents = torch.tensor([[-1, 0, 1, 2], [-1, 0, 1, 2]], device=device)
    num_nodes = torch.full((num_reqs,), B, dtype=torch.long, device=device)
    # Request 0: anchor logits argmax = 7 which is not in the tree at all.
    logits0 = torch.randn(1 + B, vocab, device=device)
    logits0[0, :] = -100.0
    logits0[0, 7] = 10.0
    # Request 1: argmax at every row is a tree token, so a long acceptance.
    logits1 = torch.randn(1 + B, vocab, device=device)
    for i, t in enumerate([1, 2, 3, 4]):
        logits1[i, :] = -100.0
        logits1[i, t] = 10.0
    logits1[1 + B - 1, 5] = 30.0  # terminal bonus
    target_logits = torch.stack([logits0, logits1], dim=0)

    tv = TreeVerifier(num_reqs, B, vocab, device)
    row_tokens = torch.argmax(target_logits, dim=-1).to(torch.long)
    sampled, num_sampled = tv.walk(row_tokens, token_ids, parents, num_nodes)
    assert int(num_sampled[0].item()) == 1
    assert sampled[0, 0].item() == 7
    # Request 0 stops at depth 0: no later column of its row is written.
    assert sampled[0, 1:].tolist() == [0] * B
    assert int(num_sampled[1].item()) == B + 1
    assert sampled[1, : B + 1].tolist() == [1, 2, 3, 4, 5]
