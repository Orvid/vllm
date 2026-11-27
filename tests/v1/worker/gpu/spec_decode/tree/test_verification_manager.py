# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeVerificationManager: state ownership and the runner-facing hooks.

The manager owns the tree-verify state the runner used to scatter across its
fields: the device tree carry, the per-request flags, the adaptive width
bookkeeping and the walk-side objects. These tests pin that ownership (the
runner's tree hooks delegate here) and the fail-closed lifecycle: a slot's
stale tree is reset on ``add_request``, drafts without a stashed tree raise
in ``load_trees``, and the carry round-trips through ``store_trees`` /
``load_trees``.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.tree.tree_metadata import (
    TreeBatch,
    TreeDraft,
)
from vllm.v1.worker.gpu.spec_decode.tree.verification import (
    TreeVerificationManager,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEVICE = torch.device("cuda")


def _manager(
    max_num_reqs: int = 4, max_num_tokens: int = 256
) -> TreeVerificationManager:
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
        max_model_len=512,
        vocab_size=128,
        device=DEVICE,
        use_pp=False,
        is_last_pp_rank=True,
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        cache_config=SimpleNamespace(),
    )
    mgr.speculative_config = None
    return mgr


def _packed(tree: TreeDraft) -> torch.Tensor:
    """The builder's packed carry row: tokens | depths | parents | words |
    num_nodes."""
    return torch.cat(
        [
            tree.token_ids.reshape(-1),
            tree.depths.reshape(-1),
            tree.parents.reshape(-1),
            tree.words.reshape(-1),
            tree.num_nodes.to(torch.long).reshape(1),
        ]
    ).reshape(1, -1)


def _tree(token: int = 7) -> TreeDraft:
    return TreeDraft(
        token_ids=torch.tensor([[token, token + 1]], dtype=torch.long, device=DEVICE),
        depths=torch.tensor([[1, 2]], dtype=torch.long, device=DEVICE),
        parents=torch.tensor([[-1, 0]], dtype=torch.long, device=DEVICE),
        arena=torch.tensor([[0, 1]], dtype=torch.long, device=DEVICE),
        words=torch.tensor([[1, 3]], dtype=torch.long, device=DEVICE),
        num_nodes=torch.tensor([2], dtype=torch.int32, device=DEVICE),
    )


def test_manager_add_request_resets_the_slot():
    """A reused request-state slot must not serve its previous occupant's
    tree: the flag, the PP width and the width controller are reset."""
    mgr = _manager()
    mgr.tree_valid[2] = True
    mgr.tree_pp_widths = np.zeros(mgr.max_num_reqs, dtype=np.int64)
    mgr.tree_pp_widths[2] = 3
    ctl = SimpleNamespace(added=[])
    mgr.tree_width_ctl = ctl  # type: ignore[assignment]

    def add_request(slot):
        ctl.added.append(slot)

    ctl.add_request = add_request  # type: ignore[method-assign]
    mgr.add_request(2)
    assert not mgr.tree_valid[2]
    assert mgr.tree_pp_widths[2] == 0
    assert ctl.added == [2]


def test_manager_tree_carry_roundtrip():
    """store_trees -> load_trees through the manager's device store, with
    the scheduled draft count trimming the tree width."""
    mgr = _manager(max_num_reqs=4)
    tree = _tree()
    packed = _packed(tree)
    ib = SimpleNamespace(
        idx_mapping=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        idx_mapping_np=np.array([1]),
        num_reqs=1,
    )
    mgr.store_trees(ib, packed)  # type: ignore[arg-type]
    assert mgr.tree_valid[1]
    tb = mgr.load_trees(
        ["r0"],
        torch.tensor([1], dtype=torch.int32, device=DEVICE),
        np.array([1]),
        np.array([2]),
    )
    assert isinstance(tb, TreeBatch)
    assert tb.widths_np.tolist() == [2]
    assert tb.token_ids[0].tolist() == tree.token_ids[0].tolist()
    assert tb.parents[0].tolist() == tree.parents[0].tolist()


def test_manager_load_trees_fails_closed_without_a_stash():
    """Scheduled drafts without a stashed tree raise, never a silent chain
    fallback."""
    mgr = _manager()
    with pytest.raises(RuntimeError, match="no drafted tree"):
        mgr.load_trees(
            ["r0"],
            torch.tensor([0], dtype=torch.int32, device=DEVICE),
            np.array([0]),
            np.array([2]),
        )
