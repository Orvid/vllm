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
    from tests.v1.worker.gpu.spec_decode.tree.helpers import make_manager

    return make_manager(
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        device=DEVICE,
    )


def _packed(tree: TreeDraft) -> torch.Tensor:
    """The builder's packed carry row: tokens | depths | parents | words |
    num_nodes."""
    num_nodes = tree.num_nodes
    assert num_nodes is not None
    return torch.cat(
        [
            tree.token_ids.reshape(-1),
            tree.depths.reshape(-1),
            tree.parents.reshape(-1),
            tree.words.reshape(-1),
            num_nodes.to(torch.long).reshape(1),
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


def _attn_group(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        layer_names=[name],
        kv_cache_spec=object(),
        backend=SimpleNamespace(
            get_name=lambda: "FAKE",
            get_builder_cls=lambda: SimpleNamespace(supports_tree_verify=True),
        ),
    )


def _windowed_layer() -> SimpleNamespace:
    def check_tree_verify() -> None:
        raise NotImplementedError("sliding window")

    return SimpleNamespace(impl=SimpleNamespace(check_tree_verify=check_tree_verify))


@pytest.mark.parametrize("windowed", ["draft", "target"])
def test_check_support_applies_layer_limits_to_the_target_only(windowed):
    """Drafter layers never attend tree rows, so a drafter layer the tree
    verify could not handle (e.g. a sliding window on FlashAttention) must not
    refuse tree verification; the same layer in the target still fails
    closed."""
    mgr = _manager()
    mgr.speculative_config = SimpleNamespace(use_tree=lambda: True)
    mgr.attn_groups = [[_attn_group("target.attn")], [_attn_group("draft.attn")]]
    plain = SimpleNamespace(impl=SimpleNamespace(check_tree_verify=lambda: None))
    mgr.vllm_config.compilation_config.static_forward_context = {
        "target.attn": _windowed_layer() if windowed == "target" else plain,
        "draft.attn": _windowed_layer() if windowed == "draft" else plain,
    }

    if windowed == "target":
        with pytest.raises(NotImplementedError):
            mgr.check_support({"draft.attn"})
    else:
        mgr.check_support({"draft.attn"})


def test_compaction_layout_takes_a_layers_declared_byte_runs():
    """A cache whose block layout the KV cache dtype does not imply declares
    its byte runs. DeepSeek-V4's indexer cache stores every entry's values
    and then every entry's scale, while the engine-wide dtype (fp8_ds_mla)
    describes the attention cache; relocating its accepted tree entries as one
    contiguous run would scramble them."""
    mgr = _manager()
    cache_config = SimpleNamespace(cache_dtype="fp8_ds_mla")
    mgr.vllm_config.compilation_config.static_forward_context = {
        "indexer.k_cache": SimpleNamespace(
            cache_config=cache_config, head_dim=132, tree_kv_segments=lambda: (128, 4)
        ),
        "swa_cache": SimpleNamespace(
            cache_config=cache_config, head_dim=512, packed_bytes_per_token=584
        ),
    }

    segments, _, _ = mgr.compaction_layout()

    assert segments == {"indexer.k_cache": (128, 4), "swa_cache": (576, 8)}


def test_deepseek_v4_caches_declare_their_tree_kv_segments():
    """The real DeepSeek-V4 caches declare the byte runs the KV-cache dtype
    cannot imply: the attention cache's 576 B values + 8 B scales, and the
    indexer cache's (head_dim - 4) values + 4 B scales."""
    from vllm.models.deepseek_v4.attention import (
        DeepseekV4Attention,
        DeepseekV4IndexerCache,
    )

    class _Attn(DeepseekV4Attention):
        def _o_proj(self, *args, **kwargs):
            raise NotImplementedError

        def forward_mqa(self, *args, **kwargs):
            raise NotImplementedError

        @classmethod
        def get_padded_num_q_heads(cls, num_heads: int) -> int:
            raise NotImplementedError

    attn = object.__new__(_Attn)
    attn.kv_cache_dtype = "fp8_ds_mla"
    assert attn.tree_kv_segments() == (576, 8)
    attn.kv_cache_dtype = "auto"
    assert attn.tree_kv_segments() is None

    indexer = object.__new__(DeepseekV4IndexerCache)
    indexer.head_dim = 132
    assert indexer.tree_kv_segments() == (128, 4)


def test_pp_relay_compacts_the_same_accepted_path():
    """Last stage vs earlier stage: the relayed accepted arenas, anchors and
    emitted counts drive the earlier stage's compaction, and the next trees
    and widths the last stage drafted are stored for its next load."""
    from tests.v1.worker.gpu.spec_decode.tree.helpers import FakeBlockTables

    num_reqs = 2
    idx_mapping = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    idx_mapping_np = np.array([0, 1], dtype=np.int64)
    anchors = torch.tensor([10, 20], dtype=torch.int32, device=DEVICE)
    arenas = torch.tensor([[0, 2, 4], [1, -1, -1]], dtype=torch.int64, device=DEVICE)
    num_sampled = torch.tensor([3, 1], dtype=torch.int32, device=DEVICE)
    tree_batch = SimpleNamespace(widths_np=np.array([2, 1]))

    def manager():
        mgr = _manager(max_num_reqs=4)
        mgr.req_states = SimpleNamespace(
            num_computed_tokens=SimpleNamespace(gpu=anchors)
        )
        mgr.block_tables = FakeBlockTables(
            [torch.zeros(num_reqs, 2, dtype=torch.long, device=DEVICE)]
        )
        mgr._kv_cache_views_by_name = {"layer.0": object()}
        calls = []
        mgr.tree_compaction = SimpleNamespace(
            compact=lambda *args, **kwargs: calls.append((args, kwargs))
        )
        return mgr, calls

    last, last_calls = manager()
    last.tree_verifier = SimpleNamespace(
        num_sampled=num_sampled, accepted_arenas=arenas
    )
    last.compact_tree_accepted_kv(
        SimpleNamespace(
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs,
            idx_mapping=idx_mapping,
            tree_batch=tree_batch,
        )
    )

    early, early_calls = manager()
    early.tree_pp_widths = np.zeros(4, dtype=np.int64)
    trees = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64, device=DEVICE)
    early.accept_relayed(
        np.array([2, 1]),
        np.array([True, True]),
        idx_mapping,
        idx_mapping_np,
        num_sampled,
        trees,
        arenas,
        tree_batch,
        anchors,
    )

    assert len(last_calls) == 1 and len(early_calls) == 1
    last_args, _ = last_calls[0]
    early_args, _ = early_calls[0]
    assert torch.equal(last_args[0], early_args[0])
    assert torch.equal(last_args[1], early_args[1])
    assert torch.equal(last_args[2], early_args[2])

    assert early.tree_valid[:num_reqs].tolist() == [True, True]
    assert torch.equal(early.tree_store[:num_reqs], trees)
    assert early.tree_pp_widths[:num_reqs].tolist() == [2, 1]
