# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeVerificationManager: all tree-verify state and steps, out of the runner.

The model runner owns the decode pipeline; this manager owns everything about
verifying drafted trees against the target: the per-step tree structure
(``TreeVerifyContext``), the traversal ``TreeVerifier``, the accepted-KV
compaction reservation and compactor, the device tree carry, the recurrent
(mixer) commit, the adaptive verify-width controller and the PP width relay.
The runner's contact points are a handful of hooks (``add_request``,
``prepare_tree``, ``sample``, ``post_sample``, ``store_trees``/``load_trees``,
``accept_relayed``, ``draft_widths``, ``trim_verify_width``, profiling and
reservation), mirroring ``AdaptiveVerificationManager``. The manager reads
``input_batch`` / ``req_states`` / ``sampler`` only through the objects bound
by the constructor; it never imports the runner.
"""

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.config.compilation import CUDAGraphMode
from vllm.config.speculative import SpeculativeConfig
from vllm.config.vllm import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.ops.tree_context import TreeVerifyContext
from vllm.v1.attention.ops.tree_indexed import tree_accept_depth_cap
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    get_num_sampled_and_rejected,
)
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.cost_model import build_width_cost_table
from vllm.v1.worker.gpu.spec_decode.tree.adaptive_width import (
    TreeWidthController,
    default_profile_request_counts,
)
from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
    TreeKVCompaction,
    tree_kv_segments,
)
from vllm.v1.worker.gpu.spec_decode.tree.mixers import TreeRecurrentLayers
from vllm.v1.worker.gpu.spec_decode.tree.tree_metadata import TreeBatch
from vllm.v1.worker.gpu.spec_decode.tree.tree_verifier import TreeVerifier

logger = init_logger(__name__)


def tree_ensure_staged(
    *,
    use_tree: bool,
    num_draft_tokens: int,
    trees_staged: bool,
) -> None:
    """Fail closed when a tree decode batch schedules drafts without trees.

    Tree verification never populates ``draft_logits``, so a tree batch
    without its stashed trees cannot fall back to the chain rejection
    sampler (its ``q`` would be meaningless). A step that legitimately has
    no trees is the treeless/prefill path, which schedules no drafts and
    reaches the sampler before this guard; anything else that scheduled
    drafts must have staged its trees.
    """
    if use_tree and num_draft_tokens > 0 and not trees_staged:
        raise RuntimeError(
            "tree decode batch scheduled draft tokens but carried no stashed "
            "tree (the tree was dropped), so the tree-verify mask/rows have no "
            "tree to work from. Refusing to fall through to chain rejection "
            "sampling against meaningless draft_logits."
        )


def tree_logprobs(
    processed: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    accepted_arenas: torch.Tensor,
    cu_np: np.ndarray,
    state_idx_np: np.ndarray,
    max_num_logprobs: int,
    logprobs_mode: str,
    logprob_token_ids_state=None,
    max_per_req_token_ids: int = 0,
) -> LogprobsTensors | None:
    """Per-emitted-token logprobs for the tree verify block.

    Each emitted token (accepted path + the terminal/resampled token) was drawn
    from a specific verify row: the chain-depth-0 token from the anchor row
    (row ``0``) and the chain-depth-``d`` token (``d >= 1``) from row
    ``accepted_arenas[r, d] + 1`` — the last accepted node's target row, whose
    distribution conditions on exactly the accepted-chain prefix of length
    ``d``. Gathering the log-softmax of the processed rows at those draw rows
    gives the target logprob of every emitted token, with the same per-request
    ``num_logprobs + 1`` alternatives and rank semantics the plain sampler
    reports per generated token.

    Args:
        processed: ``[total verify rows, vocab]`` fully processed logits.
        sampled: ``[num_reqs, 1 + B]`` emitted tokens, per request.
        num_sampled: ``[num_reqs]`` emitted-token count per request.
        accepted_arenas: ``[num_reqs, 1 + B]`` accepted node arena per chain
            depth (``-1`` for the anchor and unpadded depths).
        cu_np: ``[num_reqs + 1]`` cumulative verify-row offset per request.
        state_idx_np: ``[num_reqs]`` request-state slot per request.
        max_num_logprobs: batch max of requested logprobs (``NO_LOGPROBS``
            when none).
        logprobs_mode: the sampler's ``logprobs_mode``.
        logprob_token_ids_state: per-request custom ``logprob_token_ids``
            state (optional).
        max_per_req_token_ids: max custom logprob token ids per request.

    Returns:
        ``LogprobsTensors`` over the flattened emitted tokens with
        ``cu_num_generated_tokens`` partitioning them per request in batch
        order, or ``None`` when no request asked for logprobs.

    """
    if max_num_logprobs == NO_LOGPROBS:
        return None
    num_reqs = len(cu_np) - 1
    device = processed.device
    ns = num_sampled[:num_reqs]
    # One host read: the emitted-count mirror drives both the zero-length
    # short-circuit and the per-request output offsets (this path is host
    # bound by the logprobs outputs it produces anyway).
    ns_np = ns.cpu().numpy()
    total = int(ns_np.sum())
    if total == 0:
        return None
    # One batched device gather instead of per-request/per-token host reads:
    # emitted depth ``d`` of request ``r`` draws from the row of its accepted
    # node's target row (``cu[r] + arena + 1``, or the anchor row 0).
    depth = torch.arange(sampled.shape[1], device=device).expand(num_reqs, -1)
    active = depth < ns[:, None]
    # ``accepted_arenas`` is sized by the tree node budget; this step's walk
    # emits at most its widest tree.
    arenas = accepted_arenas[:num_reqs, : sampled.shape[1]]
    row_offset = torch.where(arenas >= 0, arenas + 1, 0)
    row_idx = (
        torch.tensor(cu_np[:num_reqs], dtype=torch.int64, device=device)[:, None]
        + row_offset
    )
    draw_dist = processed[row_idx[active]]
    flat_tokens_t = sampled[active]
    cu = [0]
    for r in range(num_reqs):
        cu.append(cu[-1] + int(ns_np[r]))
    state_map = torch.tensor(
        np.repeat(state_idx_np[:num_reqs], ns_np),
        dtype=torch.int32,
        device=device,
    )
    return compute_topk_scores(
        draw_dist,
        max_num_logprobs,
        flat_tokens_t,
        cu,
        logprob_token_ids_state=logprob_token_ids_state,
        expanded_idx_mapping=state_map,
        max_per_req_token_ids=max_per_req_token_ids,
        logits_mode=logprobs_mode in ("raw_logits", "processed_logits"),
    )


@triton.jit
def _tree_chain_context_kernel(
    token_ids_ptr,  # [R, W] int64, row stride ``stride``
    parents_ptr,  # [R, W] int64 (parent arena, -1 = anchor child)
    num_nodes_ptr,  # [R] live node count
    cu_ptr,  # [R] first logits row per request
    chain_len_ptr,  # [num_logits] int32
    chain_ptr,  # [num_logits, CW] int32
    W,
    stride,
    CW,
):
    r = tl.program_id(0).to(tl.int64)
    a = tl.program_id(1).to(tl.int64)
    if a >= tl.load(num_nodes_ptr + r):
        return
    row = tl.load(cu_ptr + r).to(tl.int64) + 1 + a
    # Depth = number of hops to the anchor (parents precede children, so the
    # walk is at most W hops).
    depth = 0
    u = a
    while (u >= 0) & (depth < W):
        depth += 1
        u = tl.load(parents_ptr + r * stride + u)
    tl.store(chain_len_ptr + row, depth)
    col = depth - 1
    u = a
    while (u >= 0) & (col >= 0):
        tl.store(chain_ptr + row * CW + col, tl.load(token_ids_ptr + r * stride + u))
        col -= 1
        u = tl.load(parents_ptr + r * stride + u)


def tree_chain_context(
    cu_np: np.ndarray | Sequence[int],
    b_max: int,
    device: torch.device,
    tree_batch: TreeBatch,
    cu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tree-correct accepted-chain context for the tree verify block.

    The additive logits processors (penalties, bad words, thinking budget and
    custom processors) assume a linear draft chain: a row's "already emitted"
    prefix is the contiguous arena-order rows before it. Under a tree that is
    wrong — siblings and other branches sit in arena order, and are not on the
    accepted chain — so every verify row gets an explicit accepted-prefix table
    instead.

    For request r's block rows ``[cu[r], cu[r+1])`` (row 0 = anchor, row
    ``1 + a`` = node ``a``), the chain context of a node at tree depth d is the
    d accepted draft tokens on the path from the anchor to the node (its
    ancestors plus itself, in depth order) — exactly the context a chain
    decoder would have accumulated for that draw. The anchor row (and any
    padding row of a partial tree) has an empty chain.

    Args:
        cu_np: ``[num_reqs + 1]`` host cumulative logits offsets.
        b_max: chain-prefix table width (widest tree).
        device: device of the returned tables.
        tree_batch: the batched form of the batches' trees.
        cu: optional device copy of ``cu_np`` (``[>= num_reqs]`` int).

    Returns:
        ``(chain_prefix_len, chain_prefix)``: ``chain_prefix_len`` is ``[total
        logits]`` int32, ``chain_prefix`` ``[total logits, b_max]`` int32 with
        the node's depth-order accepted tokens at ``[row, :len]``.

    """
    num_logits = int(cu_np[-1])
    chain_len_t = torch.zeros(num_logits, dtype=torch.int32, device=device)
    chain_t = torch.zeros(num_logits, b_max, dtype=torch.int32, device=device)
    if num_logits == 0:
        return chain_len_t, chain_t
    num_reqs = len(cu_np) - 1
    token_ids = tree_batch.token_ids
    parents = tree_batch.parents
    num_nodes = tree_batch.num_nodes
    W = token_ids.shape[1]
    if cu is None:
        cu = async_tensor_h2d(np.asarray(cu_np, dtype=np.int64), device=device)
    assert token_ids.stride(0) == parents.stride(0)
    _tree_chain_context_kernel[(num_reqs, W)](
        token_ids,
        parents,
        num_nodes.contiguous(),
        cu,
        chain_len_t,
        chain_t,
        W,
        token_ids.stride(0),
        b_max,
    )
    return chain_len_t, chain_t


class TreeVerificationManager:
    """Owns the tree-verify state and steps of the model runner.

    Args:
        vllm_config: The engine config (speculative config and the static
            forward context of the compiled layers).
        max_num_reqs: Request-state slots.
        max_num_tokens: Batch token ceiling.
        max_model_len: Context length.
        vocab_size: Target vocabulary size.
        device: Device of the buffers.
        use_pp: Whether the worker is a pipeline-parallel stage.
        is_last_pp_rank: Whether this stage drafts and walks.
        parallel_config: The parallel config (TP size for the width choice).
        cache_config: The cache config (resolved KV layout for the compaction
            reservation).

    The runner binds the sampler, request states, block tables and the
    speculator after they exist (``bind``), the KV cache views at cache
    initialization (``init_kv_cache``) and the attention groups at load time
    (``bind_attn_groups``).

    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
        vocab_size: int,
        device: torch.device,
        use_pp: bool,
        is_last_pp_rank: bool,
        parallel_config: Any,
        cache_config: Any,
    ) -> None:
        self.vllm_config = vllm_config
        self.speculative_config: SpeculativeConfig | None = (
            vllm_config.speculative_config
        )
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.max_model_len = max_model_len
        self.vocab_size = vocab_size
        self.device = device
        self.use_pp = use_pp
        self.is_last_pp_rank = is_last_pp_rank
        self.parallel_config = parallel_config
        self.cache_config = cache_config

        # Bound by the runner (see ``bind``/``bind_attn_groups``): the decode
        # pipeline objects the verify steps read.
        self.sampler: Any = None
        self.req_states: Any = None
        self.block_tables: Any = None
        self.speculator: Any = None
        self.attn_groups: Any = None
        self.kv_cache_config: KVCacheConfig | None = None
        self._kv_cache_views_by_name: dict[str, Any] | None = None

        # Tree device-resident carry: one packed row per request state
        # (tokens | depths | parents | words | num_nodes, see TreeBuilder),
        # written after each draft and gathered by the next step's
        # prepare_inputs; the host flag marks slots holding a current tree.
        self.tree_store: torch.Tensor | None = None
        self.tree_valid = np.zeros(self.max_num_reqs, dtype=bool)
        # The verify step's attention metadata, read by the recurrent commit.
        self.step_attn_metadata: Any = None
        # tree-traversal verifier (used only when tree verification is on).
        self.tree_verifier: TreeVerifier | None = None
        # Accepted-KV compactor and its memory-profiling reservation (see
        # ``reserve_compaction`` / ``init_kv_cache``). The reservation is
        # allocated during the profiling phase so the compactor buffers are
        # inside the GPU reservation; the compactor itself reuses that storage
        # once the real KV caches exist.
        self.tree_compaction: TreeKVCompaction | None = None
        self._tree_compaction_storage: torch.Tensor | None = None
        # Adaptive tree verify width: the uniform decode query lengths a step
        # may run at, and the width chooser.
        self.tree_width_ctl: TreeWidthController | None = None
        self.tree_pp_widths: np.ndarray | None = None
        self.tree_step_pure = False
        # The verify batch's per-row tree structure, and the target's
        # stateful mixers, which commit accepted paths themselves.
        self.tree_ctx: TreeVerifyContext | None = None
        self.tree_recurrent: TreeRecurrentLayers | None = None

    # -- construction phases -------------------------------------------------

    def bind(
        self,
        *,
        sampler: Any = None,
        req_states: Any = None,
        block_tables: Any = None,
        speculator: Any = None,
    ) -> None:
        """Bind the decode pipeline objects the verify steps read. Each piece
        is bound as the runner builds it (the speculator at load time, the
        sampler after it, the block tables with the KV cache)."""
        if sampler is not None:
            self.sampler = sampler
        if req_states is not None:
            self.req_states = req_states
        if block_tables is not None:
            self.block_tables = block_tables
        if speculator is not None:
            self.speculator = speculator

    def bind_attn_groups(self, attn_groups: Any) -> None:
        self.attn_groups = attn_groups

    def check_support(self, draft_layers: set[str]) -> None:
        """Refuse tree verification when a target attention group could not
        keep tree rows apart: its builder must declare it can build
        tree-correct metadata (``supports_tree_verify``). Stateful mixers
        commit through ``TreeRecurrentLayers`` instead."""
        spec = self.speculative_config
        if spec is None or not spec.use_tree():
            return
        assert self.attn_groups is not None
        unsupported = sorted(
            {
                group.backend.get_name()
                for groups in self.attn_groups
                for group in groups
                if not set(group.layer_names) <= draft_layers
                and not isinstance(group.kv_cache_spec, MambaSpec)
                and not group.backend.get_builder_cls().supports_tree_verify
            }
        )
        if unsupported:
            raise ValueError(
                "speculative tree verification needs every target attention "
                "backend to keep tree rows apart, but these do not support it: "
                f"{unsupported}."
            )
        # Per-layer limits (windows, ALiBi) apply to the target only: drafter
        # layers never attend tree rows.
        layers = self.vllm_config.compilation_config.static_forward_context
        for groups in self.attn_groups:
            for group in groups:
                for name in group.layer_names:
                    if name in draft_layers:
                        continue
                    impl = getattr(layers.get(name), "impl", None)
                    check = getattr(impl, "check_tree_verify", None)
                    if check is not None:
                        check()

    def init_tree(
        self,
        *,
        decode_query_len: int,
        draft_attn_layer_names: set[str],
        static_forward_context: Any,
    ) -> set[int]:
        """Tree state that needs the loaded model (the speculator's draft
        layers and the compiled layers), called at load time. Returns the
        uniform decode query lengths the step may run at (the adaptive width
        ladder when enabled)."""
        spec = self.speculative_config
        decode_query_lens = {decode_query_len}
        if spec is not None and spec.use_tree() and spec.adaptive_tree_width:
            ladder = spec.tree_verify_width_ladder
            decode_query_lens = {1 + w for w in ladder}
            # Under pipeline parallelism the drafting (last) stage chooses
            # the width and reports only that many drafts to the scheduler,
            # so every stage verifies the same width.
            if len(ladder) > 1 and self.use_pp:
                # Per request state: its next step's verify width (0 = the
                # full width), chosen by the last stage as it drafts.
                self.tree_pp_widths = np.zeros(self.max_num_reqs, dtype=np.int64)
            if len(ladder) > 1 and self.is_last_pp_rank:
                self.tree_width_ctl = TreeWidthController(
                    ladder,
                    self.max_num_reqs,
                    self.device,
                    tp_size=self.parallel_config.tensor_parallel_size,
                )
        if spec is not None and spec.use_tree():
            assert spec.max_tree_depth is not None
            self.tree_ctx = TreeVerifyContext(
                self.max_num_tokens,
                self.max_num_reqs,
                spec.max_tree_depth,
                self.device,
                max_width=spec.tree_nodes_max,
            )
            recurrent = {
                name: layer
                for name, layer in static_forward_context.items()
                if isinstance(layer, MambaBase) and name not in draft_attn_layer_names
            }
            if recurrent:
                if self.use_pp:
                    raise NotImplementedError(
                        "tree verification of recurrent layers under pipeline "
                        "parallelism (earlier stages do not commit their state)"
                    )
                self.tree_recurrent = TreeRecurrentLayers(
                    recurrent,
                    min(
                        self.max_num_tokens,
                        self.max_num_reqs * spec.tree_decode_width,
                    ),
                    self.device,
                )
        return decode_query_lens

    def init_verifier(self, spec: SpeculativeConfig) -> None:
        """Build the traversal verifier and bind it to the drafter."""
        if not spec.use_tree():
            return
        nodes_max = spec.tree_nodes_max
        max_depth = spec.max_tree_depth
        assert max_depth is not None
        self.tree_verifier = TreeVerifier(
            self.max_num_reqs,
            nodes_max,
            self.vocab_size,
            self.device,
            num_rounds=min(nodes_max, max_depth) + 1,
        )
        self.speculator.bind_verifier(self.tree_verifier)

    def init_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        kv_views_by_name: dict[str, Any],
        is_profiling: bool,
    ) -> None:
        """Bind the KV cache: the recurrent layers' cache groups and the
        compactor carved out of the profiling-phase reservation."""
        self.kv_cache_config = kv_cache_config
        self._kv_cache_views_by_name = kv_views_by_name
        if self.tree_recurrent is not None:
            self.tree_recurrent.bind_kv_cache_groups(kv_cache_config.kv_cache_groups)
        if not is_profiling and self.speculative_config is not None:
            spec = self.speculative_config
            if spec.use_tree():
                self._init_tree_compaction()

    # -- per-request lifecycle -------------------------------------------------

    def add_request(self, req_index: int) -> None:
        """A reused request-state slot must not serve its previous occupant's
        drafted tree."""
        self.tree_valid[req_index] = False
        if self.tree_pp_widths is not None:
            self.tree_pp_widths[req_index] = 0
        if self.tree_width_ctl is not None:
            self.tree_width_ctl.add_request(req_index)

    # -- drafted-tree carry -----------------------------------------------------

    def store_trees(self, input_batch: InputBatch, tree_packed: torch.Tensor) -> None:
        """Keep this step's drafted trees on device, per request state."""
        if self.tree_store is None:
            self.tree_store = torch.zeros(
                self.max_num_reqs,
                tree_packed.shape[1],
                dtype=tree_packed.dtype,
                device=self.device,
            )
        self.tree_store[input_batch.idx_mapping] = tree_packed
        self.tree_valid[input_batch.idx_mapping_np] = True
        if self.tree_width_ctl is not None:
            logp, depths = self.speculator.tree_path_stats(input_batch.num_reqs)
            self.tree_width_ctl.record_trees(
                input_batch.idx_mapping,
                input_batch.idx_mapping_np,
                logp,
                depths,
            )

    def load_trees(
        self,
        req_ids: list[str],
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        num_draft_tokens_per_req: np.ndarray,
    ) -> TreeBatch | None:
        """Gather the scheduled requests' trees from the device store.

        A request's tree width is its scheduled draft count (the scheduler may
        trim drafts; arena order is prefix-closed, so the first ``n`` nodes are
        a valid tree).
        """
        scheduled = num_draft_tokens_per_req > 0
        if not scheduled.any():
            return None
        missing = scheduled & ~self.tree_valid[idx_mapping_np]
        if missing.any():
            raise RuntimeError(
                "tree decode batch scheduled draft tokens for requests "
                f"{[r for r, m in zip(req_ids, missing) if m]} that have no "
                "drafted tree; refusing to verify drafts without a tree."
            )
        assert self.tree_store is not None
        return TreeBatch.from_store(
            self.tree_store, idx_mapping, num_draft_tokens_per_req
        )

    def draft_widths(
        self, input_batch: InputBatch, pp_tree_width: int | None
    ) -> np.ndarray | None:
        """The widths the drafted trees are verified at this step (the
        pipeline-parallel width choice), recorded per request state; ``None``
        without adaptive-width PP."""
        if self.tree_pp_widths is None:
            return None
        tree_widths = np.full(input_batch.num_reqs, pp_tree_width or 0)
        self.tree_pp_widths[input_batch.idx_mapping_np] = tree_widths
        return tree_widths

    def accept_relayed(
        self,
        tree_widths: np.ndarray | None,
        keep_np: np.ndarray,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        num_sampled: torch.Tensor,
        tree_packed: torch.Tensor | None,
        accepted_arenas: torch.Tensor | None,
        tree_batch: Any,
        tree_anchors: torch.Tensor | None,
    ) -> None:
        """Earlier PP stage, tree verification: commit a verify the last
        stage walked and keep the trees it drafted next.

        Compacts this stage's tree KV with the last stage's accepted arenas
        (as ``compact_tree_accepted_kv`` does there), then stores the next
        trees for this stage's ``load_trees``. Requests freed since the
        verify (``keep_np`` false) are skipped: their blocks may be reused.
        """
        keep = torch.as_tensor(keep_np, device=self.device)
        if accepted_arenas is not None and tree_batch is not None:
            assert tree_anchors is not None
            compaction = self.tree_compaction
            if compaction is not None:
                assert self.block_tables is not None
                num_reqs = idx_mapping.shape[0]
                block_tables = self.block_tables.gather_block_tables(
                    idx_mapping, num_reqs_padded=num_reqs
                )
                compaction.compact(
                    torch.where(keep, num_sampled, 1),
                    accepted_arenas,
                    tree_anchors,
                    block_tables,
                    num_reqs,
                    tree_batch,
                )
        if tree_packed is not None:
            if self.tree_store is None:
                self.tree_store = torch.zeros(
                    self.max_num_reqs,
                    tree_packed.shape[1],
                    dtype=tree_packed.dtype,
                    device=self.device,
                )
            rows = idx_mapping_np[keep_np]
            self.tree_store[torch.as_tensor(rows, device=self.device)] = tree_packed[
                keep
            ]
            self.tree_valid[rows] = True
            if self.tree_pp_widths is not None and tree_widths is not None:
                self.tree_pp_widths[rows] = tree_widths[keep_np]

    # -- per-step prepare -------------------------------------------------------

    def prepare_tree(
        self,
        query_start_loc: torch.Tensor,
        num_reqs: int,
        tree_batch: TreeBatch | None,
    ) -> None:
        """Publish the step's tree structure into the persistent context."""
        if self.tree_ctx is None or tree_batch is None:
            return
        self.tree_ctx.step_width = int(tree_batch.widths_np.max())
        self.tree_ctx.fill(
            query_start_loc,
            num_reqs,
            tree_batch.parents,
            tree_batch.widths,
            tree_batch.widths_np,
        )

    def set_dummy_step_width(self, uniform_query_len: int | None) -> None:
        """A dummy step fills no trees; size tree kernels for its widest."""
        if self.tree_ctx is not None:
            self.tree_ctx.step_width = (
                uniform_query_len - 1
                if uniform_query_len is not None
                else self.tree_ctx.max_width
            )

    # -- adaptive width ---------------------------------------------------------

    def trim_verify_width(self, scheduler_output: SchedulerOutput) -> SchedulerOutput:
        """Verify only each tree's first ``w`` nodes this step.

        ``w`` comes from the adaptive width controller. Trees are best-first,
        so any prefix is a valid tree. The scheduler's own output is left
        untouched: it rolls back the trimmed drafts as rejected ones.
        Structured-output batches keep the full width, since their grammar
        bitmask rows were built for every scheduled draft.
        """
        ctl = self.tree_width_ctl
        pp_widths = self.tree_pp_widths
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        if (
            (ctl is None and pp_widths is None)
            or not draft_tokens
            or scheduler_output.has_structured_output_requests
        ):
            self.tree_step_pure = False
            return scheduler_output
        assert self.req_states is not None
        slots = np.fromiter(
            map(self.req_states.req_id_to_index.__getitem__, draft_tokens),
            dtype=np.int64,
            count=len(draft_tokens),
        )
        if pp_widths is not None:
            # Pipeline parallelism: the width the last stage chose as it
            # drafted these trees, the same on every stage.
            chosen = pp_widths[slots]
            if not (chosen > 0).all():
                return scheduler_output
            width = int(chosen.max())
        else:
            # The previous step's interval ends here: it was a sample of its
            # width's cost if it verified trees only.
            timed = self.tree_step_pure
            self.tree_step_pure = (
                len(draft_tokens) == len(scheduler_output.num_scheduled_tokens)
                and not scheduler_output.scheduled_new_reqs
            )
            width = self.select_tree_width(slots, timed)
        if all(len(drafts) <= width for drafts in draft_tokens.values()):
            return scheduler_output
        num_scheduled_tokens = dict(scheduler_output.num_scheduled_tokens)
        trimmed: dict[str, list[int]] = {}
        num_cut = 0
        for req_id, drafts in draft_tokens.items():
            cut = max(len(drafts) - width, 0)
            trimmed[req_id] = drafts[:width] if cut else drafts
            num_scheduled_tokens[req_id] -= cut
            num_cut += cut
        return dataclasses.replace(
            scheduler_output,
            num_scheduled_tokens=num_scheduled_tokens,
            scheduled_spec_decode_tokens=trimmed,
            total_num_scheduled_tokens=(
                scheduler_output.total_num_scheduled_tokens - num_cut
            ),
        )

    def select_tree_width(self, slots: np.ndarray, timed: bool) -> int:
        """The adaptive verify width for requests ``slots``. ``timed``:
        whether the step since the previous selection was a pure tree decode
        step."""
        ctl = self.tree_width_ctl
        assert ctl is not None
        return ctl.select(slots, timed)

    def profile_width_costs(
        self,
        ctl: TreeWidthController,
        dummy_step: Callable[[int, int, int], tuple[Any, Any]],
        cudagraph_manager: Any,
        logits_argmax: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        """Profile a uniform decode step's GPU time per verify width and
        request count: target verify forward, every verify row's logits and
        draw, and the drafter.

        Captured graphs are timed by back-to-back replays, so host launch
        overhead (hidden behind the GPU while serving) stays out of the cost.
        Shapes without a graph are timed as whole dummy steps.
        """
        num_reps = 5

        def gpu_ms(fn: Callable[[], Any]) -> float:
            fn()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(num_reps):
                fn()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / num_reps

        # Sample a little past the captured sizes (where steps lose their
        # graphs); the table extrapolates linearly beyond.
        max_tokens = min(
            self.max_num_tokens,
            2 * (self.vllm_config.compilation_config.max_cudagraph_capture_size or 0),
        )

        draft_ms: dict[int, float] = {}
        samples: dict[tuple[int, int], float] = {}
        for width in ctl.widths:
            query_len = 1 + width
            context_len = max(
                0,
                min(
                    envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN,
                    self.max_model_len - query_len - 1,
                ),
            )
            for num_reqs in default_profile_request_counts(self.max_num_reqs):
                num_tokens = num_reqs * query_len
                if num_tokens > max_tokens and num_reqs > 1:
                    break
                step = functools.partial(dummy_step, num_tokens, query_len, context_len)
                hidden_states = step()[0]
                desc = cudagraph_manager.dispatch(
                    num_reqs, num_tokens, query_len, num_active_loras=0
                )
                if desc.cg_mode != CUDAGraphMode.FULL:
                    samples[(width, num_reqs)] = gpu_ms(step)
                    continue
                if num_reqs not in draft_ms:
                    draft_ms[num_reqs] = self.speculator.profile_draft_ms(
                        num_reqs, gpu_ms
                    )
                assert hidden_states is not None
                target_ms = gpu_ms(
                    functools.partial(cudagraph_manager.run_fullgraph, desc)
                )
                logits_ms = gpu_ms(
                    functools.partial(logits_argmax, hidden_states[:num_tokens])
                )
                logger.debug(
                    "tree width %d, %d reqs: target %.3f ms, logits %.3f ms, "
                    "draft %.3f ms",
                    width,
                    num_reqs,
                    target_ms,
                    logits_ms,
                    draft_ms[num_reqs],
                )
                samples[(width, num_reqs)] = target_ms + logits_ms + draft_ms[num_reqs]
        ctl.set_cost_table(
            build_width_cost_table(
                samples,
                ctl.widths,
                self.max_num_reqs,
                cudagraph_limit=(
                    self.vllm_config.compilation_config.max_cudagraph_capture_size or 0
                ),
            )
        )
        logger.info(
            "Adaptive tree verify widths %s, profiled step ms: %s",
            ctl.widths,
            {k: round(v, 3) for k, v in sorted(samples.items())},
        )

    # -- compaction -------------------------------------------------------------

    def reserve_compaction(self, layer_configs: dict[str, Any]) -> None:
        """Reserve the tree compaction buffers inside the memory-profiling pass.

        ``TreeKVCompaction`` holds a persistent plan + scratch whose size is
        bounded only by the tree budget and ``max_num_reqs``; created lazily on
        the first accepted step it would OOM a high-utilization deployment
        (memory profiling never saw it). This allocates exactly
        :meth:`TreeKVCompaction.reserved_bytes` right inside ``profile_run``
        (which runs inside ``memory_profiling``), so the reservation becomes
        part of the profiled non-KV memory and the KV cache is shrunk
        accordingly. The real compactor reuses this storage (see
        ``init_kv_cache``), so no post-profile allocation ever happens.
        Sizing comes from the KV cache layer configs and their groups (no KV
        tensors exist yet), mirrored exactly by :meth:`TreeKVCompaction.__init__`'s
        view-derived layout.
        """
        if self._tree_compaction_storage is not None:
            return
        spec = self.speculative_config
        if spec is None or not spec.use_tree():
            return
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        kv_cache_groups = get_kv_cache_groups(self.vllm_config, layer_configs)
        nodes_max = spec.tree_nodes_max
        layer_segments, scratch_ratios, _ = self.compaction_layout()
        nbytes = TreeKVCompaction.reserved_bytes(
            max_num_reqs=self.max_num_reqs,
            nodes_max=nodes_max,
            chain_w=self.chain_width(),
            kv_cache_groups=kv_cache_groups,
            layer_segments=layer_segments,
            scratch_ratios=scratch_ratios,
            kv_cache_layout=self.cache_config.get_resolved_kv_cache_layout(),
        )
        self._tree_compaction_storage = torch.empty(
            nbytes, dtype=torch.uint8, device=self.device
        )
        logger.info(
            "tree compaction reserved %.2f MiB for the per-step plan+scratch "
            "(precise, inside the GPU reservation)",
            nbytes / (1 << 20),
        )

    def chain_width(self) -> int:
        """Real accepted-chain width: ``min(nodes_max, max_tree_depth)``.

        An accepted chain follows tree depth, so it can never be longer than
        the tree depth cap, and never wider than the node budget itself (a
        degraded budget below the depth is a chain of that many nodes). This
        sizes the compaction plan rows (and the verifier's round count) instead
        of the 64-node ceiling: the plan columns beyond it are always masked
        out in the kernels.
        """
        spec = self.speculative_config
        if spec is None:
            return 1
        depth = spec.max_tree_depth
        if depth is None:
            return 1
        return min(spec.tree_nodes_max, depth)

    def compaction_layout(
        self,
    ) -> tuple[dict[str, tuple[int, ...]], tuple[int, ...], int]:
        """What the tree KV compactor needs beyond the cache views: layers'
        slot layouts that are not one contiguous run (a layer's own
        ``tree_kv_segments()`` when its layout is not implied by the KV cache
        dtype, else derived from the dtype), the compression ratios whose
        in-tree entries trees keep in scratch, and the node budget the scratch
        is based on."""
        layer_segments: dict[str, tuple[int, ...]] = {}
        for (
            name,
            layer,
        ) in self.vllm_config.compilation_config.static_forward_context.items():
            declared = getattr(layer, "tree_kv_segments", None)
            if callable(declared):
                runs = declared()
            else:
                dtype = getattr(layer, "kv_cache_dtype", None) or getattr(
                    getattr(layer, "cache_config", None), "cache_dtype", None
                )
                if dtype is None:
                    continue
                runs = tree_kv_segments(
                    dtype,
                    head_dim=getattr(layer, "head_dim", 0),
                    packed_bytes_per_token=getattr(layer, "packed_bytes_per_token", 0),
                )
            if runs is not None:
                layer_segments[name] = runs
        spec = self.speculative_config
        if spec is None or not spec.use_tree():
            return layer_segments, (), 0
        return (
            layer_segments,
            spec.tree_scratch_ratios,
            spec.speculator_config.num_scheduled_spec_tokens,
        )

    def _init_tree_compaction(self) -> None:
        """Build the accepted-KV compactor once the real KV caches exist.

        Runs at the end of KV-cache binding (the real KV cache, not the
        minimal profiling one), carving the persistent buffers out of the
        profiling-phase reservation (``tree_compaction_storage``) so the
        compactor's GPU footprint is exactly the reserved bytes and serving
        start performs no post-profile allocation.
        """
        storage = self._tree_compaction_storage
        spec = self.speculative_config
        assert spec is not None and spec.use_tree()
        assert self._kv_cache_views_by_name is not None
        assert self.kv_cache_config is not None
        if storage is None:
            raise RuntimeError(
                "tree compaction has no profiling-phase reservation: the "
                "memory-profiling pass must run before the KV cache is built"
            )
        layer_segments, scratch_ratios, max_nodes = self.compaction_layout()
        self.tree_compaction = TreeKVCompaction(
            self.max_num_reqs,
            self.chain_width(),
            self._kv_cache_views_by_name,
            self.kv_cache_config.kv_cache_groups,
            self.device,
            storage=storage,
            arena_span=spec.tree_nodes_max,
            layer_segments=layer_segments,
            scratch_ratios=scratch_ratios,
            max_nodes=max_nodes,
        )

    def compact_tree_accepted_kv(self, input_batch: InputBatch) -> None:
        """Relocate accepted-tree KV to canonical slots (tree KV compaction).

        The tree verify writes each accepted node's K/V at its scattered
        tree-block slot ``C + 1 + arena`` (the tree-verify layout); inference reads
        context by ``position -> slot`` (``C + depth``), so without compaction
        the accepted chain's K/V is unreachable and the next step attends
        garbage. ``TreeKVCompaction`` relocates every accepted node's K/V to
        the canonical slot and zeroes the stale scattered slot, in a single
        fixed-shape per-step plan and two launches (gather, then fused
        scatter + stale-zero) covering all requests, groups and layers with no
        host syncs on the per-step path.
        """
        verifier = self.tree_verifier
        if verifier is None or self._kv_cache_views_by_name is None:
            return
        # No host gate: an aggregate ``(num_sampled > 1).any().item()`` check
        # would be a device->host round-trip on the per-step path. The
        # compactor is device-side and fully masked, so a
        # step with no accepted chain is an exact no-op (its plan kernel sets
        # every enter/stale flag 0 and the gather/scatter kernels write
        # nothing), keeping the semantics identical without reading any scalar
        # back to the host.
        num_sampled = verifier.num_sampled[: input_batch.num_reqs]
        tree_batch = input_batch.tree_batch
        if tree_batch is None or not tree_batch.widths_np[: input_batch.num_reqs].any():
            return
        compaction = self.tree_compaction
        if compaction is None:
            # The real compactor is built inside ``initialize_kv_cache`` from
            # the profiling-phase reservation; reaching compaction without it
            # is the exact OOM the reservation prevents. Fail closed.
            raise RuntimeError(
                "tree accepted-KV compaction ran without its profiling-time "
                "reservation (TreeKVCompaction was never initialized)."
            )
        assert self.block_tables is not None and self.req_states is not None
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
        )
        compaction.compact(
            num_sampled,
            verifier.accepted_arenas,
            self.req_states.num_computed_tokens.gpu,
            block_tables,
            input_batch.num_reqs,
            input_batch.tree_batch,
            idx_mapping=input_batch.idx_mapping,
        )

    # -- the verify step --------------------------------------------------------

    def sample(self, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        """Traversal verification of a drafted tree.

        Runs the same per-request logits pipeline ordinary decoding uses
        (logits processors, min_p, temperature, top-k/top-p) on the verify
        block, then gathers each request's processed rows (row 0 = anchor, row
        ``1 + arena`` = node ``arena``) into ``[num_reqs, 1 + B, vocab]``,
        draws every row, and walks each request's tree over the drawn rows.
        Emits the rejection-sampler output contract unchanged (``sampled [R,
        1 + B]`` / ``num_sampled [R]``) so ``get_num_sampled_and_rejected``
        and ``postprocess_sampled`` consume it as-is. Requests without a
        scheduled tree this step (first decode, joined mid-step) verify as an
        empty tree: a plain single-token draw from their anchor row — never
        dropped, and never crashes the worker.
        """
        tree_batch = input_batch.tree_batch
        assert tree_batch is not None
        assert self.tree_verifier is not None
        assert self.sampler is not None
        num_reqs = input_batch.num_reqs
        # Host cumulative-logits offsets: the worker already keeps the numpy
        # mirror (no ``.tolist()`` device round-trip). Required, so a future
        # caller that forgets it fails loudly instead of silently adding a
        # per-step device->host sync.
        cu = input_batch.cu_num_logits_np
        assert cu is not None, (
            "tree verify requires the host cu_num_logits mirror; "
            "make_input_batch must fill cu_num_logits_np"
        )
        # Per-request node counts from the batch's host widths (the per-request
        # ``drafts`` views carry the same values).
        b_vals = [int(b) for b in tree_batch.widths_np[:num_reqs]]
        b_max = max(b_vals, default=0)

        # Tree-correct accepted-chain context for the additive logits
        # processors: each verify row carries its own accepted-prefix chain
        # (ancestors + itself in depth order) so repetition/bad-words/budget
        # and custom processors never count arena-order siblings. Skipped when
        # no request needs logits processing (apply_sampling_params then
        # returns the logits untouched).
        chain_prefix_len = chain_prefix = None
        needs_processing = self.sampler.needs_logits_processing
        if np.any(needs_processing[input_batch.idx_mapping_np]):
            chain_prefix_len, chain_prefix = tree_chain_context(
                cu,
                b_max,
                self.device,
                tree_batch=tree_batch,
                cu=input_batch.cu_num_logits,
            )

        # The full ordinary-decode logits pipeline (penalties, custom
        # processors, min_p, temperature, top-k/top-p). A tree request must
        # never silently drop its active sampling/processing configuration.
        positions = input_batch.positions[input_batch.logits_indices]
        processed = self.sampler.apply_sampling_params(
            logits,
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            positions,
            input_batch.input_ids[input_batch.logits_indices],
            input_batch.expanded_local_pos,
            input_batch.seq_lens_cpu_upper_bound.numpy(),
            chain_prefix_len=chain_prefix_len,
            chain_prefix=chain_prefix,
        )
        # Draw one token from every verify row's processed distribution, then
        # walk the trees (TreeVerifier.walk). The walk visits at most one row
        # per depth and each row at most once, so drawing all rows up front is
        # the same as drawing lazily. T=0 rows take the argmax; sampled rows
        # use the ordinary sampler's Gumbel-max draw keyed by (request seed,
        # position), so a visited row's draw is independent of every other
        # visited row (distinct positions along a path) and seeded requests
        # stay reproducible.
        ss = self.sampler.sampling_states
        if ss.all_greedy(input_batch.idx_mapping_np):
            row_draws = torch.argmax(processed, dim=-1)
        else:
            row_draws = gumbel_sample(
                processed,
                input_batch.expanded_idx_mapping,
                ss.temperature.gpu,
                ss.seeds.gpu,
                positions,
                apply_temperature=False,
                is_drafting=False,
                use_fp64=self.sampler.use_fp64_gumbel,
            )
        uniform_b = tree_batch.uniform_width
        if uniform_b is not None and processed.shape[0] == num_reqs * (1 + uniform_b):
            # Uniform 1+B decode: the verify rows are already laid out as
            # [num_reqs, 1 + B].
            row_tokens = row_draws.view(num_reqs, 1 + uniform_b)
        else:
            # Mixed widths (e.g. a request without a tree this step, verified
            # as an empty tree: a single draw from its anchor row). Padding
            # columns point at row 0 and are never read (no node at or past
            # num_nodes is ever matched).
            rows = np.zeros((num_reqs, 1 + b_max), dtype=np.int64)
            for r, b in enumerate(b_vals):
                rows[r, : 1 + b] = np.arange(cu[r], cu[r] + 1 + b)
            row_tokens = row_draws[async_tensor_h2d(rows, device=self.device)]
        token_ids = tree_batch.token_ids
        parents = tree_batch.parents
        num_nodes = tree_batch.num_nodes
        cap = self.accept_depth_cap(input_batch)
        if cap is not None:
            # Nodes past a request's cap hold no token, so the walk stops
            # before them.
            token_ids = torch.where(tree_batch.depths > cap[:, None], -1, token_ids)
            # The walk reads both with one row stride (contiguous() keeps
            # a single packed row's stride).
            parents = torch.empty_like(token_ids).copy_(parents)
        sampled, num_sampled = self.tree_verifier.walk(
            row_tokens, token_ids, parents, num_nodes
        )
        if self.tree_width_ctl is not None and tree_batch is not None:
            self.tree_width_ctl.observe(
                input_batch.idx_mapping,
                num_nodes,
                self.tree_verifier.accepted_arenas[:num_reqs],
            )
        return self.finish_verify(
            logits, processed, input_batch, sampled, num_sampled, cu
        )

    def accept_depth_cap(self, input_batch: InputBatch) -> torch.Tensor | None:
        """Deepest depth each tree request may accept this step, for targets
        with chunk-compressed KV (``tree_accept_depth_cap``); None otherwise."""
        spec = self.speculative_config
        if spec is None or not spec.tree_compress_ratios:
            return None
        assert self.req_states is not None
        return tree_accept_depth_cap(
            self.req_states.num_computed_tokens.gpu[input_batch.idx_mapping],
            spec.tree_compress_ratios,
            spec.tree_scratch_ratios,
            spec.speculator_config.num_scheduled_spec_tokens,
            self.max_model_len,
        )

    def finish_verify(
        self,
        logits: torch.Tensor,
        processed: torch.Tensor,
        input_batch: InputBatch,
        sampled: torch.Tensor,
        num_sampled: torch.Tensor,
        cu: np.ndarray,
    ) -> SamplerOutput:
        """Shared tail of the tree verify: rejection counts, logprobs and the
        accepted-KV compaction."""
        assert self.sampler is not None
        ss = self.sampler.sampling_states
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu,
        )
        # Real per-emitted-token logprobs: each token's target logprob is the
        # log-softmax of the processed distribution at the row it was drawn
        # from (the accepted chain context), so a tree ``logprobs`` request
        # returns the same per-token logprobs the plain target would.
        idx_np = input_batch.idx_mapping_np
        max_logprobs = ss.max_num_logprobs(idx_np)
        logprobs_tensors = None
        if max_logprobs > NO_LOGPROBS:
            assert self.tree_verifier is not None
            logprobs_tensors = tree_logprobs(
                processed,
                sampled,
                num_sampled,
                self.tree_verifier.accepted_arenas,
                cu,
                idx_np,
                max_logprobs,
                self.sampler.logprobs_mode,
                self.sampler.logprob_token_ids_state,
                self.sampler.logprob_token_ids_state.max_num_token_ids(idx_np),
            )
        # Accepted-tree KV lives at scattered C+1+arena slots; move it to the
        # canonical C+depth slots so the next step's position-addressed attention
        # reads the accepted chain (not garbage).
        self.compact_tree_accepted_kv(input_batch)
        if self.tree_recurrent is not None:
            # Stateful mixers left tree requests' state untouched in the
            # forward; advance it over each committed path now.
            assert self.tree_ctx is not None and self.tree_verifier is not None
            commit = self.tree_ctx.build_commit(
                self.tree_verifier.accepted_arenas,
                input_batch.query_start_loc,
                input_batch.positions,
            )
            assert self.block_tables is not None
            self.tree_recurrent.commit(
                commit,
                self.step_attn_metadata,
                self.block_tables.input_block_tables,
            )
        num_nans = get_num_nans(logits) if self.sampler.compute_nans else None
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )
