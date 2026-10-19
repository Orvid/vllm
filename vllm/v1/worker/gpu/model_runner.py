# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOTE: Coding style guide for this file:
This model runner is shared by all models: text and multimodal, generative
and embedding, public and private. As a result, this file must only contain
code that is common to every model. Model-specific behavior belongs in the
appropriate model-specific files.

In other words:
* Be paranoid about changing this file. It should remain stable.
* Be even more paranoid about adding new lines. It should remain minimal.

Even for shared features (for example, different parallelism modes), keep the
complexity out of this path. The less common the feature, the more it should be
hidden. Prefer utility functions defined elsewhere and call them from here,
instead of embedding feature-specific logic directly.
"""

import dataclasses
import functools
import gc
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.compilation.wrapper import compile_model_with_stock_torch
from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.distributed.aux_output_connector.worker import (
    AuxOutputWorkerConnector,
    get_aux_output_connector,
)
from vllm.distributed.parallel_state import get_dcp_group, get_pp_group, get_tp_group
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.layers.quantization.online.lm_head import (
    refresh_quantized_lm_heads,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.models.interfaces import requires_raw_input_tokens
from vllm.model_executor.offloader import (
    create_offloader,
    get_offloader,
    set_offloader,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import (
    MultiModalBudget,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.triton_utils import tl, triton
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
from vllm.utils.mem_utils import DeviceMemoryProfiler, format_gib
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, async_tensor_h2d
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    DraftTokenIds,
    ECConnectorOutput,
    LogprobsTensors,
    ModelRunnerOutput,
)
from vllm.v1.watermarking import create_watermarker
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.watermarking.spec_decode import (
    create_speculative_target_watermarker,
    speculative_target_watermark_key,
)
from vllm.v1.worker.block_table import get_block_table_width
from vllm.v1.worker.cp_utils import check_attention_cp_compatibility
from vllm.v1.worker.gpu import pcp_manager as pcp
from vllm.v1.worker.gpu.async_utils import (
    AsyncOutput,
    AsyncPoolingOutput,
    StepTimingCollector,
)
from vllm.v1.worker.gpu.attn_utils import (
    FastPrefillHelper,
    build_slot_mappings_by_layer,
    get_kv_cache_spec,
    init_attn_backend,
    init_kv_cache,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import set_default_max_concurrency
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    has_compiled_submodule,
    make_cudagraph_stats,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    profile_cudagraph_memory as _profile_cudagraph_memory,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.ec_connector import get_ec_connector
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    get_num_sampled_and_rejected,
    post_update,
    post_update_num_computed_tokens,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
    prepare_tree_inputs,
    prepare_tree_mrope_positions,
    set_dummy_context,
)
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)
from vllm.v1.worker.gpu.lora_utils import (
    LoraState,
    create_lora_capture_hook,
    get_lora_capture_cases,
    get_num_active_loras_for_dispatch,
)
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.sample.batch_shard import (
    BatchSharder,
    all_to_all_logits,
    gather_sampler_output,
)
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors
from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.shutdown import free_before_shutdown
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    requires_aux_hidden_states,
    set_eagle3_aux_hidden_state_layers,
    verify_supports_aux_hidden_states_over_pp,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.tree.adaptive_width import (
    TreeWidthController,
    build_cost_table,
    default_profile_request_counts,
)
from vllm.v1.worker.gpu.spec_decode.tree.budget import BudgetPolicy
from vllm.v1.worker.gpu.spec_decode.tree.compaction import (
    TreeKVCompaction,
    tree_kv_segments,
)
from vllm.v1.worker.gpu.spec_decode.tree.context import TreeVerifyContext
from vllm.v1.worker.gpu.spec_decode.tree.indexed import tree_accept_depth_cap
from vllm.v1.worker.gpu.spec_decode.tree.mixers import TreeRecurrentLayers
from vllm.v1.worker.gpu.spec_decode.tree.tree_metadata import (
    TreeBatch,
    TreeDraft,
)
from vllm.v1.worker.gpu.spec_decode.tree.tree_verifier import TreeVerifier
from vllm.v1.worker.gpu.spec_decode.utils import (
    DraftTokensHandler,
    get_drafter_hidden_states,
)
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import (
    StructuredOutputsWorker,
    grammar_invalid_drafts,
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.flex_attention import (
        BlockSparsityHint,
        FlexAttentionMetadata,
    )
from vllm.v1.worker.gpu.ubatch_utils import (
    UBatchRunner,
    UBatchState,
    maybe_build_ubatch_runner,
)
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.utils import (
    KVBlockZeroer,
    clear_layer_kv_caches,
    copy_kv_cache_blocks_inplace,
    get_uniform_decode_token_count,
)
from vllm.v1.worker.workspace import lock_workspace, use_workspace_lane

logger = init_logger(__name__)

# Intermediate-tensor key carrying expert-aware tree selection's MoE routes
# between pipeline stages.


def _tree_ensure_staged(
    *,
    use_tree: bool,
    num_draft_tokens: int,
    trees_staged: bool,
    in_kernel_warmup: bool = False,
) -> None:
    """Fail closed when a tree decode batch schedules drafts without trees.

    The sampler dispatch branches on ``input_batch.trees``: a tree batch whose
    drafts arrived without any stashed tree (``use_trees`` False) would
    otherwise fall through to the chain ``RejectionSampler``. DF2T never
    populates ``draft_logits`` on the real tree path, so at T>0 a chain
    rejection is against a meaningless ``q``. A tree decode batch must always
    carry its trees; a batch that legitimately has none this step is the
    treeless/prefill path, which schedules no drafts (``num_draft_tokens ==
    0``) and takes the sampler path before this guard. The header guard only
    fires for a TREE-enabled tree verification (``use_tree()``), so chain methods
    (eagle/dflash, and tree-off verification) that reject with real draft_logits are
    untouched.

    ``in_kernel_warmup`` suppresses the guard during the mock prefill/decode
    kernel-warmup steps (gpu/warmup.py), which intentionally schedule draft
    tokens without a stashed tree and whose sampled output is discarded.
    """
    if use_tree and num_draft_tokens > 0 and not trees_staged and not in_kernel_warmup:
        raise RuntimeError(
            "tree decode batch scheduled draft tokens but carried no stashed "
            "tree (the tree was dropped), so the tree-verify mask/rows have no "
            "tree to work from. Refusing to fall through to chain rejection "
            "sampling against meaningless draft_logits."
        )


def _tree_logprobs(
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
    flat_rows: list[int] = []
    flat_tokens: list[int] = []
    cu = [0]
    for r in range(num_reqs):
        ns = int(num_sampled[r].item())
        base = int(cu_np[r])
        acc_row = accepted_arenas[r].tolist()
        for d in range(ns):
            arena = acc_row[d]
            flat_rows.append(base + (arena + 1 if arena >= 0 else 0))
            flat_tokens.append(int(sampled[r, d].item()))
        cu.append(cu[-1] + ns)
    if not flat_rows:
        return None

    draw_dist = processed[
        torch.tensor(flat_rows, dtype=torch.long, device=processed.device)
    ]
    flat_tokens_t = torch.tensor(
        flat_tokens, dtype=torch.int64, device=processed.device
    )
    state_rows = [
        int(state_idx_np[r])
        for r in range(num_reqs)
        for _ in range(int(num_sampled[r].item()))
    ]
    state_map = torch.tensor(
        state_rows,
        dtype=torch.int32,
        device=processed.device,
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


def _tree_chain_context(
    trees: "list[TreeDraft | None]",
    cu_np: list[int],
    b_max: int,
    device: torch.device,
    tree_batch: "TreeBatch | None" = None,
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
        trees: ``[num_reqs]`` per-request trees (``None`` = no tree).
        cu_np: ``[num_reqs + 1]`` host cumulative logits offsets.
        b_max: chain-prefix table width (widest tree).
        device: device of the returned tables.
        tree_batch: optional batched form of ``trees``; packed when omitted.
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
    if tree_batch is not None:
        token_ids = tree_batch.token_ids
        parents = tree_batch.parents
        num_nodes = tree_batch.num_nodes
    else:
        widths = [t.token_ids.shape[0] if t is not None else 0 for t in trees]
        W = max(widths, default=0)
        if W == 0:
            return chain_len_t, chain_t
        token_ids = torch.zeros(num_reqs, W, dtype=torch.long, device=device)
        parents = torch.full((num_reqs, W), -2, dtype=torch.long, device=device)
        num_nodes = torch.zeros(num_reqs, dtype=torch.long, device=device)
        for r, tree in enumerate(trees):
            if tree is None:
                continue
            n = widths[r]
            token_ids[r, :n] = tree.token_ids
            parents[r, :n] = tree.parents
            live = getattr(tree, "num_nodes", None)
            num_nodes[r] = live.clamp(max=n) if live is not None else n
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


def _resolve_decode_query_len(
    speculative_config: SpeculativeConfig | None,
    num_speculative_steps: int,
    num_new_sampled_per_step: int,
) -> int:
    """Resolve the per-request decode query width for the target forward.

    For tree verification the target verifies the static tree width
    (``tree_decode_width = 1 + nodes_max``, the uniform decode-graph width,
    which can exceed the drafter block depth); the reservation ceiling ``1 +
    max_tree_budget`` (``tree_lookahead``) is a separate buffer quantity and
    never the query width. Every other speculative method verifies
    ``num_speculative_steps + num_new_sampled_per_step``.
    """
    if (
        speculative_config is not None
        and getattr(speculative_config, "use_tree", lambda: False)()
    ):
        return speculative_config.tree_decode_width
    return num_speculative_steps + num_new_sampled_per_step


class GPUModelRunner(LoRAModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self._draft_workspace_lane = int(
            self.speculative_config is not None and self.speculative_config.use_dspark()
        )
        self.observability_config = vllm_config.observability_config
        self.jit_warmup_registry = JitWarmupRegistry(vllm_config)

        self.device = device
        self.dtype = self.model_config.dtype
        self.kv_cache_dtype = self.dtype
        if self.cache_config.cache_dtype != "auto":
            # Quantized KV cache.
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        # Lazily initialized in _init_kv_zero_meta() when the KV cache needs
        # zeroing (e.g. hybrid models with fp8 KV cache).
        self.kv_block_zeroer: KVBlockZeroer | None = None

        self.vocab_size = self.model_config.get_vocab_size()
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.is_encoder_decoder = self.model_config.is_encoder_decoder

        self.output_copy_stream = torch.cuda.Stream(self.device)

        # Pipeline parallelism.
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank

        # Size the UVA buffer pools to the max number of concurrent in-flight
        # steps. Must run before any pooled buffer is constructed
        set_default_max_concurrency(vllm_config.max_concurrent_batches)

        # PP broadcast/recv helper. Runs the collective on a side stream.
        self.pp_handler: PPHandler | None = None

        # Persistent buffer for intermediate tensors (non-first PP ranks).
        self.intermediate_tensors: IntermediateTensors | None = None

        # Dual batch overlap. Created in initialize_kv_cache(), once everything
        # it runs the microbatched forward with exists.
        self.ubatch_runner: UBatchRunner | None = None

        # Detect EP all2all peer faults to prevent emitting corrupted output.
        # Only meaningful for MoE + DP with an FT-capable all2all backend.
        self.check_ep_fault = False
        if self.dp_size > 1 and self.model_config.is_moe:
            self.check_ep_fault = get_ep_all2all_manager().support_fault_tolerance

        # Decode context parallelism.
        self.dcp_size = self.parallel_config.decode_context_parallel_size
        self.use_dcp = self.dcp_size > 1
        self.dcp_rank = get_dcp_group().rank_in_group if self.use_dcp else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size

        # Multimodal
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.model_config.supports_multimodal_inputs
        self.uses_inputs_embeds = (
            self.supports_mm_inputs or self.model_config.enable_prompt_embeds
        )
        self.encoder_cache = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            self.encoder_cache = EncoderCache()
        self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)

        self.num_speculative_steps = vllm_config.num_speculative_tokens
        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(self.device)

        self.pcp_manager: pcp.PCPManager | None = None

        # Pooling models.
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.pooling_runner: PoolingRunner | None = None

        num_prefill_lookahead = max(1, vllm_config.num_prefill_lookahead_tokens)
        use_dense_all_token_ids = (
            self.speculative_config is not None and self.speculative_config.use_ngram()
        )

        # General request states.
        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            num_speculative_steps=self.num_speculative_steps,
            vocab_size=self.vocab_size,
            device=self.device,
            num_prefill_lookahead=num_prefill_lookahead,
            use_dense_all_token_ids=use_dense_all_token_ids,
            # Tree verify carries tree_decode_width - 1 drafts per request (the tree
            # width, which can exceed the drafter block depth); other methods
            # carry num_speculative_steps.
            num_draft_tokens=self._draft_carry_width(),
        )

        # Speculative decoding.
        self.speculator = None
        self.use_aux_hidden_state_outputs = False
        if self.speculative_config is not None:
            if self.is_last_pp_rank:
                self.speculator = init_speculator(
                    self.vllm_config, self.device, self.req_states
                )

            self.use_aux_hidden_state_outputs = requires_aux_hidden_states(
                self.speculative_config
            )

        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(self.device)

        # Built before memory profiling; block tables are attached at KV init.
        self.pcp_manager = pcp.maybe_build_pcp_manager(
            self.vllm_config,
            self.device,
            self.supports_mm_inputs,
            cls=self.pcp_manager_cls,
        )

        self.step_timing = StepTimingCollector()
        self.adaptive_verification: AdaptiveVerificationManager | None = None
        # flex tree verify: per-request mask inputs staged by
        # ``prepare_inputs`` and attached to the Flex metadata in
        # ``execute_model``. Stays None except on flex-tree batches.
        self._pending_tree_flex_mask: (
            tuple[
                int,
                torch.Tensor,
                torch.Tensor,
                int,
                dict[str, int | None],
                torch.Tensor | None,
            ]
            | None
        ) = None
        # Cached flex tree mask mods keyed by (budget, window, doc_ids buffer):
        # the same closure and captured pool tensors across steps keep torch
        # compile guards stable (see _tree_flex_mask_mod).
        self._tree_flex_masks: dict[
            tuple[int, int | None, int], tuple[Callable, BlockSparsityHint]
        ] = {}
        # fa4 tree verify: same staging for the FlashAttention-4 mask_mod
        # vehicle (``tree_attention_backend == "fa4"``, the default). Stays
        # None except on fa4-tree batches.
        self._pending_tree_fa4_mask: (
            tuple[
                int,
                torch.Tensor,
                torch.Tensor,
                int,
                dict[str, int | None] | None,
                torch.Tensor | None,
            ]
            | None
        ) = None
        # tree device-resident tree carry: one packed row per request state
        # (tokens | depths | parents | words | num_nodes, see TreeBuilder),
        # written after each draft and gathered by the next step's
        # prepare_inputs; the host flag marks slots holding a current tree.
        self._tree_store: torch.Tensor | None = None
        self._tree_step_attn_metadata: Any = None
        self._tree_valid = np.zeros(self.max_num_reqs, dtype=bool)
        # Persistent CUDA-graph aux pools for the FA4 tree mask (ancestor
        # words ``[max_num_reqs, max_tree_budget]`` int64 and per-request
        # anchor-length ``[max_num_reqs]`` int32). The captured tree-verify
        # graph reads these at fixed addresses, so each step's values are
        # written in place (``fill_tree_mask_inputs``) between replays.
        self._tree_mask_words: torch.Tensor | None = None
        self._tree_mask_c: torch.Tensor | None = None
        self._tree_mask_depths: torch.Tensor | None = None
        # Set by the kernel-warmup path (gpu/warmup.py) for the duration of its
        # mock prefill/decode steps: those schedule draft tokens without any
        # stashed tree, so tree guards that would otherwise fire on a real
        # dropped-tree batch must stay silent there.
        self._kernel_warmup = False
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=self.device,
        )
        self.fast_prefill: FastPrefillHelper | None = None
        if self.use_pp:
            tree_nodes = 0
            if (
                self.speculative_config is not None
                and self.speculative_config.use_tree()
            ):
                tree_nodes = BudgetPolicy.from_config(
                    self.speculative_config
                ).resolve_nodes_max()
            # Earlier stages build the same trees (packed rows) and compact
            # their own KV after each verify (accepted arenas).
            self.pp_handler = PPHandler(
                max_num_reqs=self.max_num_reqs,
                num_speculative_steps=self.num_speculative_steps,
                device=self.device,
                num_draft_tokens=self._draft_carry_width(),
                tree_packed_width=4 * tree_nodes + 1 if tree_nodes else 0,
                tree_arena_width=tree_nodes + 1 if tree_nodes else 0,
            )

        # Samplers and decode_query_len created in load_model() after
        # model_state exists (num_new_sampled_tokens_per_step from ModelState).
        self.sampler: Sampler | None = None
        self.rejection_sampler: RejectionSampler | None = None
        # tree-traversal verifier (used only when method=="df2t"); a
        # sibling of RejectionSampler with the same output contract.
        self.tree_verifier: TreeVerifier | None = None
        # tree accepted-KV compactor and its memory-profiling reservation (see
        # ``_reserve_tree_compaction`` / ``_init_tree_compaction``). The
        # reservation is allocated during the profiling phase so the compactor
        # buffers are inside the GPU reservation; the compactor itself reuses
        # that storage once the real KV caches exist.
        self._tree_compaction: TreeKVCompaction | None = None
        self._tree_compaction_storage: torch.Tensor | None = None
        self.batch_sharder: BatchSharder | None = None
        self.prompt_logprobs_worker: PromptLogprobsWorker | None = None
        self.structured_outputs_worker: StructuredOutputsWorker | None = None
        self.cudagraph_manager: ModelCudaGraphManager | None = None

        # LoRA-related workers.
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        self.lora_capture_cases = [0]
        if self.lora_config:
            self.lora_capture_cases = get_lora_capture_cases(
                self.lora_config, self.compilation_config
            )

        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None

        # Expert parallelism load balancer.
        self.eplb = EPLBController(self.parallel_config, self.device)
        # The AuxOutput Connector owns R3 capture, copying, and storage.
        self.aux_output_connector: AuxOutputWorkerConnector | None = None

        set_offloader(create_offloader(self.vllm_config.offload_config))

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        self.req_states.max_model_len = max_model_len

    def _draft_carry_width(self) -> int:
        """Per-request draft-carry width (the drain slots the scheduler reads).

        tree verification carries ``tree_decode_width - 1`` (the tree width, which can
        exceed the drafter block depth); other speculative methods carry
        ``num_speculative_steps``.
        """
        if self.speculative_config is not None and self.speculative_config.use_tree():
            return self.speculative_config.num_draft_rows_per_req
        return self.num_speculative_steps

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            # Do not rely on pooling_runner here, since this information is needed
            # on the first PP rank, while pooling_runner is only initialized
            # on the last PP rank.
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: nn.Module | None = None,
        **kwargs,
    ) -> None:
        time_before_load = time.perf_counter()
        if model is None and load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info_once("Loading model from scratch...")

            # Capture warmup providers selected while constructing the model.
            with self.jit_warmup_registry.activate():
                self.model = model or model_loader.load_model(
                    vllm_config=self.vllm_config,
                    model_config=self.vllm_config.model_config,
                )
            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model, self.vllm_config, self.device
                )

            if self.use_aux_hidden_state_outputs:
                assert self.speculative_config is not None
                set_eagle3_aux_hidden_state_layers(self.model, self.speculative_config)
                if self.use_pp:
                    assert self.speculative_config.method is not None
                    verify_supports_aux_hidden_states_over_pp(
                        self.model, self.speculative_config.method
                    )
                    assert self.pp_handler is not None
                    self.pp_handler.configure_aux_hidden_state_relay(self.model)
            if isinstance(self.speculator, DraftModelSpeculator):
                with use_workspace_lane(self._draft_workspace_lane):
                    self.speculator.load_model(self.model)
                    eplb_models_added = self.eplb.maybe_register_speculator(
                        self.speculator, self.speculative_config, load_dummy_weights
                    )
        time_after_load = time.perf_counter()

        self.model_memory_usage = m.consumed_memory
        logger.info(
            "Model loading took %s GiB memory and %.6f seconds",
            format_gib(m.consumed_memory),
            time_after_load - time_before_load,
        )

        # Initialize the components that require the model.
        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )

        self.decode_query_len = _resolve_decode_query_len(
            self.speculative_config,
            self.num_speculative_steps,
            self.model_state.num_new_sampled_tokens_per_step,
        )
        # Adaptive tree verify width (``adaptive_tree_width``): the uniform
        # decode query lengths a step may run at, and the width chooser.
        self._tree_width_ctl: TreeWidthController | None = None
        self._tree_pp_widths: np.ndarray | None = None
        self._decode_query_lens = {self.decode_query_len}
        spec = getattr(self, "speculative_config", None)
        if (
            spec is not None
            and getattr(spec, "use_tree", lambda: False)()
            and spec.adaptive_tree_width
        ):
            ladder = spec.tree_verify_width_ladder
            self._decode_query_lens = {1 + w for w in ladder}
            # Under pipeline parallelism the drafting (last) stage chooses
            # the width and reports only that many drafts to the scheduler,
            # so every stage verifies the same width.
            if len(ladder) > 1 and self.use_pp:
                # Per request state: its next step's verify width (0 = the
                # full width), chosen by the last stage as it drafts.
                self._tree_pp_widths = np.zeros(self.max_num_reqs, dtype=np.int64)
            if len(ladder) > 1 and self.is_last_pp_rank:
                self._tree_width_ctl = TreeWidthController(
                    ladder, self.max_num_reqs, self.device
                )
        # Tree verification: the verify batch's per-row tree structure, and
        # the target's stateful mixers, which commit accepted paths themselves.
        self._tree_ctx: TreeVerifyContext | None = None
        self._tree_recurrent: TreeRecurrentLayers | None = None
        if spec is not None and getattr(spec, "use_tree", lambda: False)():
            assert spec.max_tree_depth is not None
            self._tree_ctx = TreeVerifyContext(
                self.max_num_tokens,
                self.max_num_reqs,
                spec.max_tree_depth,
                self.device,
                max_width=BudgetPolicy.from_config(spec).resolve_nodes_max(),
            )
            draft_layers: set[str] = getattr(
                self.speculator, "draft_attn_layer_names", set()
            )
            recurrent = {
                name: layer
                for name, layer in (
                    self.compilation_config.static_forward_context.items()
                )
                if isinstance(layer, MambaBase) and name not in draft_layers
            }
            if recurrent:
                if self.use_pp:
                    raise NotImplementedError(
                        "tree verification of recurrent layers under pipeline "
                        "parallelism (earlier stages do not commit their state)"
                    )
                self._tree_recurrent = TreeRecurrentLayers(
                    recurrent,
                    min(
                        self.max_num_tokens, self.max_num_reqs * spec.tree_decode_width
                    ),
                    self.device,
                )

        if self.parallel_config.enable_batch_sharded_sampling:
            if hasattr(self.model, "compute_logits_local"):
                self.batch_sharder = BatchSharder(
                    max_num_reqs=self.max_num_reqs,
                    max_num_logits_per_req=self.decode_query_len,
                    device=self.device,
                )
                logger.info("Batch-sharded sampling enabled.")
            else:
                logger.warning_once(
                    "Disabling batch-sharded sampling: %s does not implement "
                    "compute_logits_local",
                    type(self.model).__name__,
                )

        # Initialize samplers. Model states may override via custom_sampler().
        config_processors = self.model_config.logits_processors or ()
        custom_logits_processors = build_custom_logits_processors(
            self.vllm_config, self.req_states, self.is_pooling_model, config_processors
        )
        if self.is_last_pp_rank and not self.is_pooling_model:
            # Speculative verification uses native top-k/top-p masking even
            # when target-only sampling can use FlashInfer's fused sampler.
            if current_platform.is_rocm() or (
                current_platform.is_cuda() and self.speculative_config is not None
            ):
                from vllm.v1.sample.ops.topk_topp_sampler import (
                    register_top_k_top_p_warmups,
                )

                with self.jit_warmup_registry.activate():
                    register_top_k_top_p_warmups()

            sampler_kwargs: dict[str, Any] = {
                "vllm_config": self.vllm_config,
                "max_num_reqs": self.max_num_reqs,
                "vocab_size": self.vocab_size,
                "device": self.device,
                "req_states": self.req_states,
                "logprobs_mode": self.model_config.logprobs_mode,
                "num_speculative_tokens": self.decode_query_len,
                "use_fp64_gumbel": self.model_config.use_fp64_gumbel,
                "enable_trace_replay": self.model_config.enable_trace_replay,
                "return_sampling_mask": self.model_config.return_sampling_mask,
                "custom_logits_processors": custom_logits_processors,
            }
            if self.vllm_config.watermark_config is None:
                self.sampler = Sampler(**sampler_kwargs)
            else:
                wm_config = self.vllm_config.watermark_config
                watermarker = create_watermarker(wm_config)
                if self.speculative_config is not None:
                    watermarker = create_speculative_target_watermarker(watermarker)
                self.sampler = GPUWatermarkSampler(
                    watermarker,
                    deduplicate_contexts=wm_config.deduplicate_contexts,
                    deduplicate_contexts_max_history=(
                        wm_config.deduplicate_contexts_max_history
                    ),
                    **sampler_kwargs,
                )
            custom = self.model_state.custom_sampler(self.sampler)

            if custom:
                self.vllm_config._check_supports_watermarking(custom_sampler=True)
                self.sampler, self.rejection_sampler = custom
            elif self.speculative_config is not None:
                self.rejection_sampler = RejectionSampler(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                    watermark_key=speculative_target_watermark_key(
                        self.vllm_config.watermark_config
                    ),
                )
                if self.speculative_config.use_tree():
                    # Trees verify by traversal, not rejection. The verifier is
                    # sized by the same node budget as the speculator's
                    # TreeBuilder, and its fixed round count by the longest
                    # possible accepted chain (min(nodes, depth)) plus the
                    # terminal draw, so the device loop never iterates past
                    # any tree's depth.
                    nodes_max = BudgetPolicy.from_config(
                        self.speculative_config
                    ).resolve_nodes_max()
                    max_depth = self.speculative_config.max_tree_depth
                    assert max_depth is not None
                    self.tree_verifier = TreeVerifier(
                        self.max_num_reqs,
                        nodes_max,
                        self.vocab_size,
                        self.device,
                        num_rounds=min(nodes_max, max_depth) + 1,
                    )
                    # The tree drafter conditions its next step on the
                    # accepted chain; give it the verifier it reads that from.
                    setter = getattr(self.speculator, "set_tree_verifier", None)
                    if setter is not None:
                        setter(self.tree_verifier)
            self.prompt_logprobs_worker = PromptLogprobsWorker(
                self.max_num_reqs,
                self.device,
                logprobs_mode=self.model_config.logprobs_mode,
            )
            self.structured_outputs_worker = StructuredOutputsWorker(
                max_num_logits=self.max_num_reqs * self.decode_query_len,
                vocab_size=self.vocab_size,
                device=self.device,
                mask_stride=self.decode_query_len,
                num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
            )

        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)
        eplb_models_added |= self.eplb.maybe_register_model(
            self.model, self.model_config
        )
        self.eplb.maybe_start_async_loop(eplb_models_added, load_dummy_weights)

        if not self.is_first_pp_rank:
            # For non-first PP ranks, create intermediate tensors sized
            # for the max capture size so they can be sliced per batch.
            # Save as persistent member so runtime can copy received data
            # into the same addresses that the CUDA graphs captured.
            self.intermediate_tensors = self.model.make_empty_intermediate_tensors(
                batch_size=self.max_num_tokens,
                dtype=self.model_config.dtype,
                device=self.device,
            )

        get_offloader().post_init()

        if self.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE:
            compile_model_with_stock_torch(self.model, self.vllm_config)

    @property
    def dp_size(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return self.parallel_config.data_parallel_size

    @property
    def dp_rank(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return self.parallel_config.data_parallel_rank

    def get_model(self) -> nn.Module:
        return self.model

    def get_draft_model(self) -> nn.Module | None:
        speculator = self.speculator
        if not isinstance(speculator, DraftModelSpeculator):
            return None
        return speculator.model

    def reset_lora_state(self) -> None:
        super().reset_lora_state()
        # Called whenever the target's weights are replaced (reload, weight
        # transfer), so draft weights derived from them must follow.
        draft_model = self.get_draft_model()
        if draft_model is not None:
            with set_current_vllm_config(self.vllm_config):
                refresh_quantized_lm_heads(draft_model)

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload weights in place."""
        vllm_config = self.vllm_config
        model = self.get_model()
        reload_weights(
            vllm_config, model, weights_iterator, weights_path, is_checkpoint_format
        )
        self.reset_lora_state()
        self.reset_encoder_cache()
        self.reset_mm_cache()

    @functools.cached_property
    def main_stream(self) -> torch.cuda.Stream:
        # Cache the default CUDA stream to avoid lookup overhead.
        return torch.cuda.current_stream(self.device)

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        encoder_runner = getattr(self.model_state, "encoder_runner", None)
        return encoder_runner.get_encoder_timing_stats() if encoder_runner else {}

    def get_kv_cache_spec(self):
        kv_cache_spec = get_kv_cache_spec(self.vllm_config)
        # A draft running at DCP=1 under a DCP target keeps a replicated cache.
        if (
            isinstance(self.speculator, DraftModelSpeculator)
            and self.speculator.dcp_size == 1
            and self.dcp_size > 1
        ):
            for name in self.speculator.draft_attn_layer_names & kv_cache_spec.keys():
                kv_cache_spec[name] = replace(kv_cache_spec[name], dcp_sharded=False)
        return kv_cache_spec

    def _check_tree_attention_support(self, draft_layers: set[str]) -> None:
        """Refuse tree verification when a target attention group could not
        keep tree rows apart: its builder must build tree-correct metadata
        (``supports_tree_verify``), or the runner must mask it (FlashAttention-4
        / FlexAttention). Stateful mixers commit through
        ``TreeRecurrentLayers`` instead."""
        spec = getattr(self, "speculative_config", None)
        if spec is None or not getattr(spec, "use_tree", lambda: False)():
            return
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
        from vllm.v1.attention.backends.flex_attention import FlexAttentionBackend
        from vllm.v1.kv_cache_interface import MambaSpec

        masked = {FlashAttentionBackend.get_name(), FlexAttentionBackend.get_name()}
        unsupported = sorted(
            {
                group.backend.get_name()
                for groups in self.attn_groups
                for group in groups
                if not set(group.layer_names) <= draft_layers
                and group.backend.get_name() not in masked
                and not isinstance(group.kv_cache_spec, MambaSpec)
                and not getattr(
                    group.backend.get_builder_cls(), "supports_tree_verify", False
                )
            }
        )
        if unsupported:
            raise ValueError(
                "speculative tree verification needs every target attention "
                "backend to keep tree rows apart, but these do not support it: "
                f"{unsupported}."
            )

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
    ) -> None:
        # GPUWorker finalizes the PD interleave before KV cache initialization.
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config

        block_table_max_model_len = self.max_model_len
        if self.is_encoder_decoder:
            # Cross-attention block tables need to index encoder tokens, which
            # can exceed the decoder's max_model_len.
            block_table_max_model_len = max(
                block_table_max_model_len,
                self.scheduler_config.max_num_encoder_input_tokens,
                getattr(self.model_config.hf_config, "max_source_positions", 0),
            )

        block_sizes = []
        max_num_blocks_per_group = []
        slot_mapping_enabled = []
        dcp_sharded = []
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            spec = kv_cache_group.kv_cache_spec
            block_sizes.append(spec.block_size)
            layer_spec = (
                spec.first_spec if isinstance(spec, UniformTypeKVCacheSpecs) else spec
            )
            slot_mapping_enabled.append(layer_spec.uses_slot_mapping)
            dcp_sharded.append(spec.dcp_sharded)
            # Let each cache type account for CP. Attention KV is DCP-sharded,
            # while Mamba/GDN recurrent state is replicated across DCP ranks.
            max_num_blocks = spec.max_num_blocks_per_req(
                self.vllm_config, block_table_max_model_len
            )
            # Preserve each cache type's alignment requirements after applying
            # its topology-aware block-table width.
            max_num_blocks = get_block_table_width(
                max_num_blocks,
                spec.block_size,
                token_alignment=spec.block_table_token_alignment,
            )
            max_num_blocks_per_group.append(max_num_blocks)

        target_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            # Adaptive verification validates target attention separately.
            target_attn_layer_names = {
                layer_name
                for group in self.kv_cache_config.kv_cache_groups
                for layer_name in group.layer_names
            } - self.speculator.draft_attn_layer_names
        draft_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            draft_attn_layer_names = self.speculator.draft_attn_layer_names
        # Metadata builders select attention kernels that need JIT warmup.
        with self.jit_warmup_registry.activate():
            (
                self.attn_groups,
                attn_cg_support,
                self.kernel_block_sizes,
            ) = init_attn_backend(
                self.kv_cache_config,
                self.vllm_config,
                self.device,
                draft_layer_names=draft_attn_layer_names,
            )
        self._check_tree_attention_support(draft_attn_layer_names or set())
        additional_attn_cg_support = self.model_state.get_additional_cg_support()
        attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)
        # The speculator clears the flag at load time when the checkpoint has
        # no confidence head, so it holds the effective value.
        self.adaptive_verification = maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=getattr(
                self.speculator, "enable_adaptive_verification", False
            ),
            attn_groups=self.attn_groups,
            req_states=self.req_states,
            query_start_loc=self.input_buffers.query_start_loc,
            num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
            max_total_logits=get_max_chunk_logits(self.vocab_size),
            vllm_config=self.vllm_config,
            target_layer_names=target_attn_layer_names,
            additional_attn_cg_support=additional_attn_cg_support,
        )

        self.block_tables = BlockTables(
            block_sizes=block_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            slot_mapping_enabled=slot_mapping_enabled,
            dcp_sharded=dcp_sharded,
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
        )
        if self.pcp_manager is not None:
            self.pcp_manager.set_block_tables(self.block_tables)
        self.ubatch_runner = maybe_build_ubatch_runner(
            self.vllm_config,
            self.device,
            self.model_state,
            self.attn_groups,
            self.kv_cache_config,
            self.max_num_reqs,
        )
        if self.speculator is not None:
            self.speculator.pcp_manager = self.pcp_manager
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=self.cache_config.use_replayssm,
        )
        piecewise_capture_available = bool(
            envs.VLLM_USE_BREAKABLE_CUDAGRAPH or has_compiled_submodule(self.model)
        )
        if self.adaptive_verification is not None:
            self.compilation_config.cudagraph_mode = resolve_adaptive_cudagraph_mode(
                self.compilation_config.cudagraph_mode,
                piecewise_capture_available=piecewise_capture_available,
            )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            attn_cg_support.min_cg_support,
            attn_cg_support.min_cg_attn_backend,
            self.decode_query_len,
            use_v2_model_runner=True,
            kv_cache_config=self.kv_cache_config,
            max_num_reqs=self.max_num_reqs,
            is_profiling=is_profiling,
            piecewise_capture_available=piecewise_capture_available,
        )
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=self.decode_query_len,
            lora_capture_cases=self.lora_capture_cases,
            varlen_decode=self.adaptive_verification is not None,
            ubatch_runner=self.ubatch_runner,
            decode_query_lens=(
                sorted(self._decode_query_lens)
                if len(self._decode_query_lens) > 1
                else None
            ),
        )
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
                self.cudagraph_manager, self.max_num_tokens
            )
        check_attention_cp_compatibility(self.vllm_config, target_attn_layer_names)
        if isinstance(self.speculator, DraftModelSpeculator):
            # HACK(woosuk)
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
            )
        if self.speculator is not None:
            # After set_attn, so the speculator can size its cudagraph mode
            # to its own attention support.
            self.speculator.init_cudagraph_manager(cudagraph_mode)

        # Capture warmup providers that depend on allocated KV-cache strides.
        with self.jit_warmup_registry.activate():
            kv_caches_dict = init_kv_cache(
                self.compilation_config.static_forward_context,
                self.kv_cache_config,
                self.device,
                self.kernel_block_sizes,
                self.vllm_config,
                kv_cache_allocation_context=kv_cache_allocation_context,
                block_tables=self.block_tables,
                # Draft groups build their own metadata, so they map the views too.
                attn_groups=(
                    g
                    for groups in self.attn_groups
                    + getattr(self.speculator, "attn_groups", [])
                    for g in groups
                ),
            )
        self.kv_caches = [
            cache for cache in kv_caches_dict.values() if cache.device == self.device
        ]
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
        self._kv_cache_views_by_name = {
            name: cache
            for name, cache in kv_caches_dict.items()
            if cache.device == self.device
        }
        if self._tree_recurrent is not None:
            self._tree_recurrent.bind_kv_cache_groups(
                self.kv_cache_config.kv_cache_groups
            )
        if (
            not is_profiling
            and self.speculative_config is not None
            and self.speculative_config.use_tree()
        ):
            self._init_tree_compaction()
        if is_profiling:
            self.kv_connector = NO_OP_KV_CONNECTOR
        else:
            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)

            # AuxOutput connector requires resolved kv_cache_config.
            if self.vllm_config.aux_output_config.enabled:
                self.aux_output_connector = get_aux_output_connector(
                    self.model, self.vllm_config, kv_cache_config
                )

    def _init_kv_zero_meta(self) -> None:
        """Build KV-block zeroing metadata; invoked from gpu_worker."""
        self.kv_block_zeroer = KVBlockZeroer(
            self.device,
            attn_groups_iter=(g for groups in self.attn_groups for g in groups),
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=self.compilation_config.static_forward_context,
            num_blocks=self.kv_cache_config.num_blocks,
        )

    @torch.inference_mode()
    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        context_len: int = 0,
        skip_eplb: bool = False,
        is_profile: bool = False,
        valid_dummy_state_slots: bool = False,
        uniform_query_len: int | None = None,
        randomize_inputs: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if skip_attn and not is_profile:
            raise ValueError(
                "skip_attn must only be True for initial memory profiling."
            )

        # Create a dummy scheduler output. Standalone AR speculation adds
        # one correction slot per request during prefill. The scheduler
        # accounts for these slots, while dummy runs bypass the scheduler.
        # Adjust the dummy token count only when the expanded draft batch
        # would exceed the token budget.
        num_reqs = min(num_tokens, self.max_num_reqs)
        tree_ctx = getattr(self, "_tree_ctx", None)
        if tree_ctx is not None:
            # A dummy step fills no trees; size tree kernels for its widest.
            tree_ctx.step_width = (
                uniform_query_len - 1
                if uniform_query_len is not None
                else tree_ctx.max_width
            )
        if uniform_query_len is not None:
            # A uniform decode at a query length other than decode_query_len
            # (an adaptive tree verify width).
            assert num_tokens % uniform_query_len == 0
            num_reqs = num_tokens // uniform_query_len
        elif uniform_decode:
            # HACK(lucas): for now since the worker is shared between MRV1 and MRV2,
            # and for spec-decode with MTP we want to make sure the dummy runs use
            # 1+num_speculative_tokens we use max here, this will likely be eventually
            # changed in the worker: https://github.com/vllm-project/vllm/pull/35243
            num_tokens = max(num_tokens, self.decode_query_len)
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
        elif self.speculator is not None:
            num_reqs = min(
                num_reqs, self.max_num_tokens // self.speculator.num_query_per_req
            )
            num_tokens = min(
                num_tokens,
                self.max_num_tokens
                - num_reqs * self.speculator.num_extra_query_per_req,
            )

        assert num_tokens <= self.max_num_tokens, (
            f"Dummy run with {num_tokens} tokens exceeds max_num_batched_tokens "
            f"({self.max_num_tokens})"
        )

        # Distribute the remainder evenly so no dummy request exceeds
        # ceil(num_tokens / num_reqs) <= max_model_len tokens.

        num_tokens_per_request = [
            num_tokens // num_reqs + (i >= num_reqs - num_tokens % num_reqs)
            for i in range(num_reqs)
        ]

        assert sum(num_tokens_per_request) == num_tokens
        num_scheduled_tokens = {
            f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
        }
        dummy_scheduler_output = SchedulerOutput.make_empty()
        dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
        dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens

        # Disable any use of KVConnector for dummy runs.
        self.kv_connector.set_disabled(True)

        # Get the intermediate tensors for the dummy run.
        intermediate_tensors = None
        if not self.is_first_pp_rank:
            assert self.intermediate_tensors is not None
            intermediate_tensors = self.intermediate_tensors[:num_tokens]

        max_loras = self.lora_config.max_loras if self.lora_config is not None else 0
        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens=np.array(num_tokens_per_request, dtype=np.int32),
            num_sampled_tokens=None,
            remove_lora=True,
            num_active_loras=max_loras,
        ):
            # Execute the model.
            self.execute_model(
                dummy_scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                is_profile=is_profile,
                context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
                randomize_inputs=randomize_inputs,
            )
        self.kv_connector.set_disabled(False)

        # Non-last PP ranks don't produce output for sampling.
        if not self.is_last_pp_rank:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        self.execute_model_state = None

        self.step_timing.forward_end()

        # dummy run the eagle speculator's propose to ensure DP/EP sync.
        if self.speculator is not None:
            assert self.sampler is not None
            self.step_timing.drafter_start()
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
            if self.speculator.supports_mm_inputs:
                all_false = torch.zeros(
                    input_batch.num_tokens, dtype=torch.bool, device="cpu"
                )
                mm_inputs = [], all_false

            spec_hidden_states = get_drafter_hidden_states(self.model, hidden_states)
            if isinstance(self.sampler, GPUWatermarkSampler):
                self.speculator.prepare_watermarking(
                    self.sampler, input_batch.idx_mapping
                )
            with use_workspace_lane(self._draft_workspace_lane):
                self.speculator.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings_by_layer,
                    last_hidden_states=spec_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=torch.ones(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    num_rejected=torch.zeros(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    last_sampled=self.req_states.last_sampled_tokens,
                    next_prefill_tokens=self.req_states.next_prefill_tokens,
                    temperature=self.sampler.sampling_states.temperature.gpu,
                    seeds=self.sampler.sampling_states.seeds.gpu,
                    dp_sync_state=dp_sync_state,
                    dummy_run=True,
                    skip_attn_for_dummy_run=skip_attn,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                )
            self.step_timing.drafter_end()

        assert hidden_states is not None  # Last PP rank always has hidden_states
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        return hidden_states, sample_hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        dummy_input_batch = InputBatch.make_dummy(
            num_reqs, num_reqs, self.input_buffers
        )

        # NOTE(woosuk): During the initial memory profiling, the sampler may skip
        # top_k, top_p, and logprobs, using less GPU memory than what is possible
        # during actual execution.
        assert self.sampler is not None
        self.sampler(logits, dummy_input_batch)

    @torch.inference_mode()
    def _dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.pooling_runner is not None
        self.pooling_runner.dummy_pooler_run(hidden_states)

    @torch.inference_mode()
    def profile_run(self, randomize_inputs: bool = False) -> None:
        self._reserve_tree_compaction()
        if self.supports_mm_inputs and self.is_first_pp_rank:
            mm_config = self.model_config.multimodal_config
            if mm_config is not None and not mm_config.skip_mm_profiling:
                mm_budget = MultiModalBudget(
                    self.vllm_config, self.mm_registry, enable_cache=False
                )
                dummy_mm_inputs = mm_budget.get_dummy_encoder_profile_inputs()
                self.model_state.encoder_runner.profile_encoder_cache(
                    dummy_mm_inputs, mm_budget
                )

        hidden_states, sample_hidden_states = self._dummy_run(
            self.max_num_tokens,
            skip_attn=True,
            is_profile=True,
            randomize_inputs=randomize_inputs,
        )

        # Only run sampler/pooler on last PP rank (non-last ranks return None).
        if self.is_last_pp_rank:
            assert sample_hidden_states is not None
            if self.pooling_runner is None:
                self._dummy_sampler_run(sample_hidden_states)
            else:
                self._dummy_pooler_run(hidden_states)

        torch.accelerator.synchronize()
        del hidden_states, sample_hidden_states
        self.reset_encoder_cache()
        gc.collect()

    def reset_mm_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()
        if self.pooling_runner is not None:
            self.pooling_runner.clear()

    def release_late_interaction_query_cache(self, query_keys: list[str]) -> None:
        if self.pooling_runner is not None:
            self.pooling_runner.release_late_interaction_query_cache(query_keys)

    @torch.inference_mode()
    def profile_cudagraph_memory(self) -> int:
        """Estimate the GPU memory required to capture CUDA graphs."""
        # Runs before the KV cache exists, outside compile_or_warm_up_model.
        with self.eplb.suppress():
            return _profile_cudagraph_memory(self)

    def needs_cudagraph_capture(self) -> bool:
        """Whether capture_model() has any CUDA graphs left to capture."""
        return (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        ) or (
            self.cudagraph_manager is not None
            and self.cudagraph_manager.needs_capture()
        )

    @torch.inference_mode()
    def _make_tree_capture_mask_attach(self) -> Callable[[dict[str, Any]], None]:
        """Return a hook attaching the FA4 tree mask to captured metadata.

        The static tree path captures its ``1 + B`` uniform tree-verify decode
        through the V2 uniform FULL-graph machinery. The tree ``mask_mod`` and
        its aux pools are data-dependent per step, so capture bakes the
        ``mask_mod`` closure plus the persistent aux buffer addresses into the
        graph and refreshes the buffer contents before each replay (see
        ``_stage_tree_fa4_mask``). The returned closure runs per captured
        descriptor, attaching the mask to that descriptor's freshly built
        metadata.
        """
        spec = self.speculative_config
        assert spec is not None
        if spec.tree_attention_backend != "fa4":
            raise RuntimeError(
                "tree CUDA-graph capture of the tree-verify decode currently "
                f"supports tree_attention_backend='fa4' only, got "
                f"'{spec.tree_attention_backend}'. Run tree verification with "
                "'fa4' (the default) under cudagraph mode, or keep flex eager "
                "(-cc.cudagraph_mode=none)."
            )
        mode = self.compilation_config.cudagraph_mode
        if mode is None or not mode.has_full_cudagraphs():
            # tree-verify capture is the FULL uniform 1+B decode graph
            # only; a mode without FULL (e.g. PIECEWISE-only) can never serve
            # it, and baking the mask into PIECEWISE descriptors is unsafe
            # (wrong q layout for mixed batches). Fail closed rather than
            # capture graphs that would be replayed without the mask.
            raise RuntimeError(
                "tree CUDA-graph capture requires a cudagraph mode with FULL "
                "decode graphs (FULL / FULL_DECODE_ONLY / FULL_AND_PIECEWISE), "
                f"got cudagraph_mode={mode}. Run tree verification with a FULL-capable "
                "cudagraph mode or cudagraph_mode=none (eager)."
            )
        width = spec.max_tree_budget
        self._ensure_tree_mask_buffers(width)
        # Pre-fill the pools so the captured descriptor sees a valid (treeless)
        # mask; real steps refresh them before replay.
        assert self._tree_mask_words is not None
        assert self._tree_mask_c is not None
        assert self._tree_mask_depths is not None
        self._tree_mask_words.zero_()
        self._tree_mask_c.zero_()
        self._tree_mask_depths.zero_()
        # The window is a fixed engine-run property (kv cache group spec), so
        # bake the per-layer window map into the captured attach hook.
        window_layer = self._tree_window(self._fa4_tree_verify_layer_names())

        def attach(attn_metadata: dict[str, Any] | None) -> None:
            # The pools are sized max_num_reqs; a captured descriptor uses at
            # most that many (padded) requests, so hand the full pools over.
            self._attach_fa4_tree_mask_impl(
                attn_metadata,
                self.max_num_reqs,
                self._tree_mask_c,
                self._tree_mask_words,
                width,
                window_layer,
                self._tree_mask_depths,
            )

        return attach

    def _tree_force_eager(self, uniform_tok_count: int | None) -> bool:
        """Whether a scheduled batch must run eager under tree CUDA graphs.

        Tree verify captures and replays the target tree-verify decode only as a FULL
        uniform ``(num_reqs, 1 + B)`` graph: the tree mask is baked into FULL
        captures, whose q_idx layout is that verify block alone. Any other
        batch shape (a co-scheduled prefill chunk, a treeless decode) must not
        replay a FULL graph. PIECEWISE graphs are fine: attention runs outside
        the captured pieces with this step's metadata and attached tree mask,
        so only a cudagraph mode that serves mixed batches with FULL graphs
        forces those batches eager.
        """
        if self.speculative_config is None or not self.speculative_config.use_tree():
            return False
        mixed_mode = self.compilation_config.cudagraph_mode.mixed_mode()
        return (
            uniform_tok_count not in self._decode_query_lens
            and mixed_mode == CUDAGraphMode.FULL
        )

    def _tree_trim_verify_width(
        self, scheduler_output: SchedulerOutput
    ) -> SchedulerOutput:
        """Verify only each tree's first ``w`` nodes this step.

        ``w`` comes from the adaptive width controller. Trees are best-first,
        so any prefix is a valid tree. The scheduler's own output is left
        untouched: it rolls back the trimmed drafts as rejected ones.
        Structured-output batches keep the full width, since their grammar
        bitmask rows were built for every scheduled draft.
        """
        ctl = self._tree_width_ctl
        pp_widths = getattr(self, "_tree_pp_widths", None)
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        if (
            (ctl is None and pp_widths is None)
            or not draft_tokens
            or scheduler_output.has_structured_output_requests
        ):
            self._tree_step_pure = False
            return scheduler_output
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
            timed = getattr(self, "_tree_step_pure", False)
            self._tree_step_pure = (
                len(draft_tokens) == len(scheduler_output.num_scheduled_tokens)
                and not scheduler_output.scheduled_new_reqs
            )
            width = self._select_tree_width(slots, timed)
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

    def _select_tree_width(self, slots: np.ndarray, timed: bool) -> int:
        """The adaptive verify width for requests ``slots``. ``timed``:
        whether the step since the previous selection was a pure tree decode
        step."""
        ctl = self._tree_width_ctl
        assert ctl is not None
        width = ctl.select(slots, timed)
        parallel_config = getattr(self, "parallel_config", None)
        if parallel_config is not None and parallel_config.tensor_parallel_size > 1:
            # Tensor-parallel ranks time their own steps, so their controllers
            # drift apart; they must verify the same width (or their
            # collectives mismatch) and draft the same trees: rank 0 decides.
            width = get_tp_group().broadcast_object(width, src=0)
        return width

    @torch.inference_mode()
    def _profile_tree_width_costs(self, ctl: TreeWidthController) -> None:
        """Profile a uniform decode step's GPU time per verify width and
        request count: target verify forward, every verify row's logits and
        draw, and the drafter.

        Captured graphs are timed by back-to-back replays, so host launch
        overhead (hidden behind the GPU while serving) stays out of the cost.
        Shapes without a graph are timed as whole dummy steps.
        """
        num_reps = 5
        # Sample a little past the captured sizes (where steps lose their
        # graphs); the table extrapolates linearly beyond.
        max_tokens = min(
            self.max_num_tokens,
            2 * (self.compilation_config.max_cudagraph_capture_size or 0),
        )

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

        def logits_argmax(rows: torch.Tensor) -> torch.Tensor:
            return self.model.compute_logits(rows).argmax(dim=-1)

        manager = self.cudagraph_manager
        assert manager is not None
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
                step = functools.partial(
                    self._dummy_run,
                    num_tokens,
                    uniform_query_len=query_len,
                    context_len=context_len,
                )
                hidden_states = step()[0]
                desc = manager.dispatch(
                    num_reqs, num_tokens, query_len, num_active_loras=0
                )
                if desc.cg_mode != CUDAGraphMode.FULL:
                    samples[(width, num_reqs)] = gpu_ms(step)
                    continue
                if num_reqs not in draft_ms:
                    draft_ms[num_reqs] = self._profile_draft_graph_ms(num_reqs, gpu_ms)
                assert hidden_states is not None
                target_ms = gpu_ms(functools.partial(manager.run_fullgraph, desc))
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
        ctl.set_cost_table(build_cost_table(samples, ctl.widths, self.max_num_reqs))
        logger.info(
            "Adaptive tree verify widths %s, profiled step ms: %s",
            ctl.widths,
            {k: round(v, 3) for k, v in sorted(samples.items())},
        )

    def _profile_draft_graph_ms(
        self, num_reqs: int, gpu_ms: Callable[[Callable[[], Any]], float]
    ) -> float:
        """GPU time of the drafter's FULL graph for ``num_reqs`` (0 if the
        drafter has no graph at that size)."""
        manager = getattr(self.speculator, "query_cudagraph_manager", None)
        if manager is None:
            return 0.0
        query_len = self.speculator.num_query_per_req  # type: ignore[union-attr]
        desc = manager.dispatch(
            num_reqs, num_reqs * query_len, query_len, num_active_loras=0
        )
        if desc.cg_mode != CUDAGraphMode.FULL:
            return 0.0
        return gpu_ms(lambda: manager.run_fullgraph(desc))

    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        assert self.cudagraph_manager is not None
        capture_encoder = (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        )
        capture_decoder = self.cudagraph_manager.needs_capture()
        tree_capture_mask_attach: Callable[[dict[str, Any]], None] | None = None
        spec = getattr(self, "speculative_config", None)
        if capture_decoder and spec is not None and spec.use_tree():
            # Tree verify captures its uniform 1+B target tree-verify decode through
            # the V2 uniform FULL-graph machinery, with the FA4 tree mask
            # baked into the captured metadata (see
            # _make_tree_capture_mask_attach). Configs the capture cannot yet
            # support (flex, or a cudagraph mode without FULL) fail closed
            # here rather than replaying the tree batch with the wrong mask.
            tree_capture_mask_attach = self._make_tree_capture_mask_attach()
        if not capture_encoder and not capture_decoder:
            logger.warning(
                "Skipping encoder and decoder CUDA graph capture. To enable "
                "encoder capture, ensure `cudagraph_mm_encoder` is enabled; "
                "to enable decoder capture, ensure `cudagraph_mode` is not `NONE`."
            )
            return 0

        compilation_counter.num_gpu_runner_capture_triggers += 1

        start_time = time.perf_counter()
        with freeze_gc_for_cudagraph_capture():
            torch.accelerator.empty_cache()
            start_free_gpu_memory = torch.accelerator.get_memory_info()[0]

            with self.maybe_setup_dummy_loras(self.lora_config):
                if capture_encoder:
                    self.model_state.encoder_runner.capture()

                if capture_decoder:
                    input_buffers = self.input_buffers
                    if self.pcp_manager is not None:
                        input_buffers = self.pcp_manager.input_buffers
                    self.cudagraph_manager.capture(
                        self.model,
                        self.model_state,
                        input_buffers,
                        self.intermediate_tensors,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        pcp_manager=self.pcp_manager,
                        has_lora=self.lora_config is not None,
                        use_aux_hidden_state_outputs=self.use_aux_hidden_state_outputs,
                        lora_capture_hook=create_lora_capture_hook(
                            self.lora_config, self
                        ),
                        tree_mask_attach=tree_capture_mask_attach,
                        tree_verify=getattr(self, "_tree_ctx", None),
                    )
                    self.model_state.capture_inner_cudagraphs(
                        input_buffers,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                    )
                    if self.speculator is not None:
                        with use_workspace_lane(self._draft_workspace_lane):
                            self.speculator.capture()
                    if self.adaptive_verification is not None:
                        with self.step_timing.collect() as timings:
                            for batch in self.adaptive_verification.batches_to_profile(
                                self.cudagraph_manager.captured_token_counts()
                            ):
                                self._dummy_run(**batch)
                        self.adaptive_verification.set_initial_cost_curves(timings)
                    if (
                        getattr(self, "_tree_width_ctl", None) is not None
                        and not profile_only
                    ):
                        self._profile_tree_width_costs(self._tree_width_ctl)
                    self.kv_connector.reset_capture_state()

            end_free_gpu_memory = torch.accelerator.get_memory_info()[0]

        if not profile_only:
            # Lock workspace to prevent resizing during execution. A resize after
            # capture frees the static cuda graph buffer.
            lock_workspace()

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        # This usually takes 5~20 seconds.
        logger.info(
            "Graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    def _remove_request(self, req_id: str) -> bool:
        # Call model_state.remove_request *before* req_states.remove_request
        # so the model_state can still look up the slot index.
        self.model_state.remove_request(req_id)
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        if self.pooling_runner is not None:
            self.pooling_runner.remove_request(req_idx)
        if self.pp_handler is not None:
            self.pp_handler.on_req_idx_freed(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        if self.pooling_runner is not None:
            # Preempted docs keep their query-use reservation until rescheduled.
            self.pooling_runner.on_requests_finished(finished_req_ids)
        preempted_req_ids = scheduler_output.preempted_req_ids
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        # Sorted so every TP rank frees request slots in the same order.
        # Features like batch-sharded sampling derive rank request ownership
        # from the slot index.
        for req_id in sorted(finished_req_ids):
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def update_pp_decode_requests(self):
        # For non-last PP ranks, update decode requests with sampler output from
        # the prior step in which they were scheduled (pp_size steps ago).
        if self.pp_handler is not None:
            outputs = self.pp_handler.get_prev_sampled_outputs(
                self.req_states.draft_tokens
            )
            if outputs is not None:
                tree = outputs.pop("tree", None)
                if tree is not None:
                    self._apply_relayed_trees(**tree)
                self.postprocess_sampled(**outputs)

    def _apply_relayed_trees(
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
        (as ``_compact_tree_accepted_kv`` does there), then stores the next
        trees for this stage's ``_load_trees``. Requests freed since the
        verify (``keep_np`` false) are skipped: their blocks may be reused.
        """
        keep = torch.as_tensor(keep_np, device=self.device)
        if accepted_arenas is not None and tree_batch is not None:
            assert tree_anchors is not None
            compaction = self._tree_compaction
            if compaction is not None:
                num_reqs = idx_mapping.shape[0]
                block_tables = self.block_tables.gather_block_tables(
                    idx_mapping, num_reqs_padded=num_reqs
                )
                compaction.compact(
                    torch.where(keep, num_sampled, 1),
                    accepted_arenas,
                    tree_batch.drafts,
                    tree_anchors,
                    block_tables,
                    num_reqs,
                    tree_batch=tree_batch,
                )
        if tree_packed is not None:
            if self._tree_store is None:
                self._tree_store = torch.zeros(
                    self.max_num_reqs,
                    tree_packed.shape[1],
                    dtype=tree_packed.dtype,
                    device=self.device,
                )
            rows = idx_mapping_np[keep_np]
            self._tree_store[torch.as_tensor(rows, device=self.device)] = tree_packed[
                keep
            ]
            self._tree_valid[rows] = True
            if self._tree_pp_widths is not None and tree_widths is not None:
                self._tree_pp_widths[rows] = tree_widths[keep_np]

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req_data in scheduler_output.scheduled_new_reqs:
            assert new_req_data.prefill_token_ids is not None
            req_id = new_req_data.req_id

            # Streaming input update: request already exists from a prior
            # chunk. Remove old state so it can be cleanly re-added below
            # with the updated prompt_token_ids and mm_features.
            self._remove_request(req_id)

            prompt_len = new_req_data.prompt_len
            sampling_params = new_req_data.sampling_params
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=sampling_params.max_tokens if sampling_params else 1,  # type: ignore[arg-type]
            )
            req_index = self.req_states.req_id_to_index[req_id]
            # A reused request-state slot must not serve its previous
            # occupant's drafted tree.
            self._tree_valid[req_index] = False
            if self._tree_pp_widths is not None:
                self._tree_pp_widths[req_index] = 0
            if self._tree_width_ctl is not None:
                self._tree_width_ctl.add_request(req_index)
            if self.adaptive_verification is not None:
                self.adaptive_verification.add_request(req_index)

            if self.pooling_runner is not None:
                assert new_req_data.pooling_params is not None
                self.pooling_runner.add_request(
                    req_id,
                    req_index,
                    new_req_data.pooling_params,
                    new_req_data.prompt_token_ids,
                )

            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)

            self.model_state.add_request(req_index, new_req_data)
            self.block_tables.append_block_ids(
                req_index, new_req_data.block_ids, overwrite=True
            )
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)

            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                self.sampler.add_request(req_index, new_req_data.sampling_params)
                assert self.prompt_logprobs_worker is not None
                self.prompt_logprobs_worker.add_request(
                    req_id, req_index, new_req_data.sampling_params
                )

        if scheduler_output.scheduled_new_reqs:
            self.req_states.apply_staged_writes()
            self.model_state.apply_staged_writes()
        if self.sampler is not None:
            self.sampler.apply_staged_writes()

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Add new blocks and update num_computed_tokens for the existing requests.
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        for req_id, num_computed_tokens, req_new_block_ids in zip(
            reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            if req_new_block_ids is not None:
                self.block_tables.append_block_ids(
                    req_index, req_new_block_ids, overwrite=False
                )

        # Update CPU num_computed_prefill_tokens.
        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len.np,
            out=self.req_states.num_computed_prefill_tokens,
        )

        # Zero GPU memory for freshly allocated cache blocks to prevent
        # stale NaN/data from corrupting attention or SSM computation.
        if scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)

        # Apply copy-on-write block copies for partial prefix-cache hits, after
        # zeroing new blocks and before the forward pass reads them.
        if scheduler_output.kv_cache_block_copies:
            copy_kv_cache_blocks_inplace(
                self.kv_caches,
                self.kv_cache_config.num_blocks,
                scheduler_output.kv_cache_block_copies,
            )

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple["BatchReqState | None", int | None]:
        """Gather CPU request state for the scheduled batch, in batch order.
        Returns (batch_state, uniform_decode_token_count)
        """
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())

        if dummy_run:
            # Dummy batches are uniform by construction.
            return None, get_uniform_decode_token_count(
                num_reqs, num_toks, max_query_len, decode_graph_eligible=True
            )

        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(
            num_tokens_per_req, draft_tokens, self.decode_query_len
        )

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np.any())
        max_seq_len_np = None
        if self.use_pp and has_prefill:
            # consumed by the PP `compute_need_sampled_mask` for batches with prefill.
            max_seq_len_np = self.req_states.max_seq_len[idx_mapping_np]

        num_draft_tokens_np = None
        if draft_tokens:
            num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
            num_draft_tokens_np = np.fromiter(
                num_drafts_iter, dtype=np.int32, count=num_reqs
            )
            if self.adaptive_verification is not None:
                num_toks = self.adaptive_verification.get_num_tokens(
                    num_tokens_per_req, draft_tokens
                )

        prefill_runs_as_decode_np = None
        decode_graph_eligible = not has_prefill
        if has_prefill and self.pcp_manager is None:
            # One new prompt token over existing context (possibly padded with
            # placeholder drafts) runs as a decode. PCP partitions prefill rows.
            num_new_tokens = num_scheduled_tokens
            if num_draft_tokens_np is not None:
                num_new_tokens = num_new_tokens - num_draft_tokens_np
            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
            decode_graph_eligible = bool(
                (prefill_runs_as_decode_np | ~is_prefilling_np).all()
            )

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            num_draft_tokens_np=num_draft_tokens_np,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: "BatchReqState",
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        assert num_tokens > 0
        is_padding = self.input_buffers.is_padding[:num_tokens_after_padding]
        if envs.VLLM_MOE_SKIP_PADDING:
            is_padding[:num_tokens].fill_(False)
            is_padding[num_tokens:].fill_(True)

        req_ids = batch_req_state.req_ids
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_mapping = async_tensor_h2d(
            idx_mapping_np, device=self.device, dtype=torch.int64
        )
        num_reqs = len(req_ids)

        # Get the number of draft tokens for each request.
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_draft_tokens_per_req = None
        slot_positions = None
        trees = None
        tree_batch = None
        if not draft_tokens and self.model_state.num_new_sampled_tokens_per_step == 1:
            # No draft token scheduled (common case).
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
            cu_num_logits = torch.arange(
                num_reqs + 1, device=self.device, dtype=torch.int32
            )
            expanded_idx_mapping = idx_mapping
            expanded_local_pos = torch.zeros(
                num_reqs, dtype=torch.int32, device=self.device
            )
        else:
            num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            # combine_sampled_and_draft_tokens places a request's logits rows
            # at [query_end - num_logits, query_end). Fewer query rows than
            # that would silently select the preceding request's hidden states.
            assert (num_scheduled_tokens_np >= num_logits).all()
            cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_num_logits_np[0] = 0
            np.cumsum(num_logits, out=cu_num_logits_np[1:])
            cu_num_logits = async_tensor_h2d(cu_num_logits_np, device=self.device)
            if (
                self.speculative_config is not None
                and self.speculative_config.use_tree()
            ):
                # The trees drafted last step stay on device; each scheduled
                # request's tree is as wide as its scheduled draft count.
                tree_batch = self._load_trees(
                    req_ids, idx_mapping, idx_mapping_np, num_draft_tokens_per_req
                )
                if tree_batch is not None:
                    trees = tree_batch.drafts
        use_trees = tree_batch is not None

        # flex/fa4 verify: stage the per-request tree mask inputs (context
        # length C per request, ancestor-or-self words) so execute_model can
        # attach them to the Flex/FA4 metadata after prepare_attn.
        self._stage_tree_flex_mask(use_trees, trees, num_reqs, idx_mapping, tree_batch)
        self._stage_tree_fa4_mask(use_trees, trees, num_reqs, idx_mapping, tree_batch)

        # The general branch also serves a no-draft batch with k != 1, and
        # compact_batch's budget is only primed when drafts are scheduled.
        adaptive_verification = self.adaptive_verification if draft_tokens else None
        num_scheduled_tokens_upper_bound = num_scheduled_tokens_np
        if adaptive_verification is not None:
            # num_scheduled_tokens represents the draft budget evenly distributed across
            # all verification requests, `reallocate_drafts` will unevenly assign the
            # draft budget to requests on the GPU side only.
            num_scheduled_tokens_np, cu_num_logits_np = (
                adaptive_verification.compact_batch(
                    num_draft_tokens_per_req,
                    num_scheduled_tokens_np,
                    cu_num_logits_np,
                )
            )

        # Get query_start_loc.
        # num_reqs_padded is None for PIECEWISE graphs (no request padding needed)
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        query_start_loc_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
        # Pad for full CUDA graph mode.
        # Some attention backends like FA3 require query_start_loc to be non-decreasing.
        query_start_loc_np[num_reqs + 1 :] = num_tokens
        query_start_loc = self.input_buffers.query_start_loc
        async_tensor_h2d(query_start_loc_np, out=query_start_loc)
        if adaptive_verification is not None:
            cu_num_logits, query_start_loc, total_num_draft_tokens = (
                adaptive_verification.reallocate_drafts(req_ids, idx_mapping)
            )
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
        if num_draft_tokens_per_req is not None:
            expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                idx_mapping, total_num_logits, cu_num_logits, self.decode_query_len
            )
        query_start_loc_np = query_start_loc_np[: num_reqs_padded + 1]
        query_start_loc = query_start_loc[: num_reqs_padded + 1]

        # Get prefill tokens if any.
        if batch_req_state.has_prefill:
            prepare_prefill_inputs(
                self.input_buffers.input_ids,
                self.req_states.next_prefill_tokens,
                idx_mapping,
                query_start_loc,
                self.req_states.all_token_ids.gpu,
                self.req_states.prefill_len.gpu,
                self.req_states.num_computed_tokens.gpu,
            )

        # Prepare positions and seq_lens.
        prepare_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            self.req_states.num_computed_tokens.gpu,
            self.input_buffers.positions,
            self.input_buffers.seq_lens,
        )
        seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

        # Some input token ids are directly read from the last sampled tokens
        # and draft tokens. Also, get the logits indices to sample tokens from.
        logits_indices = combine_sampled_and_draft_tokens(
            self.input_buffers.input_ids,
            idx_mapping,
            self.req_states.last_sampled_tokens,
            query_start_loc,
            seq_lens,
            self.req_states.prefill_len.gpu,
            self.req_states.draft_tokens,
            cu_num_logits,
            total_num_logits,
            self.model_state.num_new_sampled_tokens_per_step,
        )

        if trees is not None:
            # tree verify block: snapshot consecutive positions for slot
            # mapping, then rewrite the block rows (see prepare_tree_inputs).
            slot_positions = self.input_buffers.slot_positions[
                :num_tokens_after_padding
            ]
            slot_positions.copy_(
                self.input_buffers.positions[:num_tokens_after_padding]
            )
            prepare_tree_inputs(
                self.input_buffers.input_ids[:num_tokens_after_padding],
                self.input_buffers.positions[:num_tokens_after_padding],
                slot_positions,
                idx_mapping,
                self.req_states.last_sampled_tokens,
                query_start_loc,
                seq_lens,
                self.req_states.prefill_len.gpu,
                cu_num_logits,
                logits_indices,
                trees,
                tree_batch=(
                    (tree_batch.token_ids, tree_batch.depths, tree_batch.widths)
                    if tree_batch is not None
                    else None
                ),
            )
            if self._tree_ctx is not None and tree_batch is not None:
                self._tree_ctx.step_width = int(tree_batch.widths_np.max())
                self._tree_ctx.fill(
                    query_start_loc,
                    num_reqs,
                    tree_batch.parents,
                    tree_batch.widths,
                    tree_batch.widths_np,
                )

        fast_prefill = None
        if self.fast_prefill is not None:
            fast_prefill = self.fast_prefill.prepare(
                logits_indices,
                num_reqs,
                cu_num_logits_np,
                batch_req_state.has_prefill,
                batch_desc,
                num_active_loras=num_active_loras,
            )

        # CPU upper bound on seq_lens; padded entries left at zero.
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens_upper_bound,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        seq_lens_cpu_upper_bound = torch.from_numpy(seq_lens_cpu_upper_bound_np)

        prompt_lens = None
        if self.model_config.rswa_window is not None:
            # prompt_lens is only used in R-SWA case.
            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]

        input_batch = InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_upper_bound,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],
            positions=self.input_buffers.positions[:num_tokens_after_padding],
            slot_positions=slot_positions,
            trees=trees,
            tree_batch=tree_batch,
            tree_verify=self._tree_ctx if tree_batch is not None else None,
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=prompt_lens,
            fast_prefill=fast_prefill,
            max_query_len=(
                int(num_scheduled_tokens_upper_bound.max())
                if adaptive_verification is not None
                else None
            ),
        )
        if self.pcp_manager is not None:
            input_batch = self.pcp_manager.partition_batch(input_batch, batch_desc)
        return input_batch

    def _stage_tree_flex_mask(
        self,
        use_trees: bool,
        trees: "list[TreeDraft | None] | None",
        num_reqs: int,
        idx_mapping: torch.Tensor,
        tree_batch: "TreeBatch | None" = None,
    ) -> None:
        """Stage the flex-tree per-request mask inputs, or clear them.

        Only active on tree batches with ``tree_attention_backend ==
        "flex"``; and attaches the tree mask in ``execute_model``. For every
        other batch the pending field is cleared so no stale mask leaks into a
        later step. Writes into the same persistent pools the FA4 path uses,
        so the flex mask mod captures stable addresses across steps (torch
        compile guards on the captured tensors' identity and shape, so a fresh
        allocation per step forces a recompile per step).
        """
        spec = self.speculative_config
        self._pending_tree_flex_mask = None
        if not (
            use_trees and spec is not None and spec.tree_attention_backend == "flex"
        ):
            return
        from vllm.v1.worker.gpu.spec_decode.tree.attention import (
            fill_tree_mask_inputs,
            fill_tree_mask_inputs_batched,
        )

        width = spec.max_tree_budget
        self._ensure_tree_mask_buffers(width)
        assert self._tree_mask_words is not None
        assert self._tree_mask_c is not None
        assert self._tree_mask_depths is not None
        if tree_batch is not None:
            fill_tree_mask_inputs_batched(
                self._tree_mask_words,
                self._tree_mask_c,
                self._tree_mask_depths,
                tree_batch,
                self.req_states.num_computed_tokens.gpu,
                idx_mapping,
            )
        else:
            fill_tree_mask_inputs(
                self._tree_mask_words,
                self._tree_mask_c,
                trees,
                num_reqs,
                width,
                self.req_states.num_computed_tokens.gpu[idx_mapping],
                depths_out=self._tree_mask_depths,
            )
        # Per-layer sliding windows (positional-window term of the attached
        # flex mask) and the per-request node depths backing it.
        window_map = self._tree_window(self._tree_verify_layer_names())
        self._pending_tree_flex_mask = (
            num_reqs,
            self._tree_mask_c,
            self._tree_mask_words,
            width,
            window_map,
            self._tree_mask_depths,
        )

    def _tree_verify_layer_names(self) -> set[str]:
        """Layer names whose group runs the tree verify block.

        These are the target model's FlexAttention full-attention layers
        (the layers the selector forced to Flex under
        ``tree_attention_backend == "flex"``). A Flex metadata from any other
        group (a Flex drafter or a prefill/encoder group) shares no logical
        slot space with the tree block and must never receive the tree mask.
        """
        from vllm.v1.attention.backends.flex_attention import (
            FlexAttentionBackend,
        )

        flex_name = FlexAttentionBackend.get_name()
        names: set[str] = set()
        for groups in self.attn_groups:
            for group in groups:
                if group.backend.get_name() == flex_name:
                    names.update(group.layer_names)
        return names

    def _attach_tree_flex_mask(self, attn_metadata: dict[str, Any] | None) -> None:
        """Attach the staged tree mask to the Flex verify metadata."""
        pending = self._pending_tree_flex_mask
        self._pending_tree_flex_mask = None
        if pending is None or attn_metadata is None:
            return
        from vllm.v1.attention.backends.flex_attention import (
            FlexAttentionMetadata,
        )
        from vllm.v1.worker.gpu.spec_decode.tree.attention import (
            attach_tree_flex_mask,
        )

        num_reqs, c_per_req, words, b, window_map, depths = pending
        # Only the target verify group(s) (see _tree_verify_layer_names) carry
        # the tree block; a second Flex group's metadata must stay untouched.
        target_layers = self._tree_verify_layer_names()
        attached = False
        seen_metadata: set[int] = set()
        for layer_name, metadata in attn_metadata.items():
            if layer_name not in target_layers or not isinstance(
                metadata, FlexAttentionMetadata
            ):
                continue
            if id(metadata) in seen_metadata:
                continue
            seen_metadata.add(id(metadata))
            window = window_map.get(layer_name)
            mask_mod, hint = self._tree_flex_mask_mod(
                b, window, c_per_req, words, depths, metadata
            )
            attach_tree_flex_mask(
                metadata,
                num_reqs,
                c_per_req,
                words,
                b,
                window=window,
                depths=depths,
                mask_mod=mask_mod,
                hint=hint,
            )
            attached = True
        if not attached:
            raise ValueError(
                "tree_attention_backend='flex' requires running the tree verify "
                "verify forward on the FlexAttention backend, but no "
                "FlexAttentionMetadata was produced. Select FlexAttention "
                "for the target (or set tree_attention_backend='fa4')."
            )

    def _tree_flex_mask_mod(
        self,
        b: int,
        window: int | None,
        c_per_req: torch.Tensor,
        words: torch.Tensor,
        depths: torch.Tensor,
        metadata: "FlexAttentionMetadata",
    ) -> "tuple[Callable, BlockSparsityHint]":
        """Cached tree flex ``mask_mod`` for one (budget, window) pair.

        The mask mod closes over the persistent mask pools and the metadata's
        persistent doc_ids, whose addresses stay fixed across steps (only the
        contents change, via ``fill_tree_mask_inputs``). torch compile guards
        on the captured tensors' identity and shape, so a per-step closure
        over fresh tensors forces a recompile every step; caching the closure
        per (budget, window) keeps both stable.
        """
        key = (b, window, id(metadata.persistent_doc_ids))
        cached = self._tree_flex_masks.get(key)
        if cached is not None:
            return cached
        from vllm.v1.worker.gpu.spec_decode.tree.attention import (
            build_flex_tree_mask,
        )

        mask_mod, hint = build_flex_tree_mask(
            self.max_num_reqs,
            c_per_req,
            words,
            b,
            metadata.persistent_doc_ids,
            window=window,
            depths=depths,
        )
        self._tree_flex_masks[key] = (mask_mod, hint)
        return mask_mod, hint

    def _ensure_tree_mask_buffers(self, width: int) -> None:
        """Allocate the persistent FA4 tree-mask aux pools (once).

        ``width`` is the target attention mask arena width (``max_tree_budget``).
        The buffers stay fixed-address across steps so the captured tree-verify
        graph can read their refreshed contents at replay. The node-depth pool
        lazily backs the windowed FA4 mask's positional-window aux; it is still
        allocated for every run so the aux-array addresses a captured windowed
        graph bakes stay stable.
        """
        if self._tree_mask_words is not None:
            return
        self._tree_mask_words = torch.zeros(
            self.max_num_reqs, width, dtype=torch.long, device=self.device
        )
        self._tree_mask_c = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._tree_mask_depths = torch.zeros(
            self.max_num_reqs, width, dtype=torch.int32, device=self.device
        )

    def _store_trees(self, input_batch: InputBatch, tree_packed: torch.Tensor) -> None:
        """Keep this step's drafted trees on device, per request state."""
        if self._tree_store is None:
            self._tree_store = torch.zeros(
                self.max_num_reqs,
                tree_packed.shape[1],
                dtype=tree_packed.dtype,
                device=self.device,
            )
        self._tree_store[input_batch.idx_mapping] = tree_packed
        self._tree_valid[input_batch.idx_mapping_np] = True
        if self._tree_width_ctl is not None and not getattr(
            self, "_kernel_warmup", False
        ):
            selector = self.speculator.tree_selector  # type: ignore[union-attr]
            self._tree_width_ctl.record_trees(
                input_batch.idx_mapping,
                input_batch.idx_mapping_np,
                selector.logp[: input_batch.num_reqs],
                selector.depths[: input_batch.num_reqs],
            )

    def _load_trees(
        self,
        req_ids: list[str],
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        num_draft_tokens_per_req: np.ndarray,
    ) -> "TreeBatch | None":
        """Gather the scheduled requests' trees from the device store.

        A request's tree width is its scheduled draft count (the scheduler may
        trim drafts; arena order is prefix-closed, so the first ``n`` nodes are
        a valid tree).
        """
        scheduled = num_draft_tokens_per_req > 0
        if not scheduled.any():
            return None
        if not getattr(self, "_kernel_warmup", False):
            missing = scheduled & ~self._tree_valid[idx_mapping_np]
            if missing.any():
                raise RuntimeError(
                    "tree decode batch scheduled draft tokens for requests "
                    f"{[r for r, m in zip(req_ids, missing) if m]} that have no "
                    "drafted tree; refusing to verify drafts without a tree."
                )
        assert self._tree_store is not None or getattr(self, "_kernel_warmup", False)
        if self._tree_store is None:
            return None
        return TreeBatch.from_store(
            self._tree_store, idx_mapping, num_draft_tokens_per_req
        )

    def _stage_tree_fa4_mask(
        self,
        use_trees: bool,
        trees: "list[TreeDraft | None] | None",
        num_reqs: int,
        idx_mapping: torch.Tensor,
        tree_batch: "TreeBatch | None" = None,
    ) -> None:
        """Stage the fa4-tree per-request mask inputs, or clear them.

        Only active on tree batches with ``tree_attention_backend ==
        "fa4"`` (the default); attaches the FA4 CuTE-DSL mask ``mask_mod`` in
        ``execute_model``. Writes into the persistent aux pools so the values
        are visible to the captured tree graph at replay. For every other
        batch the pending field is cleared so no stale mask leaks into a later
        step.
        """
        spec = self.speculative_config
        self._pending_tree_fa4_mask = None
        if not (
            use_trees and spec is not None and spec.tree_attention_backend == "fa4"
        ):
            return
        from vllm.v1.worker.gpu.spec_decode.tree.attention import (
            fill_tree_mask_inputs,
            fill_tree_mask_inputs_batched,
        )

        width = spec.max_tree_budget
        self._ensure_tree_mask_buffers(width)
        assert self._tree_mask_words is not None
        assert self._tree_mask_c is not None
        assert self._tree_mask_depths is not None
        if tree_batch is not None:
            fill_tree_mask_inputs_batched(
                self._tree_mask_words,
                self._tree_mask_c,
                self._tree_mask_depths,
                tree_batch,
                self.req_states.num_computed_tokens.gpu,
                idx_mapping,
            )
        else:
            fill_tree_mask_inputs(
                self._tree_mask_words,
                self._tree_mask_c,
                trees,
                num_reqs,
                width,
                self.req_states.num_computed_tokens.gpu[idx_mapping],
                depths_out=self._tree_mask_depths,
            )
        # The whole persistent pool is handed to build_fa4_tree_mask (its
        # asserts accept >= num_reqs rows); only rows < num_reqs hold live
        # data. The same pool addresses are baked into the captured graph.
        # Depths are always staged (even for a window-less target the windowed
        # mask simply ignores them) so a captured descriptor's aux signature is
        # stable across replays.
        self._pending_tree_fa4_mask = (
            num_reqs,
            self._tree_mask_c,
            self._tree_mask_words,
            spec.max_tree_budget,
            self._tree_window(self._fa4_tree_verify_layer_names()),
            self._tree_mask_depths,
        )

    def _tree_window(self, target_layers: set[str]) -> dict[str, int | None]:
        """Per-layer sliding window for the tree-verify layers.

        Maps each tree-verify layer name to its KV cache group's sliding window
        (``kv_cache_spec.sliding_window``), the same source the FA4 impl would
        otherwise apply as ``window_size``, so the tree mask's positional
        window term matches the non-spec windowed target exactly. Layers with
        no KV cache group (or none listed) map to ``None`` (no window). The
        tree mask is attached per metadata, and a single KV cache group holds
        one merged window (``FullAttentionSpec.merge`` rejects mixed sizes), so
        each layer's window is well-defined; the runner's attach builds the
        mask per distinct window among the tree layers.
        """
        kv_cache_config = getattr(self, "kv_cache_config", None)
        groups = (
            list(kv_cache_config.kv_cache_groups) if kv_cache_config is not None else []
        )
        windows: dict[str, int | None] = {}
        for layer in sorted(target_layers):
            window = None
            for group in groups:
                layer_names = getattr(group, "layer_names", None) or []
                if layer in layer_names:
                    spec = getattr(group, "kv_cache_spec", None)
                    window = getattr(spec, "sliding_window", None) if spec else None
                    break
            windows[layer] = window
        return windows

    def _fa4_tree_verify_layer_names(self) -> set[str]:
        """Layer names whose group runs the tree verify block on FA4.

        These are the target model's FlashAttention full-attention layers (the
        tree verify vehicle under ``tree_attention_backend == "fa4"``). A
        metadata from any other group (a drafter or a prefill/encoder group,
        running in its own speculator) shares no logical slot space with the
        tree block and must never receive the tree mask.
        """
        from vllm.v1.attention.backends.flash_attn import (
            FlashAttentionBackend,
        )

        flash_name = FlashAttentionBackend.get_name()
        names: set[str] = set()
        for groups in self.attn_groups:
            for group in groups:
                if group.backend.get_name() == flash_name:
                    names.update(group.layer_names)
        return names

    def _has_masked_tree_groups(self) -> bool:
        """Whether an attention group runs on a backend the runner masks for
        tree verification (FlashAttention / FlexAttention)."""
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
        from vllm.v1.attention.backends.flex_attention import FlexAttentionBackend

        masked = {FlashAttentionBackend.get_name(), FlexAttentionBackend.get_name()}
        return any(
            group.backend.get_name() in masked
            for groups in self.attn_groups
            for group in groups
        )

    def _fa4_tree_page_sizes(self, target_layers: set[str]) -> bool:
        """Whether a KV cache group backs at least one tree-verify layer.

        The FA4 paged ``mask_mod``'s ``kv_idx`` is the absolute logical
        block-slot (fork fix threads the page table into ``compute_fastdiv_
        mods``, mirroring sm100; see task 14 fix report), which requires the
        tree group's page size to be determinable at attach.
        """
        if getattr(self, "kv_cache_config", None) is None:
            return False
        for group in self.kv_cache_config.kv_cache_groups:
            layer_names = getattr(group, "layer_names", None)
            if layer_names and any(layer in target_layers for layer in layer_names):
                return True
        return False

    def _attach_tree_fa4_mask(self, attn_metadata: dict[str, Any] | None) -> None:
        """Attach the staged fa4 tree mask to the FA4 verify metadata."""
        pending = self._pending_tree_fa4_mask
        self._pending_tree_fa4_mask = None
        if pending is None:
            return
        num_reqs, c_per_req, words, b, window_layer, depths = pending
        self._attach_fa4_tree_mask_impl(
            attn_metadata, num_reqs, c_per_req, words, b, window_layer, depths
        )

    def _attach_fa4_tree_mask_impl(
        self,
        attn_metadata: dict[str, Any] | None,
        num_reqs: int,
        c_per_req: torch.Tensor,
        words: torch.Tensor,
        b: int,
        window_layer: dict[str, int | None] | None = None,
        depths: torch.Tensor | None = None,
    ) -> None:
        """Attach the FA4 tree ``mask_mod`` + aux to the target verify layers.

        Shared by the per-step path (fresh metadata over ''_pending_tree_fa4__
        mask'') and by CUDA-graph capture (the captured metadata over the
        persistent aux pools), so both bake the same mask semantics.

        The mask is built per distinct sliding window among the target layers:
        a windowed layer gets the positional-window-composed mask (see
        ``build_fa4_tree_mask``) and a window-less layer the plain tree mask,
        so the tree verify no longer widens windowed layers to full context.
        """
        if attn_metadata is None:
            # A staged tree mask must never silently vanish: no attention
            # metadata produced on a fa4-tree batch is a hard failure.
            raise RuntimeError(
                "a staged fa4 tree mask was dropped because no attention "
                "metadata was produced this step; refusing to run the verify "
                "forward without the tree mask."
            )
        from vllm.v1.attention.backends.flash_attn import (
            FlashAttentionMetadata,
        )
        from vllm.v1.worker.gpu.spec_decode.tree.attention import (
            build_fa4_tree_mask,
        )

        # Only the target verify group(s) (see _fa4_tree_verify_layer_names)
        # carry the tree block; a second FA group's metadata stays untouched.
        target_layers = self._fa4_tree_verify_layer_names()
        if not target_layers and not self._has_masked_tree_groups():
            # No FlashAttention / FlexAttention layer: every group verifies
            # trees through its own metadata (_check_tree_attention_support).
            return
        if target_layers and not self._fa4_tree_page_sizes(target_layers):
            # The FA4 paged mask_mod's kv_idx is the absolute logical
            # block-slot only when its page size is known (the fastdiv divisor
            # is page_size * pages_per_seq, see the task 14 fix). Never attach
            # with an undeterminable page size.
            raise RuntimeError(
                "cannot determine the KV page size for the tree-verify "
                "FA4 mask; refusing to attach without it. Ensure the tree verify "
                "target's FlashAttention KV cache group is present in "
                "kv_cache_config (or set tree_attention_backend='flex')."
            )
        if window_layer is None:
            window_layer = {layer: None for layer in target_layers}
        if depths is None:
            depths = getattr(self, "_tree_mask_depths", None)

        masks: dict[int | None, tuple[Any, list[torch.Tensor]]] = {}

        def mask_for(window: int | None):
            if window not in masks:
                masks[window] = build_fa4_tree_mask(
                    num_reqs, c_per_req, words, b, window=window, depths=depths
                )
            return masks[window]

        attached = False
        seen_metadata: set[int] = set()
        for layer_name, metadata in attn_metadata.items():
            if layer_name not in target_layers or not isinstance(
                metadata, FlashAttentionMetadata
            ):
                continue
            if id(metadata) in seen_metadata:
                continue
            seen_metadata.add(id(metadata))
            if metadata.tree_mask is not None:
                # FA2/FA3: the builder already split the verify.
                attached = True
                continue
            mask_mod, aux = mask_for(window_layer.get(layer_name))
            metadata.tree_mask_mod = mask_mod
            metadata.tree_aux_tensors = aux
            attached = True
        if not attached:
            raise ValueError(
                "tree_attention_backend='fa4' requires running the tree verify "
                "verify forward on the FlashAttention-4 backend, but no "
                "FlashAttentionMetadata carrying FA4 was produced. Select "
                "FlashAttention for the target (or set "
                "tree_attention_backend='flex')."
            )

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        if self.pcp_manager is not None:
            return self.pcp_manager.prepare_attn(input_batch)

        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping, num_reqs_padded=input_batch.num_reqs_after_padding
        )
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        # tree batches map slots through slot_positions (arena-decoupled
        # from RoPE positions); otherwise slots follow the positions directly.
        positions = (
            input_batch.slot_positions
            if input_batch.slot_positions is not None
            else input_batch.positions
        )
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def prepare_dummy_attn(
        self, input_batch: InputBatch, valid_state_slots: bool = False
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        block_table_provider = self.pcp_manager or self.block_tables
        block_tables = block_table_provider.get_dummy_block_tables(input_batch.num_reqs)
        if valid_state_slots:
            state_slots = torch.arange(
                1, input_batch.num_reqs + 1, dtype=torch.int32, device=self.device
            )
            for block_table in block_tables:
                block_table[:, 0].copy_(state_slots)
        slot_mappings = block_table_provider.get_dummy_slot_mappings(
            input_batch.num_tokens
        )
        return block_tables, slot_mappings

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        shard_metadata = None
        global_input_batch = input_batch
        if self.batch_sharder is not None:
            # Shard the inputs along the batch dimension to sample in parallel
            # across TP ranks.
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            # The hidden states must be gathered in rank-owner-sorted order
            # before computing the partial-vocab logits, so that the all-to-all
            # produces full-vocab logits for just the locally-owned requests.
            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_logits(local_logits, shard_metadata)
            logits = logits[:, : self.vocab_size]
        else:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
            logits = self.model.compute_logits(sample_hidden_states)

        invalid_drafts = None
        # A diffusion prefill has no logit rows even when a bitmask row
        # arrived for it.
        if grammar_output is not None and logits.shape[0] > 0:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )
            invalid_drafts = grammar_invalid_drafts(
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.num_acceptable_drafts,
            )

        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            # This rank owns no requests this step. It contributes an
            # all-padding block to the gather below.
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        elif input_batch.trees is not None:
            # Traversal verification of the drafted tree. The tree was
            # stashed on the batch by the worker's draft-token handler (read
            # fresh from the speculator's graph-replayed builder buffers); the
            # verifier reads only the target logits rows, never any drafter
            # probability buffer.
            assert self.speculative_config is not None
            assert self.speculative_config.use_tree()
            assert self.tree_verifier is not None
            sampler_output = self._tree_verify(logits, input_batch)
        else:
            # Rejection sampling for spec decoding. A tree batch must always
            # carry its tree: drafts without a stashed tree would reject
            # against meaningless draft_logits (tree verification never writes them).
            assert self.speculative_config is not None
            _tree_ensure_staged(
                use_tree=self.speculative_config.use_tree(),
                num_draft_tokens=input_batch.num_draft_tokens,
                trees_staged=input_batch.trees is not None,
                in_kernel_warmup=getattr(self, "_kernel_warmup", False),
            )
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
                invalid_drafts,
            )

        if shard_metadata is not None:
            # Gather the sharded sampler outputs from the TP ranks into a single
            # sampler output.
            assert self.sampler is not None
            sampler_output = gather_sampler_output(
                sampler_output,
                shard_metadata,
                device=self.device,
                global_batch=global_input_batch,
                local_batch=input_batch,
                gather_num_nans=self.sampler.compute_nans,
                logprobs_dims=self.sampler.get_logprobs_dims(
                    global_input_batch.idx_mapping_np,
                    # Rejection sampler does not return logprob token ids.
                    include_token_ids=(
                        global_input_batch.num_draft_tokens == 0
                        or self.rejection_sampler is None
                    ),
                ),
            )

        assert sampler_output is not None
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def _tree_chain_width(self) -> int:
        """Real accepted-chain width: ``min(nodes_max, max_tree_depth)``.

        An accepted chain follows tree depth, so it can never be longer than
        the tree depth cap, and never wider than the node budget itself (a
        degraded budget below the depth is a chain of that many nodes). This
        sizes the compaction plan rows (and the verifier's round count) instead
        of the 64-node ceiling: the plan columns beyond it are always masked
        out in the kernels.
        """
        spec = getattr(self, "speculative_config", None)
        if spec is None:
            # Wiring unit tests drive the compactor through a bare namespace.
            verifier = getattr(self, "tree_verifier", None)
            if verifier is not None:
                return verifier.accepted_arenas.shape[1] - 1
            return 1
        nodes_max = BudgetPolicy.from_config(spec).resolve_nodes_max()
        return min(nodes_max, spec.max_tree_depth)

    def _reserve_tree_compaction(self) -> None:
        """Reserve the tree compaction buffers inside the memory-profiling pass.

        ``TreeKVCompaction`` holds a persistent plan + scratch whose size is
        bounded only by the tree budget and ``max_num_reqs``; created lazily on
        the first accepted step it would OOM a high-utilization deployment
        (memory profiling never saw it). This allocates exactly
        :meth:`TreeKVCompaction.reserved_bytes` right inside ``profile_run``
        (which runs inside ``memory_profiling``), so the reservation becomes
        part of the profiled non-KV memory and the KV cache is shrunk
        accordingly. The real compactor reuses this storage (see
        ``_init_tree_compaction``), so no post-profile allocation ever happens.
        Sizing comes from the KV cache group specs (no KV tensors exist yet),
        mirrored exactly by :meth:`TreeKVCompaction.__init__`'s view-derived
        layout.
        """
        if self._tree_compaction_storage is not None:
            return
        spec = self.speculative_config
        if spec is None or not spec.use_tree():
            return
        from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

        kv_cache_groups = get_kv_cache_groups(
            self.vllm_config, self.get_kv_cache_spec()
        )
        nodes_max = BudgetPolicy.from_config(spec).resolve_nodes_max()
        layer_segments, scratch_ratios, _ = self._tree_compaction_layout()
        nbytes = TreeKVCompaction.reserved_bytes(
            max_num_reqs=self.max_num_reqs,
            nodes_max=nodes_max,
            chain_w=self._tree_chain_width(),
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

    def _init_tree_compaction(self) -> None:
        """Build the accepted-KV compactor once the real KV caches exist.

        Runs at the end of ``initialize_kv_cache`` (the real KV cache, not the
        minimal profiling one), carving the persistent buffers out of the
        profiling-phase reservation (``_tree_compaction_storage``) so the
        compactor's GPU footprint is exactly the reserved bytes and serving
        start performs no post-profile allocation.
        """
        storage = self._tree_compaction_storage
        spec = self.speculative_config
        assert spec is not None and spec.use_tree()
        assert self._kv_cache_views_by_name is not None
        if storage is None:
            raise RuntimeError(
                "tree compaction has no profiling-phase reservation: the "
                "memory-profiling pass must run before the KV cache is built"
            )
        layer_segments, scratch_ratios, max_nodes = self._tree_compaction_layout()
        self._tree_compaction = TreeKVCompaction(
            self.max_num_reqs,
            self._tree_chain_width(),
            self._kv_cache_views_by_name,
            self.kv_cache_config.kv_cache_groups,
            self.device,
            storage=storage,
            arena_span=BudgetPolicy.from_config(spec).resolve_nodes_max(),
            layer_segments=layer_segments,
            scratch_ratios=scratch_ratios,
            max_nodes=max_nodes,
        )

    def _tree_compaction_layout(
        self,
    ) -> tuple[dict[str, tuple[int, ...]], tuple[int, ...], int]:
        """What the tree KV compactor needs beyond the cache views: layers'
        slot layouts that are not one contiguous run (derived from the KV
        cache dtype, not the model), the compression ratios whose in-tree
        entries trees keep in scratch, and the node budget the scratch is
        based on."""
        layer_segments: dict[str, tuple[int, ...]] = {}
        forward_context = self.compilation_config.static_forward_context
        for name, layer in forward_context.items():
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
        return layer_segments, spec.tree_scratch_ratios, spec.num_draft_rows_per_req

    def _compact_tree_accepted_kv(self, input_batch: InputBatch) -> None:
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
        if verifier is None or getattr(self, "_kv_cache_views_by_name", None) is None:
            return
        # No host gate: the aggregate ``(num_sampled > 1).any().item()`` check
        # that used to guard this step was a device->host round-trip on the
        # per-step path. The compactor is device-side and fully masked, so a
        # step with no accepted chain is an exact no-op (its plan kernel sets
        # every enter/stale flag 0 and the gather/scatter kernels write
        # nothing), keeping the semantics identical without reading any scalar
        # back to the host.
        num_sampled = verifier.num_sampled[: input_batch.num_reqs]
        trees = input_batch.trees
        if not trees:
            return
        compaction = getattr(self, "_tree_compaction", None)
        if compaction is None:
            # Defensive only: the real compactor is built inside
            # ``initialize_kv_cache`` from the profiling-phase reservation. If
            # a code path reached compaction without it, that is the exact OOM
            # the reservation prevents.
            compaction = TreeKVCompaction(
                max(
                    getattr(self, "max_num_reqs", input_batch.num_reqs),
                    input_batch.num_reqs,
                ),
                self._tree_chain_width(),
                self._kv_cache_views_by_name,
                self.kv_cache_config.kv_cache_groups,
                self.device,
                storage=getattr(self, "_tree_compaction_storage", None),
                arena_span=verifier.accepted_arenas.shape[1] - 1,
            )
            self._tree_compaction = compaction
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
        )
        compaction.compact(
            num_sampled,
            verifier.accepted_arenas,
            trees,
            self.req_states.num_computed_tokens.gpu,
            block_tables,
            input_batch.num_reqs,
            tree_batch=input_batch.tree_batch,
            idx_mapping=input_batch.idx_mapping,
        )

    def _tree_verify(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
    ) -> SamplerOutput:
        """Traversal verification of a drafted tree.

        Runs the same per-request logits pipeline ordinary decoding uses
        (logits processors, min_p, temperature, top-k/top-p) on the verify
        block, then gathers each request's processed rows (row 0 = anchor, row
        ``1 + arena`` = node ``arena``) into ``[num_reqs, 1 + B, vocab]`` and
        runs the TreeVerifier, which softmaxes and draws one token per depth.
        Emits the rejection-sampler output contract unchanged (``sampled [R,
        1 + B]`` / ``num_sampled [R]``) so ``get_num_sampled_and_rejected``
        and ``postprocess_sampled`` consume it as-is. Requests without a
        scheduled tree this step (first decode, joined mid-step) verify as an
        empty tree: a plain single-token draw from their anchor row — never
        dropped, and never crashes the worker.
        """
        trees = input_batch.trees
        assert trees is not None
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
        b_vals = [t.token_ids.shape[0] if t is not None else 0 for t in trees]
        b_max = max(b_vals)

        # Tree-correct accepted-chain context for the additive logits
        # processors: each verify row carries its own accepted-prefix chain
        # (ancestors + itself in depth order) so repetition/bad-words/budget
        # and custom processors never count arena-order siblings. Skipped when
        # no request needs logits processing (apply_sampling_params then
        # returns the logits untouched).
        chain_prefix_len = chain_prefix = None
        needs_processing = getattr(self.sampler, "needs_logits_processing", None)
        if needs_processing is None or np.any(
            needs_processing[input_batch.idx_mapping_np]
        ):
            chain_prefix_len, chain_prefix = _tree_chain_context(
                trees,
                cu,
                b_max,
                self.device,
                tree_batch=input_batch.tree_batch,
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
        tree_batch = input_batch.tree_batch
        uniform_b = tree_batch.uniform_width if tree_batch is not None else None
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
        if tree_batch is not None:
            token_ids = tree_batch.token_ids
            parents = tree_batch.parents
            num_nodes = tree_batch.num_nodes
            cap = self._tree_accept_depth_cap(input_batch)
            if cap is not None:
                # Nodes past a request's cap hold no token, so the walk stops
                # before them.
                token_ids = torch.where(tree_batch.depths > cap[:, None], -1, token_ids)
                # The walk reads both with one row stride (contiguous() keeps
                # a single packed row's stride).
                parents = torch.empty_like(token_ids).copy_(parents)
        else:
            token_ids = torch.zeros(
                num_reqs, b_max, dtype=torch.long, device=self.device
            )
            parents = torch.full(
                (num_reqs, b_max), -2, dtype=torch.long, device=self.device
            )
            num_nodes = torch.zeros(num_reqs, dtype=torch.long, device=self.device)
            for r, (tree, b) in enumerate(zip(trees, b_vals)):
                if tree is None:
                    continue
                token_ids[r, :b] = tree.token_ids
                parents[r, :b] = tree.parents
                # Delimit by the LIVE node count, not the buffer width: padding
                # columns [num_nodes, b) must never be matched.
                live = getattr(tree, "num_nodes", None)
                num_nodes[r] = live.clamp(min=0, max=b) if live is not None else b
        sampled, num_sampled = self.tree_verifier.walk(
            row_tokens, token_ids, parents, num_nodes
        )
        if (
            self._tree_width_ctl is not None
            and tree_batch is not None
            and not getattr(self, "_kernel_warmup", False)
        ):
            self._tree_width_ctl.observe(
                input_batch.idx_mapping,
                num_nodes,
                self.tree_verifier.accepted_arenas[:num_reqs],
            )
        return self._tree_finish_verify(
            logits, processed, input_batch, sampled, num_sampled, cu
        )

    def _tree_accept_depth_cap(self, input_batch: InputBatch) -> torch.Tensor | None:
        """Deepest depth each tree request may accept this step, for targets
        with chunk-compressed KV (``tree_accept_depth_cap``); None otherwise."""
        spec = self.speculative_config
        if spec is None or not spec.tree_compress_ratios:
            return None
        return tree_accept_depth_cap(
            self.req_states.num_computed_tokens.gpu[input_batch.idx_mapping],
            spec.tree_compress_ratios,
            spec.tree_scratch_ratios,
            spec.num_draft_rows_per_req,
            self.max_model_len,
        )

    def _tree_finish_verify(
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
            logprobs_tensors = _tree_logprobs(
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
        self._compact_tree_accepted_kv(input_batch)
        if self._tree_recurrent is not None:
            # Stateful mixers left tree requests' state untouched in the
            # forward; advance it over each committed path now.
            assert self._tree_ctx is not None and self.tree_verifier is not None
            commit = self._tree_ctx.build_commit(
                self.tree_verifier.accepted_arenas,
                input_batch.query_start_loc,
                input_batch.positions,
            )
            self._tree_recurrent.commit(
                commit,
                self._tree_step_attn_metadata,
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

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,  # May include -1 for masked entries
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        # Update the number of computed tokens.
        output_bin_counts = None
        if self.is_last_pp_rank:
            assert self.sampler is not None
            output_bin_counts = self.sampler.penalties_state.output_bin_counts
        post_update(
            idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
        )

        self.model_state.postprocess_state(
            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu
        )

    def _merge_ec_connector_no_forward(
        self, scheduler_output: SchedulerOutput, output: ModelRunnerOutput
    ) -> ModelRunnerOutput:
        """Let the EC connector send/recv on a step with no work to run."""
        return ModelRunnerOutput.with_ec_conn_output(
            output,
            self.ec_connector.no_forward(scheduler_output).ec_connector_output,
        )

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if not dummy_run:
            # Update the request states.
            self.update_pp_decode_requests()
            self.finish_requests(scheduler_output)
            self.free_states(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            self.block_tables.apply_staged_writes()
            if self.aux_output_connector is not None:
                # Register this step before the GPU forward.
                self.aux_output_connector.begin_step(
                    scheduler_output.aux_output_connector_metadata
                )
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )

        if not dummy_run:
            scheduler_output = self._tree_trim_verify_width(scheduler_output)

        # Get batch descriptor and sync across DP ranks.
        num_reqs = len(scheduler_output.num_scheduled_tokens)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len: int | None = max(scheduler_output.num_scheduled_tokens.values())
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(
            scheduler_output, dummy_run
        )
        if batch_req_state is not None:
            num_toks = batch_req_state.num_tokens
            if batch_req_state.has_prefill:
                # Varlen decode graphs replay decodes only, and their bound
                # alone would admit a short prefill.
                max_query_len = None
            if self.pcp_manager is not None:
                num_toks = self.pcp_manager.get_num_tokens_for_dispatch(
                    batch_req_state.num_scheduled_tokens,
                    batch_req_state.is_prefilling_np,
                )

        num_active_loras = 0
        if self.lora_config:
            req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            num_active_loras = get_num_active_loras_for_dispatch(
                self.lora_config, self.lora_state, req_ids, dummy_run
            )

        skip_compiled = False
        if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
            # Encoder-decoder models such as Whisper should run eager/non-compiled
            # when encoder inputs are scheduled, because this step updates
            # cross-attention cache with dynamic encoder outputs.
            skip_compiled = True

        # tree runs its tree-verify decode on the FULL uniform 1+B graph only;
        # a non-uniform (mixed/prefill) batch must run eager rather than
        # dispatch to a PIECEWISE graph, whose query layout is not the verify
        # block the tree mask is defined for.
        force_eager = self._tree_force_eager(uniform_tok_count)

        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled or force_eager,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count in self._decode_query_lens,
        )

        if batch_desc.num_tokens == 0:
            # All DP ranks have zero tokens to run.
            empty_output = self.kv_connector.no_forward(scheduler_output)
            return self._merge_ec_connector_no_forward(scheduler_output, empty_output)

        cudagraph_stats = None
        if not dummy_run:
            # Common case.
            # Prepare all the inputs and copy to the input buffers.
            if self.observability_config.cudagraph_metrics:
                cudagraph_stats = make_cudagraph_stats(batch_desc, num_toks)
            assert batch_req_state is not None
            input_batch = self.prepare_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            # Mamba "align" pre-copy: migrate recurrent state across block
            # boundaries before the forward. Runs only on real batches, and
            # before model_state.prepare_attn gathers num_accepted_tokens so the
            # boundary reset is visible to the attention metadata.
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )

            if self.lora_config:
                # Activate LoRA adapters.
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                )
                self._set_active_loras(*lora_inputs)
        else:
            # No actual tokens to run. A dummy run for DP or memory profiling.
            dummy_num_reqs = batch_desc.num_reqs or num_reqs
            input_batch = InputBatch.make_dummy(
                dummy_num_reqs,
                batch_desc.num_tokens,
                self.input_buffers,
                max_query_len=batch_desc.max_query_len,
                # Profiling and warmup must route the dummy tokens to experts
                # so MoE memory is measured and MoE kernels are exercised.
                is_padding=not is_profile,
            )
            if randomize_inputs:
                # All-zero input_ids route every token to the same experts.
                input_batch.input_ids.random_(0, self.vocab_size)
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.prepare_inputs_for_capture_or_profile(
                    input_batch
                )
            if skip_attn_for_dummy_run:
                assert batch_desc.cg_mode != CUDAGraphMode.FULL, (
                    "Attention metadata must be prepared for dummy runs when using "
                    "FULL cudagraph mode."
                )
                block_tables, slot_mappings = None, None
            else:
                block_tables, slot_mappings = self.prepare_dummy_attn(
                    input_batch, valid_dummy_state_slots
                )
                if context_len:
                    set_dummy_context(
                        input_batch,
                        self.block_tables,
                        context_len,
                        self.kv_cache_config.num_blocks,
                        self.max_model_len,
                        input_block_tables=block_tables,
                    )

        if self.dcp_size > 1 and not (dummy_run and skip_attn_for_dummy_run):
            input_buffers = self.input_buffers
            if self.pcp_manager is not None:
                input_buffers = self.pcp_manager.input_buffers
            input_batch.dcp_local_seq_lens = prepare_dcp_local_seq_lens(
                input_buffers.dcp_local_seq_lens,
                input_batch.seq_lens,
                input_batch.num_reqs,
                self.dcp_size,
                self.dcp_rank,
                self.cp_interleave,
                num_reqs_padded=input_batch.num_reqs_after_padding,
            )

        attn_metadata = None
        slot_mappings_by_layer = None
        ubatch_state: UBatchState | None = None
        if batch_desc.num_ubatches > 1:
            assert self.ubatch_runner is not None
            assert block_tables is not None and slot_mappings is not None
            ubatch_state = self.ubatch_runner.prepare(
                input_batch,
                block_tables,
                slot_mappings,
                cg_mode=batch_desc.cg_mode,
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
        elif not (dummy_run and skip_attn_for_dummy_run):
            assert slot_mappings is not None
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            assert block_tables is not None
            attn_groups = self.attn_groups
            if dummy_run and is_profile and not valid_dummy_state_slots:
                # Mamba layers take a cheap warmup path with no metadata;
                # attention metadata is still built so those kernels tune.
                # valid_dummy_state_slots runs the real Mamba kernels on distinct
                # state slots; the caller must restore that state afterwards.
                attn_groups = [
                    [g for g in groups if not isinstance(g.kv_cache_spec, MambaSpec)]
                    for groups in attn_groups
                ]
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                self.kv_cache_config,
                # FULL replay reads capture-time metadata buffers. Re-stage them
                # from the zeroed dummy block tables instead of retaining state
                # indices from the previous real batch.
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )

        self._attach_tree_flex_mask(attn_metadata)
        self._attach_tree_fa4_mask(attn_metadata)

        input_ids = input_batch.input_ids
        inputs_embeds = None
        ec_connector_output = None
        if self.uses_inputs_embeds and self.is_first_pp_rank:
            # Prepare inputs_embeds (MM encoder outputs and/or prompt_embeds
            # overlay). Only first PP rank prepares them.
            if dummy_run:
                # Obtain embeddings of correct shape for compiled model.
                inputs_embeds = self.model_state.dummy_inputs_embeds(
                    input_batch.num_tokens_after_padding
                )
            else:
                scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
                if self.supports_mm_inputs and self.lora_config is not None:
                    set_active_mm_loras(
                        model=self.model,
                        lora_manager=self.lora_manager,
                        encoder_cache=self.encoder_cache,
                        req_id_to_index=self.req_states.req_id_to_index,
                        lora_state=self.lora_state,
                        scheduled_encoder_inputs=scheduled_encoder_inputs,
                    )
                with self.ec_connector.maybe_get_output(
                    scheduler_output
                ) as ec_connector_output:
                    inputs_embeds = self.model_state.prepare_inputs_embeds(
                        scheduled_encoder_inputs, input_batch, self.req_states
                    )
            if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
                input_ids = None

        model_inputs = {
            "input_ids": input_ids,
            "positions": input_batch.positions,
            "inputs_embeds": inputs_embeds,
            "intermediate_tensors": None,
            # NOTE: Values returned by `prepare_inputs` will override the default
            # values above.
            **self.model_state.prepare_inputs(input_batch, self.req_states),
        }
        tree_batch = input_batch.tree_batch
        mrope_positions = model_inputs["positions"]
        if tree_batch is not None and mrope_positions is not input_batch.positions:
            # Multi-dimensional (M-RoPE) positions were filled as a chain.
            prepare_tree_mrope_positions(
                mrope_positions,
                input_batch.positions,
                input_batch.query_start_loc,
                tree_batch.widths,
                input_batch.num_reqs,
                tree_batch.token_ids.shape[1],
            )
        if not self.is_first_pp_rank:
            # Update for non-first PP ranks.
            if not requires_raw_input_tokens(self.model):
                model_inputs["input_ids"] = None
            model_inputs["inputs_embeds"] = None

            # Prepare the intermediate tensors.
            assert intermediate_tensors is not None
            assert self.intermediate_tensors is not None
            n = input_batch.num_tokens_after_padding
            new_tensors = {
                k: v[:n]
                if dummy_run
                else v[:n].copy_(intermediate_tensors.tensors[k][:n])
                for k, v in self.intermediate_tensors.tensors.items()
            }
            model_inputs["intermediate_tensors"] = IntermediateTensors(new_tensors)
            del intermediate_tensors

        # Update the EPLB meta.
        ubatch_slices = ubatch_state.slices if ubatch_state is not None else None
        self.eplb.prepare_forward(
            self.model_config, input_batch.num_tokens, ubatch_slices
        )

        self.step_timing.record_batch(
            input_batch, batch_desc.cg_mode == CUDAGraphMode.FULL
        )
        self.step_timing.forward_start()

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            # For piecewise and eager mode, just call model().
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                has_lora=self.lora_config is not None,
                num_active_loras=batch_desc.num_active_loras,
            )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                num_tokens_across_dp=dp_sync_state
                and dp_sync_state.num_tokens_across_dp,
                batch_descriptor=batch_descriptor,
                ubatch_slices=ubatch_slices,
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
                # Published for every forward under tree verification: a
                # batch's draft rows are always tree rows, even in dummy runs.
                tree_verify=self._tree_ctx,
            ):
                self.kv_connector.pre_forward(scheduler_output, input_batch)
                if ubatch_state is not None:
                    assert self.ubatch_runner is not None
                    model_output = self.ubatch_runner.run(
                        self.model, model_inputs, ubatch_state
                    )
                elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    # Run the PIECEWISE graph (compiled PW cudagraph or breakable
                    # cudagraph, chosen inside run_pw_graph). cg_mode is only
                    # PIECEWISE after the cudagraph manager exists.
                    assert self.cudagraph_manager is not None
                    model_output = self.cudagraph_manager.run_pw_graph(
                        self.model, model_inputs
                    )
                else:
                    # Eager (NONE): call the raw model directly.
                    model_output = self.model(**model_inputs)

        self.kv_connector.finish_forward()

        if self.is_last_pp_rank:
            if self.use_aux_hidden_state_outputs:
                assert isinstance(model_output, tuple)
                hidden_states, aux_hidden_states = model_output
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            aux_hidden_states = None
            output_intermediate_tensors = model_output
        finished_req_ids = scheduler_output.finished_req_ids
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            dp_sync_state=dp_sync_state,
            finished_req_ids=finished_req_ids,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=cudagraph_stats,
            num_spec_tokens_to_schedule=scheduler_output.num_spec_tokens_to_schedule,
        )

        if not self.is_last_pp_rank:
            # Non-last PP rank: return IntermediateTensors for sending.
            assert output_intermediate_tensors is not None
            assert self.pp_handler is not None
            output = self.pp_handler.relay_aux_hidden_states(
                model_inputs["intermediate_tensors"], output_intermediate_tensors
            )
            return output
        return None

    @torch.inference_mode()
    @step_eplb_after()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        cudagraph_stats = self.execute_model_state.cudagraph_stats
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        self.execute_model_state = None

        if not self.is_last_pp_rank:
            # Non-last PP rank: hidden_states is None because this rank produced
            # IntermediateTensors instead of final hidden states. Receive the
            # sampled tokens broadcast from the last rank and update local state.
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.global_batch
            assert self.pp_handler is not None
            tree_anchors = None
            if getattr(input_batch, "tree_batch", None) is not None:
                # The verify's anchor positions, before the optimistic update
                # below: this stage compacts its tree KV from them once the
                # last stage's accepted arenas arrive.
                tree_anchors = self.req_states.num_computed_tokens.gpu[
                    input_batch.idx_mapping
                ].clone()
            if tree_anchors is None:
                all_decode_next = self.pp_handler.receive(input_batch)
            else:
                all_decode_next = self.pp_handler.receive(input_batch, tree_anchors)
            # Optimistically update num_computed_tokens for entire batch here.
            # Will be adjusted for rejections if necessary in update_requests.
            self.postprocess_num_computed_tokens(input_batch)
            if not all_decode_next:
                # Might contain non-final prefill chunks, which will be scheduled
                # in the immediate next step (rather than in pp_size steps).
                self.model_state.postprocess_state(input_batch.idx_mapping, 0)

            # Post-step KV connector related operations.
            kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
            # The first PP rank holds the encoder cache, so pass its EC output on.
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        # Last rank: sample tokens
        assert hidden_states is not None
        draft_hidden_states = hidden_states
        # The tree commit locates each stateful layer's state slots here.
        self._tree_step_attn_metadata = attn_metadata
        if self.pcp_manager is not None:
            hidden_states, aux_hidden_states, input_batch = (
                self.pcp_manager.restore_for_sampling(hidden_states, aux_hidden_states)
            )

        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )

        if self.pp_handler is not None:
            # Broadcast to non-last PP ranks (handles spec decode multi-token).
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
                accepted_arenas=(
                    self.tree_verifier.accepted_arenas
                    if self.tree_verifier is not None
                    else None
                ),
            )

        assert self.prompt_logprobs_worker is not None
        prompt_logprobs_dict = self.prompt_logprobs_worker.compute_prompt_logprobs(
            self.model.compute_logits,
            hidden_states,
            input_batch,
            self.req_states.all_token_ids.gpu,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.prompt_len.np,
        )
        prompt_token_id_logprobs_dict = (
            self.prompt_logprobs_worker.compute_prompt_token_id_logprobs(
                self.model.compute_logits,
                hidden_states,
                input_batch,
                self.req_states.prompt_len.np,
            )
        )

        # Prepare the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            # NOTE(woosuk): req_id_to_index is unused in this model runner.
            # Only for compatibility with the existing model runner and scheduler.
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            sampled_token_ids=None,  # type: ignore
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
            cudagraph_stats=cudagraph_stats,
        )
        pending_aux_output = None
        if self.aux_output_connector is not None:
            pending_aux_output = self.aux_output_connector.prepare_output(input_batch)

        # Start async output copy here so that it can overlap with speculator proposal.
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
            check_ep_fault=self.check_ep_fault,
            pending_aux_output=pending_aux_output,
        )

        # Collect KV transfer results now; finalize saves after the drafter runs.
        defer_kv_finalize = self.speculator is not None
        model_runner_output.kv_connector_output = self.kv_connector.post_forward(
            finished_req_ids, defer_finalize=defer_kv_finalize
        )

        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        # The encoder runner exists only on the first PP rank, so later ranks
        # have no cached embeddings to gather.
        if (
            self.speculator is not None
            and self.speculator.supports_mm_inputs
            and self.model_state.supports_mm_inputs
        ):
            # Get cached multimodal embeddings for draft forward.
            # NOTE: This is done here because postprocess updates
            # num_computed_prefill_tokens.
            # The EAGLE/MTP drafter reads one position ahead of the target.
            # TODO(TheEpicDolphin): Gather MM embeddings for all speculative
            # steps during multi-module MTP.
            mm_inputs = self.model_state.gather_mm_embeddings(
                input_batch, draft_lookahead=1
            )

        # Postprocess results and update request states.
        # NOTE: This is intentionally done after creating the AsyncOutput,
        # ensuring that `copy_event` is recorded before calling postprocess.
        # This sequencing may slightly reduce latency as async D2H copy does not
        # need to wait for the postprocess to finish.
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )

        pp_tree_width: int | None = None
        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.observe_verification(
                    input_batch.idx_mapping, num_sampled, num_rejected
                )
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
            if isinstance(self.sampler, GPUWatermarkSampler):
                self.speculator.prepare_watermarking(
                    self.sampler, input_batch.idx_mapping
                )
            if (
                self.use_pp
                and self._tree_width_ctl is not None
                and not input_batch.has_structured_output_reqs
            ):
                # Pipeline parallelism: choose the next verify width as the
                # trees are drafted; it travels with them to every stage.
                pp_tree_width = self._select_tree_width(
                    input_batch.idx_mapping_np,
                    timed=(
                        not input_batch.has_prefill
                        and input_batch.tree_batch is not None
                    ),
                )
            with use_workspace_lane(self._draft_workspace_lane):
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    self.sampler.sampling_states.temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    num_speculative_tokens=num_spec_tokens,
                    dp_sync_state=dp_sync_state,
                    mm_inputs=mm_inputs,
                )
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_confidences(
                    self.speculator.draft_token_confidence_probs, input_batch
                )

        if self.num_speculative_steps > 0:
            # Spec-decode and diffusion LLMs both use draft tokens but the latter does
            # not have a speculator (i.e. self.speculator is None)
            # Tree verify keeps each request's tree on device beside its draft tokens
            # (read by the next step's prepare_inputs). Like the draft tokens,
            # the trees reach the scheduler only when structured output needs
            # them for grammar validation.
            _packed_getter = getattr(self.speculator, "get_latest_tree_packed", None)
            tree_packed = (
                _packed_getter(input_batch.num_reqs)
                if _packed_getter is not None
                else None
            )
            if tree_packed is not None:
                self._store_trees(input_batch, tree_packed)
            self.draft_tokens_handler.set_draft_tokens(
                input_batch,
                self.req_states.draft_tokens[input_batch.idx_mapping],
                tree_packed=(
                    tree_packed if input_batch.has_structured_output_reqs else None
                ),
                # Kernel warmup stages draft trees step after step with no
                # take_draft_token_ids in between (its drafts are discarded),
                # so the pending-stash guard must not fire there.
                allow_pending_overwrite=bool(getattr(self, "_kernel_warmup", False)),
            )
            tree_widths = None
            if self._tree_pp_widths is not None:
                # 0: verify the full width (no width chosen this step).
                tree_widths = np.full(input_batch.num_reqs, pp_tree_width or 0)
                self._tree_pp_widths[input_batch.idx_mapping_np] = tree_widths
            if self.pp_handler is not None:
                self.pp_handler.broadcast_drafts(
                    self.req_states.draft_tokens,
                    input_batch,
                    tree_packed,
                    tree_widths,
                )

        if defer_kv_finalize:
            self.kv_connector.finalize_step()
        model_runner_output.ec_connector_output = ec_connector_output

        return async_output

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.draft_tokens_handler.get_draft_tokens()

    @torch.inference_mode()
    @step_eplb_after()
    def pool(self) -> AsyncPoolingOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        self.execute_model_state = None

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)

        if not self.is_last_pp_rank:
            self.postprocess_num_computed_tokens(input_batch)
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        assert self.pooling_runner is not None
        pooler_output, finished_mask = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )

        # Build the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            kv_connector_output=kv_connector_output,
            ec_connector_output=ec_connector_output,
        )
        async_output = AsyncPoolingOutput(
            model_runner_output=model_runner_output,
            pooler_output=pooler_output,
            finished_mask=finished_mask,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        self.postprocess_num_computed_tokens(input_batch)
        return async_output

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        # Update the number of computed tokens.
        post_update_num_computed_tokens(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            input_batch.query_start_loc,
        )

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        torch.accelerator.synchronize()
        if self.aux_output_connector is not None:
            self.aux_output_connector.close()
        set_offloader(None)
        self.cudagraph_manager = None
        self.fast_prefill = None
        self.pooling_runner = None
        if hasattr(self, "kv_caches"):
            self.kv_caches.clear()
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            del self.kv_cache_config
        if hasattr(self, "model_state") and self.model_state.supports_mm_inputs:
            self.model_state.encoder_runner.clear()
        free_before_shutdown(self.vllm_config)
        if hasattr(self, "model_state"):
            del self.model_state
        # Detach the layer-level KV/state cache tensors before dropping the
        # models; the model objects can outlive this runner.
        speculator = getattr(self, "speculator", None)
        if speculator is not None:
            if draft_model := getattr(speculator, "model", None):
                clear_layer_kv_caches(draft_model.modules())
            self.speculator = None
        if hasattr(self, "model"):
            clear_layer_kv_caches(self.model.modules())
            del self.model

        gc.collect()
        torch.accelerator.empty_cache()
        logger.debug("Cleaned up model weights, KV caches, and workspace")

    ########### EPLB methods start ###########
    @property
    def eplb_state(self):
        return self.eplb.state

    @eplb_state.setter
    def eplb_state(self, state) -> None:
        self.eplb.state = state

    @property
    def eep_eplb_suppressed(self) -> bool:
        return self.eplb.suppressed

    @eep_eplb_suppressed.setter
    def eep_eplb_suppressed(self, suppressed: bool) -> None:
        self.eplb.suppressed = suppressed

    def setup_eplb_from_mapping(
        self, expanded_physical_to_logical: torch.Tensor
    ) -> None:
        self.eplb.setup_from_mapping(self.model_config, expanded_physical_to_logical)

    ########### EPLB methods end ###########

    # Out-of-tree hardware runners can select a PCP manager class.
    @property
    def pcp_manager_cls(self) -> type[pcp.PCPManager]:
        return pcp.PCPManager


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None
    aux_hidden_states: list[torch.Tensor] | None
    dp_sync_state: DPSyncState | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None
    cudagraph_stats: CUDAGraphStat | None
    num_spec_tokens_to_schedule: int


class BatchReqState(NamedTuple):
    """CPU request state for a scheduled batch, in batch (sorted) order."""

    req_ids: list[str]
    num_scheduled_tokens: np.ndarray  # [num_reqs]
    # May be less than scheduler_output.total_num_scheduled_tokens:
    # adaptive verification trims the draft budget before running.
    num_tokens: int
    num_draft_tokens_np: np.ndarray | None  # [num_reqs], None if no drafts
    idx_mapping_np: np.ndarray  # [num_reqs]
    prefill_len_np: np.ndarray  # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]
    is_prefilling_np: np.ndarray  # [num_reqs]
    max_seq_len_np: np.ndarray | None  # [num_reqs], None in non-pp case
    has_prefill: bool
    prefill_runs_as_decode_np: np.ndarray | None  # [num_reqs]
    decode_graph_eligible: bool


def sort_batch_req_ids(
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
    decode_query_len: int,
) -> list[str]:
    # Order verification/decode -> short_extend -> prefill;
    # split_decodes_and_prefills relies on decode-like requests leading.
    key = lambda r: (
        not draft_tokens.get(r),
        (num := num_tokens_per_req[r]) != decode_query_len,
        num,
    )
    return sorted(num_tokens_per_req, key=key)
