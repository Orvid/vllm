# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree verification through attention backends' own builders and impls.

Each backend builds its metadata from ``CommonAttentionMetadata.tree_verify``
(``supports_tree_verify``); the forward must match SDPA under the mask
derived from the trees' parents, eagerly and replayed from a CUDA graph.
"""

import types

import pytest
import torch

from tests.v1.attention.test_attention_backends import (
    create_and_prepopulate_kv_cache,
    run_attention_backend,
)
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
)
from tests.v1.worker.gpu.spec_decode.tree.test_tree_attention_kernels import (
    Req,
    _build,
    _reference,
    _requests,
)
from vllm.config import set_current_vllm_config
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheLayout

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")

DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
BLOCK_SIZE = 64


def _spec_config():
    return types.SimpleNamespace(
        method="dflash",
        use_tree=lambda: True,
        max_tree_budget=64,
        num_speculative_tokens=5,
        enable_adaptive_verification=False,
        parallel_drafting=False,
        draft_sample_method="probabilistic",
        speculator_config=types.SimpleNamespace(
            parallel_drafting=False, num_scheduled_spec_tokens=64
        ),
    )


def _supported(backend: AttentionBackendEnum) -> bool:
    if backend == AttentionBackendEnum.B12X:
        from vllm.utils.b12x import get_b12x_paged_attention

        paged = get_b12x_paged_attention()
        return paged is not None and paged.is_supported()
    if backend == AttentionBackendEnum.FLASH_ATTN:
        from vllm.v1.attention.backends.fa_utils import is_fa_version_supported

        return is_fa_version_supported(2)
    return True


def _packed_b12x_cache(kv_cache: torch.Tensor, head_size: int) -> torch.Tensor:
    key = kv_cache[..., :head_size].permute(0, 2, 1, 3)
    value = kv_cache[..., head_size:].permute(0, 2, 1, 3)
    packed = torch.stack((key, value), dim=1).flatten(-2)
    out = torch.zeros(
        (packed.shape[0], packed.shape[2], packed.shape[1], packed.shape[3]),
        dtype=packed.dtype,
        device=packed.device,
    ).permute(0, 2, 1, 3)
    out.copy_(packed)
    return out


@pytest.mark.parametrize("use_cuda_graph", [False, True])
@pytest.mark.parametrize(
    "backend",
    [
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.FLASH_ATTN,
        AttentionBackendEnum.B12X,
    ],
)
def test_backend_verifies_trees(
    backend, use_cuda_graph, qwen3_config_path, workspace_init
):
    _verify_trees(
        backend,
        use_cuda_graph,
        qwen3_config_path,
        workspace_init,
    )


def _verify_trees(
    backend,
    use_cuda_graph,
    qwen3_config_path,
    workspace_init,
    flash_attn_version: int = 2,
):
    if not _supported(backend):
        pytest.skip(f"{backend.name} is not available here")
    reqs: list[Req] = _requests()
    if backend == AttentionBackendEnum.B12X:
        # b12x verifies trees through relative bias but cannot window them;
        # a chunk too long for one extend plan would go to the next bucket.
        reqs = reqs[:3]
    vllm_config = create_vllm_config(
        model_name=qwen3_config_path,
        max_model_len=1024,
        block_size=BLOCK_SIZE,
        num_gpu_blocks=64,
        max_num_seqs=8,
        max_num_batched_tokens=512,
    )
    vllm_config.speculative_config = _spec_config()
    # Every flash-attention version splits the tree verify.
    vllm_config.attention_config.flash_attn_version = flash_attn_version
    num_heads = vllm_config.model_config.get_num_attention_heads(
        vllm_config.parallel_config
    )
    num_kv_heads = vllm_config.model_config.get_num_kv_heads(
        vllm_config.parallel_config
    )
    head_size = vllm_config.model_config.get_head_size()

    batch = _build(reqs)
    common = create_common_attn_metadata(
        BatchSpec(
            seq_lens=[r.context + r.rows for r in reqs],
            query_lens=[r.rows for r in reqs],
        ),
        BLOCK_SIZE,
        DEVICE,
    )
    assert torch.equal(common.query_start_loc, batch.query_start_loc)
    common.tree_verify = batch.ctx
    # Per-row positions (anchor at C, nodes at C + depth), as serving always
    # provides; the flex builder derives each request's anchor length from them.
    common.positions = torch.cat(
        [p[r.context : r.context + r.rows] for p, r in zip(batch.positions, reqs)]
    ).to(DEVICE)

    gen = torch.Generator(device=DEVICE).manual_seed(0)
    ks = [
        torch.randn(
            r.context + r.rows,
            num_kv_heads,
            head_size,
            dtype=DTYPE,
            device=DEVICE,
            generator=gen,
        )
        for r in reqs
    ]
    vs = [torch.randn_like(k) for k in ks]
    num_tokens = int(batch.query_start_loc[-1])
    query = torch.randn(
        num_tokens, num_heads, head_size, dtype=DTYPE, device=DEVICE, generator=gen
    )
    key = torch.cat([k[r.context :] for k, r in zip(ks, reqs)])
    value = torch.cat([v[r.context :] for v, r in zip(vs, reqs)])

    kv_cache = create_and_prepopulate_kv_cache(
        k_contexts=[k[: r.context] for k, r in zip(ks, reqs)],
        v_contexts=[v[: r.context] for v, r in zip(vs, reqs)],
        block_size=BLOCK_SIZE,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=DTYPE,
        device=DEVICE,
        num_blocks=64,
        common_attn_metadata=common,
        layout=KVCacheLayout.LBNHC,
    )
    if backend == AttentionBackendEnum.B12X:
        kv_cache = _packed_b12x_cache(kv_cache, head_size)

    with set_current_vllm_config(vllm_config):
        output = run_attention_backend(
            backend,
            create_standard_kv_cache_spec(vllm_config),
            ["placeholder"],
            vllm_config,
            DEVICE,
            common,
            query,
            key,
            value,
            kv_cache,
            use_cuda_graph=use_cuda_graph,
        )
    ref = _reference(reqs, batch, query, ks, vs, head_size**-0.5)
    torch.testing.assert_close(output.float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_backend_verifies_trees_fa4(use_cuda_graph, qwen3_config_path, workspace_init):
    """FA4 verifies trees through the same split path as FA2/FA3: the FA4
    branch of ``flash_attn_varlen_func`` passes the tree context lengths and
    page table straight through, and the merge reads FA4's per-head LSE
    layout. Only SM90/SM100 run FA4.

    The FA4 head-dim-256 kernel (SM90/100, head dim 256) pins ``num_splits=1``
    in the split forward; it needs a 256-d model config and runs on the
    SM90/100 hardware plan, not this harness's 128-d qwen3 config."""
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported

    if not is_fa_version_supported(4):
        pytest.skip("FA4 is not available here")
    major, _ = torch.cuda.get_device_capability(DEVICE)
    if major not in (9, 10):
        pytest.skip("FA4 tree verification is verified on SM90/SM100 only")
    _verify_trees(
        AttentionBackendEnum.FLASH_ATTN,
        use_cuda_graph,
        qwen3_config_path,
        workspace_init,
        flash_attn_version=4,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fa_tree_split_workspace_reserves_v_head_size(monkeypatch, qwen3_config_path):
    """The tree split's merge buffer is shaped by the output's V head size,
    which can exceed the Q/K head dim; the builder's reservation must cover
    it, or an eager mixed step would grow the locked workspace."""
    from vllm.v1.attention.backends import flash_attn as fa_module
    from vllm.v1.attention.backends.flash_attn import (
        FlashAttentionMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

    captured: list[tuple[tuple[int, ...], torch.dtype]] = []

    class _Workspace:
        def get_simultaneous(self, *shapes):
            captured.extend(shapes)

    monkeypatch.setattr(fa_module, "current_workspace_manager", lambda: _Workspace())

    vllm_config = create_vllm_config(
        model_name=qwen3_config_path,
        max_model_len=1024,
        block_size=BLOCK_SIZE,
        num_gpu_blocks=64,
        max_num_seqs=8,
        max_num_batched_tokens=512,
    )
    vllm_config.speculative_config = _spec_config()
    kv_spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=64,
        head_size_v=128,
        dtype=torch.bfloat16,
    )
    with set_current_vllm_config(vllm_config):
        FlashAttentionMetadataBuilder(kv_spec, ["placeholder"], vllm_config, DEVICE)

    assert captured, "the tree builder must reserve its split workspace"
    shape, dtype = captured[0]
    assert shape[2] == 128
    assert dtype == vllm_config.model_config.dtype
