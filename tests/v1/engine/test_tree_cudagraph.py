# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end tree CUDA-graph capture of the uniform 1+B tree-verify decode.

The static tree-verify decode runs through the V2 uniform FULL CUDA-graph
machinery (decode_query_len = 1 + num_speculative_tokens). The tree's FA2/FA3
split path reads per-step tree metadata (the persistent ``TreeVerifyContext``
buffers refreshed between replays), so nothing is baked into the captured
graphs. These tests drive the real engine:

* the engine with cudagraph mode enabled (not ``enforce_eager``) captures and
  serves tree verification without error;
* a single-request generation is token-for-token identical between the graph
  path and the eager path;
* a PIECEWISE-only mode also serves (per-step metadata applies the tree mask
  identically), instead of the old FA4-mask bake which could not serve it.

bf16 batched multi-request parity is intentionally not asserted here: the
repository's batched-divergence resolution documents that exact-token parity
is not a valid oracle in bf16 at batched shapes (near-tie flips with batch
shape even with no speculation). A single request has no batch-shape
variation, so bf16 exactness is stable.
"""

import pytest
import torch

from vllm import LLM, SamplingParams

_TARGET = "Qwen/Qwen3-8B"
_DRAFT = "z-lab/Qwen3-8B-DFlash-b16"
_PROMPT = "The ancient library of Alexandria"


def _offline_models_present() -> bool:
    import torch

    return torch.cuda.is_available()


def _run(cudagraph_mode: str) -> list[int]:
    from vllm.config.compilation import CompilationConfig

    llm = LLM(
        model=_TARGET,
        speculative_config={
            "method": "dflash",
            "tree_selection": "df2t",
            "model": _DRAFT,
            "num_speculative_tokens": 15,
        },
        compilation_config=CompilationConfig(cudagraph_mode=cudagraph_mode),
        async_scheduling=False,
        max_num_batched_tokens=256,
        max_model_len=512,
        dtype="bfloat16",
        gpu_memory_utilization=0.7,
        trust_remote_code=True,
        disable_log_stats=False,
    )
    out = llm.generate([_PROMPT], SamplingParams(max_tokens=96, temperature=0.0))
    ids = list(out[0].outputs[0].token_ids)
    del llm
    torch.accelerator.empty_cache()
    return ids


@pytest.mark.skipif(
    not _offline_models_present(), reason="needs CUDA and a public model download"
)
def test_df2t_serves_with_full_cudagraphs_and_matches_eager_single_request() -> None:
    """Tree verification captures and serves under FULL CUDA graphs,
    single-request output identical to eager (tree-verify forward
    bit-identical at equal shapes)."""
    graph_ids = _run("FULL_AND_PIECEWISE")
    eager_ids = _run("NONE")
    assert len(graph_ids) == 96
    assert graph_ids == eager_ids, (
        "tree CUDA-graph decode diverges from eager at a single-request shape:\n"
        f"  graph: {graph_ids[:48]}\n  eager: {eager_ids[:48]}"
    )


@pytest.mark.skipif(
    not _offline_models_present(), reason="needs CUDA and a public model download"
)
def test_df2t_serves_with_piecewise_only_mode() -> None:
    """A PIECEWISE-only mode serves tree verification through per-step
    metadata; it must not fail closed the way the baked-mask FA4 vehicle
    did."""
    piecewise_ids = _run("PIECEWISE")
    eager_ids = _run("NONE")
    assert len(piecewise_ids) == 96
    assert piecewise_ids == eager_ids, (
        "tree decode under PIECEWISE-only cudagraphs diverges from eager:\n"
        f"  piecewise: {piecewise_ids[:48]}\n  eager: {eager_ids[:48]}"
    )
