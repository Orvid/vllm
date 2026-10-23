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
* a single-request generation matches the eager path up to bf16 near-ties;
* a PIECEWISE-only mode also serves (per-step metadata applies the tree mask
  identically), instead of the old FA4-mask bake which could not serve it.

Token parity is asserted with the repository's near-tie rule
(``assert_t0_parity``): the graph modes run the model torch-compiled (and
split-k under FULL), so their attention sums round bf16 differently from the
eager run and can flip the argmax of a near-tie pair — exactly the same
one-ulp phenomenon the batched parity suite documents. A structural tree or
metadata divergence shifts probabilities by far more than the near-tie slack
and still fails.
"""

from typing import Any

import pytest
import torch

from tests.v1.engine.tree_test_utils import assert_t0_parity
from vllm import LLM, SamplingParams

_TARGET = "Qwen/Qwen3-8B"
_DRAFT = "z-lab/Qwen3-8B-DFlash-b16"
_PROMPT = "The ancient library of Alexandria"


def _offline_models_present() -> bool:
    import torch

    return torch.cuda.is_available()


def _run(cudagraph_mode: str) -> tuple[list[Any], list[Any]]:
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
    out = llm.generate(
        [_PROMPT],
        SamplingParams(max_tokens=96, temperature=0.0, logprobs=5),
    )
    ids = list(out[0].outputs[0].token_ids)
    probs = [
        {tid: e.logprob for tid, e in row.items()}
        for row in out[0].outputs[0].logprobs
    ]
    del llm
    torch.accelerator.empty_cache()
    return ids, probs


def _assert_graph_parity(
    graph_ids: list[int],
    graph_probs: list[list[dict[int, float]]],
    eager_ids: list[int],
    eager_probs: list[list[dict[int, float]]],
    what: str,
) -> None:
    assert len(graph_ids) == len(eager_ids) == 96
    assert_t0_parity(
        [graph_ids],
        [eager_ids],
        [graph_probs],
        [eager_probs],
        what,
    )


@pytest.mark.skipif(
    not _offline_models_present(), reason="needs CUDA and a public model download"
)
def test_df2t_serves_with_full_cudagraphs_and_matches_eager_single_request() -> None:
    """Tree verification captures and serves under FULL CUDA graphs; the
    single-request output matches eager up to bf16 near-ties."""
    graph_ids, graph_probs = _run("FULL_AND_PIECEWISE")
    eager_ids, eager_probs = _run("NONE")
    _assert_graph_parity(
        graph_ids, graph_probs, eager_ids, eager_probs, "FULL cudagraph parity"
    )


@pytest.mark.skipif(
    not _offline_models_present(), reason="needs CUDA and a public model download"
)
def test_df2t_serves_with_piecewise_only_mode() -> None:
    """A PIECEWISE-only mode serves tree verification through per-step
    metadata, matching eager up to bf16 near-ties; it must not fail closed
    the way the baked-mask FA4 vehicle did."""
    piecewise_ids, piecewise_probs = _run("PIECEWISE")
    eager_ids, eager_probs = _run("NONE")
    _assert_graph_parity(
        piecewise_ids,
        piecewise_probs,
        eager_ids,
        eager_probs,
        "PIECEWISE cudagraph parity",
    )
