# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end T=0 parity for a GDN-hybrid target with a wide tree.

A tree verify block has ``1 + tree_budget`` rows. When that exceeds
``1 + num_speculative_tokens``, the mamba-hybrid model state must still treat
it as speculative; otherwise GDN runs the block through the prefill kernel and
advances the recurrent state over the tree's nodes as one sequence, emitting
garbage from the first verify step. This test pairs a small Qwen3.5 hybrid
target with its DFlash2 drafter, uses a tree wider than the drafter depth, and
compares the tree run to the plain target at T=0 with the suite's bf16
near-tie rule.
"""

import gc
from typing import Any

import pytest
import torch

from tests.v1.engine.tree_test_utils import (
    assert_t0_parity,
    output_logprobs,
)
from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip(reason="tree verification requires CUDA", allow_module_level=True)

_TARGET = "Qwen/Qwen3.5-4B"
_DRAFT = "vllm/Qwen3.5-4B-DFlash2"
_NUM_SPEC = 15
_TREE_BUDGET = 31
_PROMPTS = [
    "The capital of France is",
    "The largest planet in the solar system is",
    "Photosynthesis is the process by which",
    "In 1969, the Apollo 11 mission landed",
    "The mitochondria is known as the powerhouse",
]


def _run_engine(method: str | None) -> tuple[list[list[int]], list[Any]]:
    from vllm import LLM, SamplingParams

    speculative_config = None
    if method is not None:
        speculative_config = {
            "method": "dflash",
            "model": _DRAFT,
            "num_speculative_tokens": _NUM_SPEC,
            "tree_selection": "df2t",
            "tree_budget": _TREE_BUDGET,
            "max_tree_depth": _NUM_SPEC,
            "attention_backend": "TRITON_ATTN",
        }
    llm = LLM(
        model=_TARGET,
        speculative_config=speculative_config,
        max_model_len=512,
        max_num_seqs=len(_PROMPTS),
        dtype="bfloat16",
        gpu_memory_utilization=0.4,
        kv_cache_memory_bytes=512 * 1024 * 1024,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enforce_eager=True,
        disable_log_stats=False,
    )
    try:
        outs = llm.generate(
            _PROMPTS,
            SamplingParams(
                max_tokens=32,
                temperature=0.0,
                ignore_eos=True,
                logprobs=5,
            ),
        )
        ids = [list(o.outputs[0].token_ids) for o in outs]
        probs = [output_logprobs(o.outputs[0]) for o in outs]
    finally:
        del llm
        gc.collect()
        torch.accelerator.empty_cache()
    return ids, probs


def test_gdn_hybrid_wide_tree_matches_target_t0() -> None:
    ref_ids, ref_probs = _run_engine(None)
    got_ids, got_probs = _run_engine("dflash")
    assert_t0_parity(got_ids, ref_ids, got_probs, ref_probs, "GDN hybrid tree")
