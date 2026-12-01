# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end tree-aware sampling feature oracle gates.

The additive logits processors (repetition/frequency/presence penalties, bad
words, thinking budget and custom processors) treat the verify block as a
linear draft chain: a row's "already emitted" prefix is the arena order of the
rows before it. Under a tree that is wrong — siblings and other branches
sit in arena order and are not on the accepted chain — so the processed
distribution deviates from the chain they are supposed to reproduce. This suite
pins the fix: a tree request with these features active produces the SAME token
stream as the plain (non-speculative) target run with the same parameters.

    Exact token parity is only a valid oracle when both runs share the same
    attention kernel, so the parity runs use the flex vehicle: the flex
    ``mask_mod`` machinery computes the tree apportionment and the plain causal
    run with the same kernel, unlike FA (where the tree verify step flips
    near-ties at bf16 and previously forced an fp32 comparison). T=0 removes
    the RNG from the comparison; T>0 distribution-parity of the processed rows
    is pinned at the kernel level in
    ``tests/v1/worker/gpu/spec_decode/tree/test_tree_sampling.py``.
"""

import gc
from typing import Any

import pytest

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip(reason="df2t requires CUDA", allow_module_level=True)

_TARGET = "Qwen/Qwen3-8B"
_DRAFT = "z-lab/Qwen3-8B-DFlash-b16"
_NUM_SPEC = 15
_PROMPTS = [
    "The capital of France is",
    "The largest planet in the solar system is",
    "Photosynthesis is the process by which",
    "In 1969, the Apollo 11 mission landed",
    "Water boils at 100 degrees",
]

_BAD_WORDS = ["the", "France"]


def _offline_models_present() -> bool:
    import torch

    return torch.cuda.is_available()


def _run_engine(
    prompts: list[str],
    max_tokens: int,
    method: str | None,
    sampling_params,
    logits_processors: list | None = None,
    dtype: str = "bfloat16",
) -> tuple[list[list[int]], list[Any]]:
    from vllm import LLM, SamplingParams

    sampling_params = SamplingParams(
        **vars(sampling_params),
        logprobs=max(sampling_params.logprobs or 0, 2),
    )
    speculative_config = None
    if method is not None:
        speculative_config = {
            "method": method,
            "model": _DRAFT,
            "num_speculative_tokens": _NUM_SPEC,
            "tree_selection": "df2t",
        }
    llm = LLM(
        model=_TARGET,
        speculative_config=speculative_config,
        enforce_eager=True,
        async_scheduling=False,
        max_num_batched_tokens=256,
        max_model_len=512,
        dtype=dtype,
        gpu_memory_utilization=0.7,
        trust_remote_code=True,
        disable_log_stats=True,
        attention_config={"backend": "FLEX_ATTENTION"},
        logits_processors=logits_processors,
    )
    outs = llm.generate(prompts, sampling_params)
    ids = [list(o.outputs[0].token_ids) for o in outs]
    probs = [o.outputs[0].logprobs for o in outs]
    del llm
    gc.collect()
    return ids, probs


def _assert_parity(tree_ids, tree_probs, ref_ids, ref_probs, what) -> None:
    from tests.v1.engine.tree_test_utils import assert_t0_parity

    assert_t0_parity(tree_ids, ref_ids, tree_probs, ref_probs, what)


@pytest.mark.skipif(
    not _offline_models_present(), reason="needs CUDA and a public model download"
)
def test_df2t_repetition_penalty_matches_target_t0():
    """A tree request with a repetition/frequency/presence penalty at T=0 must
    emit exactly the same token stream as the non-speculative target run.

    At T=0 the penalty changes the argmax, so this is a full end-to-end probe
    of the tree-correct accepted-chain context the penalties kernel is fed:
    before the fix the verify rows counted arena-order siblings, so the
    processed distribution (and the emitted token) diverged from the target.
    """
    from vllm import SamplingParams

    params = SamplingParams(
        max_tokens=64,
        temperature=0.0,
        repetition_penalty=1.4,
        frequency_penalty=0.5,
        presence_penalty=0.3,
    )
    ref_ids, ref_probs = _run_engine(_PROMPTS, 64, None, params)
    got_ids, got_probs = _run_engine(_PROMPTS, 64, "dflash", params)
    _assert_parity(got_ids, got_probs, ref_ids, ref_probs, "repetition penalty")
    print("\n  df2t repetition-penalty T=0 == target greedy", flush=True)


@pytest.mark.skipif(
    not _offline_models_present(), reason="needs CUDA and a public model download"
)
def test_df2t_bad_words_matches_target_t0():
    """Bad-words masking reads the same "already emitted" prefix a chain would:
    at T=0 a tree request masks the exact same tokens the target masks."""
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=64, temperature=0.0, bad_words=_BAD_WORDS)
    ref_ids, ref_probs = _run_engine(_PROMPTS, 64, None, params)
    got_ids, got_probs = _run_engine(_PROMPTS, 64, "dflash", params)
    _assert_parity(got_ids, got_probs, ref_ids, ref_probs, "bad words")
    print("\n  df2t bad-words T=0 == target greedy", flush=True)
