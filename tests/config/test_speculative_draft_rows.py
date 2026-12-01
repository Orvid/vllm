# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chain values for the method-agnostic draft-row accounting."""

from types import SimpleNamespace

from vllm.config.speculative import SpeculativeConfig
from vllm.config.vllm import VllmConfig
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_num_speculative_blocks,
)


def test_speculative_draft_rows_match_chain_depth():
    config = object.__new__(SpeculativeConfig)
    config.num_speculative_tokens = 7

    assert config.num_draft_rows_per_req == 7
    assert config.num_state_slots_per_spec_req == 7


def test_uniform_decode_query_len_uses_draft_rows():
    config = object.__new__(VllmConfig)
    config.speculative_config = SimpleNamespace(num_draft_rows_per_req=4)

    assert config.uniform_decode_query_len == 5


def test_mamba_state_blocks_use_state_slots():
    config = SimpleNamespace(
        cache_config=SimpleNamespace(use_replayssm=False),
        speculative_config=SimpleNamespace(num_state_slots_per_spec_req=3),
        num_speculative_tokens=8,
    )

    assert get_mamba_num_speculative_blocks(config) == 3
