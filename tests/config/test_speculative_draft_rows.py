# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chain values for the method-agnostic speculative accounting."""

from types import SimpleNamespace

from vllm.config.vllm import VllmConfig
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_num_speculative_blocks,
)
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig


def test_uniform_decode_query_len_uses_scheduled_spec_tokens():
    config = object.__new__(VllmConfig)
    config.speculative_config = SimpleNamespace(
        speculator_config=SimpleNamespace(num_scheduled_spec_tokens=4)
    )

    assert config.uniform_decode_query_len == 5


def test_uniform_decode_query_len_without_spec():
    config = object.__new__(VllmConfig)
    config.speculative_config = None

    assert config.uniform_decode_query_len == 1


def test_spec_state_slots_follow_replayssm():
    config = object.__new__(VllmConfig)
    config.cache_config = SimpleNamespace(use_replayssm=True)
    config.speculative_config = SimpleNamespace(
        num_speculative_tokens=3, use_tree=lambda: False
    )

    assert config.num_spec_state_slots_per_req == 0

    config.cache_config.use_replayssm = False
    assert config.num_spec_state_slots_per_req == 3


def test_mamba_state_blocks_read_the_state_slot_property():
    config = SimpleNamespace(num_spec_state_slots_per_req=3)

    assert get_mamba_num_speculative_blocks(config) == 3


def test_uniform_decode_width_is_one_for_pd_prefill():
    """A prefill-only (P/D prefill) instance schedules no drafts, so its
    uniform decode width is the anchor row alone."""
    spec_config = SimpleNamespace(
        prefill_context_kv_only=True, num_speculative_tokens=3
    )
    speculator_config = SpeculatorConfig(spec_config)
    config = object.__new__(VllmConfig)
    config.speculative_config = SimpleNamespace(speculator_config=speculator_config)

    assert speculator_config.num_scheduled_spec_tokens == 0
    assert config.uniform_decode_query_len == 1
