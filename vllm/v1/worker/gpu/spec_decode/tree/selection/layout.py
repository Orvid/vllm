# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed tree-buffer widths shared by the selection kernels and their
consumers (the worker carry, PP relays and grammar validation)."""


def packed_row_width(nodes_max: int) -> int:
    """Columns of one packed tree row: tokens | depths | parents | words |
    num_nodes (the layout the selection kernel writes)."""
    return 4 * nodes_max + 1


def verify_arena_width(nodes_max: int) -> int:
    """Columns of the verifier's accepted-arenas buffer: the anchor plus one
    arena column per tree depth, sized by the node budget ceiling."""
    return nodes_max + 1
