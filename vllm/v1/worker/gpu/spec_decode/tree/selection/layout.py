# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed tree-buffer widths shared by the selection kernels and their
consumers (the worker carry, PP relays and grammar validation)."""


def packed_row_width(nodes_max: int) -> int:
    """Columns of one packed tree row: tokens | depths | parents | words |
    num_nodes (the layout the selection kernel writes)."""
    return 4 * nodes_max + 1
