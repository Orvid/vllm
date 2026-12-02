# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared step-cost machinery for the adaptive verification systems.

AdaptiveVerificationManager (the DSpark draft budget) and TreeWidthController
(the adaptive tree verify width) both profile per-shape step costs at startup
and price decode steps against them. The shared surface: per-key summaries of
profiled samples, the cudagraph-aware cost-table builder (a step function at
or below the capture limit, smooth above it), and ``StepCostTable`` — a dense
table plus an optional per-index online EMA correction (the controller's
flows observe measured steps; the manager's never do).
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

# A bounded-ratio clamp and an alpha schedule for the online step-cost
# correction: an interval spanning other work (a prefill, an idle engine)
# overstates a shape's cost, so one sample moves the estimate by a bounded
# amount, then an EMA follows drift.
_MAX_STEP_RATIO = 3.0
_COST_ALPHA = 1.0 / 64


def sample_summary(
    points: Iterable[tuple[int, float]],
    reduce: Callable[[Sequence[float]], float] = np.median,
) -> list[tuple[int, float]]:
    """Per-key summary of profiled ``(key, value)`` samples, keys ascending.

    The consumers differ on the reducer (the width controller profiles means,
    the adaptive manager medians); pass the choice in.
    """
    grouped: defaultdict[int, list[float]] = defaultdict(list)
    for key, value in points:
        grouped[key].append(value)
    return [(k, float(reduce(v))) for k, v in sorted(grouped.items())]


def build_step_cost_table(
    curve: Sequence[tuple[int, float]],
    limit: int,
    cudagraph_limit: int = 0,
    interpolate_everywhere: bool = False,
) -> np.ndarray:
    """Dense ``[limit + 1]`` cost table from ``(size, ms)`` samples.

    At or below ``cudagraph_limit`` execution pads up to the next captured
    size, so cost is a step function of the padded size: smooth interpolation
    would invent marginal per-token costs that do not exist within a pad
    bucket. Above the limit nothing pads, so cost is continuous (interpolate
    only between samples that are themselves past the limit: crossing the
    limit loses cudagraphs entirely, a genuine discontinuity). When
    ``interpolate_everywhere`` is set (or there is no capture limit at all on
    the width-table path), the whole table interpolates. Past the last sample
    the table extrapolates linearly, and samples are rectified with
    ``np.maximum.accumulate`` so a later sample never undercuts an earlier
    one.
    """
    xs, ys = np.asarray(curve, dtype=np.float64).T
    ys = np.maximum.accumulate(ys)
    values = np.arange(limit + 1)
    if not interpolate_everywhere:
        idx = np.searchsorted(xs, values, side="left")
        result = ys[np.minimum(idx, len(xs) - 1)]
        if cudagraph_limit:
            smooth = values > cudagraph_limit
            above = xs > cudagraph_limit
            if smooth.any() and above.any():
                result[smooth] = np.interp(values[smooth], xs[above], ys[above])
    else:
        result = np.interp(values, xs, ys)
    if len(xs) > 1:
        after = values > xs[-1]
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        result[after] = ys[-1] + slope * (values[after] - xs[-1])
    return result


def build_width_cost_table(
    samples: dict[tuple[int, int], float],
    widths: list[int],
    max_num_reqs: int,
    cudagraph_limit: int = 0,
) -> np.ndarray:
    """Dense ``[len(widths), max_num_reqs + 1]`` step-cost table from profiled
    ``(width, num_reqs) -> ms`` samples, one ``build_step_cost_table`` per
    width (interpolating everywhere, as the width profile always did), then
    the monotone-axis and floor clamps: a wider verify never costs less, and
    profiling noise must not say otherwise."""
    table = np.zeros((len(widths), max_num_reqs + 1), dtype=np.float64)
    for j, w in enumerate(widths):
        pts = sorted((n, ms) for (ww, n), ms in samples.items() if ww == w)
        if not pts:
            continue
        table[j] = build_step_cost_table(
            pts,
            max_num_reqs,
            cudagraph_limit=cudagraph_limit,
            interpolate_everywhere=True,
        )
    return np.maximum(np.maximum.accumulate(table, axis=0), 1e-3)


class StepCostTable:
    """Dense cost table plus an optional per-row online EMA correction.

    Args:
        table: Dense profiled cost table (any shape; the leading axis is the
            correction granularity — verify widths or "the one shape").
        ema_enabled: Whether :meth:`observe` folds measured times into the
            correction. The width controller observes per step; the adaptive
            verification manager's flows never call it.

    """

    def __init__(self, table: np.ndarray, ema_enabled: bool = True):
        assert table.ndim >= 1 and table.shape[0] > 0
        self.table = table
        self.ema_enabled = ema_enabled
        # Online correction per row (ms): the startup profile replays graphs
        # on dummy inputs, so it misses per-step work outside them and costs
        # that depend on the real data and drift over time (e.g. which MoE
        # experts the rows reach and whether they are resident).
        self.delta = np.zeros(table.shape[0], dtype=np.float64)
        # Measured steps per row, for the exploration and alpha schedule.
        self.samples = np.zeros(table.shape[0], dtype=np.int64)

    def predict(self, *index: int) -> float:
        """Expected step cost at ``index``: the table plus the row's online
        correction."""
        return float(self.table[index] + self.delta[index[0]])

    def predict_row(self, *index: int) -> np.ndarray:
        """Expected step cost across the leading axis at ``index[1:]`` (the
        whole row's prediction — ``step_cost_ms`` of the width controller)."""
        idx: tuple[Any, ...] = (slice(None), *index)
        return self.table[idx] + self.delta

    def observe(self, index: tuple[int, ...], ms: float) -> None:
        """Fold a measured step time into the row's correction.

        A running mean over a row's first samples (so a few steps already
        correct a badly profiled entry), then an EMA that follows drift; one
        sample moves the estimate by at most ``_MAX_STEP_RATIO`` times its
        prediction.
        """
        if not self.ema_enabled:
            return
        predicted = self.predict(*index)
        ms = min(ms, _MAX_STEP_RATIO * predicted)
        self.samples[index[0]] += 1
        alpha = max(_COST_ALPHA, 1.0 / self.samples[index[0]])
        self.delta[index[0]] += alpha * (ms - predicted)
