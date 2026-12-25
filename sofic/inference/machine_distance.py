"""Stationary edge distributions and exhaustive presentation distance.

See Wieczyński :cite:`Wieczynski2026`, §2.3, equation (5).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from numbers import Integral
from typing import Any

import numpy as np

from sofic.generators.mealy import MealyHMM
from sofic.generators.synchronization_diagnostics import _model

__all__ = ["StationaryEdgeDistance", "stationary_edge_distribution", "stationary_edge_distance"]


@dataclass(frozen=True)
class StationaryEdgeDistance:
    """Exhaustive stationary-edge comparison :cite:`Wieczynski2026`, §2.3, eq. (5).

    ``matching`` pairs actual left and right state labels in left-state order;
    ``unmatched_left`` and ``unmatched_right`` contain actual labels paired with
    padding. Ties use the first permutation in the models' reindex order.
    ``permutations_evaluated`` is the full factorial count. ``value`` is a
    float64 estimate, not a rigorous numerical certificate.
    """

    value: float
    matching: tuple[tuple[Any, Any], ...]
    unmatched_left: tuple[Any, ...]
    unmatched_right: tuple[Any, ...]
    permutations_evaluated: int


def stationary_edge_distribution(machine: MealyHMM) -> dict[tuple[Any, Any, Any], float]:
    """Return positive stationary edge masses :cite:`Wieczynski2026`, §2.3, eq. (5).

    Each key is ``(source, symbol, target)`` and its value is
    ``pi[source] * T_symbol[source, target]``. The stationary distribution is
    computed in float64, ignoring the initial distribution. The input must be a
    nonempty stochastic, unifilar Mealy HMM with irreducible positive support;
    periodic models are allowed. This is not a rigorous numerical certificate.
    """
    model = _model(machine)
    result = {}
    for symbol, matrix in model.matrices.items():
        for source, target in zip(*np.nonzero(matrix), strict=True):
            mass = float(model.pi[source] * matrix[source, target])
            if mass > 0:
                result[(model.states[source], symbol, model.states[target])] = mass
    return result


def stationary_edge_distance(
    left: MealyHMM, right: MealyHMM, *, max_permutations: int = 100_000
) -> StationaryEdgeDistance:
    """Minimize stationary edge total variation over relabelings :cite:`Wieczynski2026`, §2.3, eq. (5).

    Pad the smaller presentation with zero-mass states and exhaustively permute
    the right states in both source and target indices. Symbols are fixed and
    aligned by equality. All permutations are considered, including those that
    do not preserve topology. Raise ValueError before enumeration if the full
    factorial count exceeds the positive integer ``max_permutations`` budget.

    Inputs satisfy the conditions of :func:`stationary_edge_distribution`. The
    result compares presentations; the paper's process interpretation requires
    minimal epsilon machines, which this function does not verify. Computation is
    float64, not a rigorous numerical certificate. Small roundoff is clipped to
    the interval [0, 1].
    """
    if isinstance(max_permutations, bool) or not isinstance(max_permutations, Integral) or max_permutations < 1:
        raise ValueError("max_permutations must be a positive integer")
    a, b = _model(left), _model(right)
    na, nb = len(a.states), len(b.states)
    n = max(na, nb)
    count = 1
    for i in range(2, n + 1):
        count *= i
        if count > max_permutations:
            raise ValueError("factorial permutation count exceeds max_permutations")

    symbols = dict.fromkeys((*a.matrices, *b.matrices))
    pairs = []
    for symbol in symbols:
        x, y = np.zeros((n, n)), np.zeros((n, n))
        if symbol in a.matrices:
            x[:na, :na] = a.pi[:, None] * a.matrices[symbol]
        if symbol in b.matrices:
            y[:nb, :nb] = b.pi[:, None] * b.matrices[symbol]
        pairs.append((x, y))

    best = float("inf")
    best_perm = None
    for perm in permutations(range(n)):
        ix = np.ix_(perm, perm)
        value = 0.5 * sum(float(np.abs(x - y[ix]).sum()) for x, y in pairs)
        if value < best:
            best, best_perm = value, perm
    assert best_perm is not None
    matching = tuple((a.states[i], b.states[j]) for i, j in enumerate(best_perm) if i < na and j < nb)
    unmatched_left = tuple(a.states[i] for i, j in enumerate(best_perm) if i < na and j >= nb)
    unmatched_right = tuple(b.states[j] for i, j in enumerate(best_perm) if i >= na and j < nb)
    return StationaryEdgeDistance(float(np.clip(best, 0.0, 1.0)), matching, unmatched_left, unmatched_right, count)
