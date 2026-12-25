r"""Conditional inverse stability of finite-state epsilon machines.

The exact and nonexact bounds are Theorems 17--18, Proposition 27 and Theorem
28 of :cite:`Wieczynski2026`. These are float64 diagnostics on two supplied
models, not confidence statements about an unknown source or interval proofs.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Literal

import numpy as np

from sofic.generators.synchronization_diagnostics import (
    _model,
    predictive_separation,
    synchronization_error,
    synchronization_error_bound,
    target_synchronization_radius,
)

__all__ = ["RecoveryMargins", "RecoveryReport", "reconstruction_stability"]


def _integer(value: Any, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _probability(value: Any, name: str, *, positive: bool = True) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a finite probability")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite probability") from exc
    if not math.isfinite(number) or number > 1 or (number <= 0 if positive else number < 0):
        raise ValueError(f"{name} must be in {'(0, 1]' if positive else '[0, 1]'}")
    return number


@dataclass(frozen=True)
class RecoveryMargins:
    """Prescribed regularity bounds, or measured common margins :cite:`Wieczynski2026`.

    ``max_states`` is K, ``separation_horizon`` is D, ``min_emission`` is xi,
    ``min_state_mass`` is pi_min and ``min_separation`` is gamma. The latter
    may be zero to represent an unavailable predictive margin. ``target_radius``
    is A for an exact class and None when not imposed. These floats are not
    certified lower bounds; constructing this record does not validate a model.
    """

    max_states: int
    separation_horizon: int
    min_emission: float
    min_state_mass: float
    min_separation: float
    target_radius: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_states", "separation_horizon"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        for name in ("min_emission", "min_state_mass", "min_separation"):
            object.__setattr__(self, name, _probability(getattr(self, name), name, positive=name != "min_separation"))
        if self.target_radius is not None:
            object.__setattr__(self, "target_radius", _integer(self.target_radius, "target_radius", 0))


@dataclass(frozen=True)
class RecoveryReport:
    """Conditional graph and edge stability report :cite:`Wieczynski2026`.

    ``graph_recovered`` means a sufficient *analytic* inequality holds using
    the reported float64 quantities, conditional on the assumptions. False
    means inconclusive, never that the graphs differ. ``edge_error_bound``
    bounds the relabeling-minimized stationary-edge TV only when its numerical
    regime holds; None means no such conclusion. A value of 1 is uninformative.

    ``graph_threshold`` is a strict threshold on length-``graph_horizon`` block
    TV. ``numerical_threshold`` is the possibly smaller threshold needed for
    the edge bound. Known-graph mode checks graph isomorphism directly and does
    not need either threshold. ``uncertainty_bounds`` are upper bounds, never
    Monte Carlo point estimates. ``rigorous`` is always False: stationarity,
    margins, enumeration and arithmetic are not interval-verified. No claim is
    made about the accuracy of a learned model relative to an unknown source.
    """

    mode: str
    margins: RecoveryMargins
    history_length: int | None
    graph_horizon: int | None
    edge_horizon: int | None
    block_tv: float | None
    edge_block_tv: float | None
    graph_threshold: float | None
    numerical_threshold: float | None
    edge_lipschitz: float | None
    edge_error_bound: float | None
    graph_recovered: bool
    uncertainty_bounds: tuple[float, float] | None
    discrepancy_source: str
    reason: str
    assumptions: tuple[str, ...]
    rigorous: bool = field(default=False, init=False)


def _same_graph(left: Any, right: Any) -> bool:
    """Try each image of one root; deterministic labeled paths force the rest."""
    if len(left.states) != len(right.states):
        return False
    outgoing = []
    for model in (left, right):
        rows: dict[int, dict[Any, int]] = {i: {} for i in range(len(model.states))}
        for (i, symbol), target in model.successors.items():
            rows[i][symbol] = target
        outgoing.append(rows)
    a, b = outgoing
    for root in range(len(right.states)):
        mapping, inverse, queue = {0: root}, {root: 0}, [0]
        valid = True
        while queue and valid:
            i = queue.pop()
            j = mapping[i]
            if a[i].keys() != b[j].keys():
                valid = False
                break
            for symbol, target in a[i].items():
                other = b[j][symbol]
                if target in mapping:
                    if mapping[target] != other:
                        valid = False
                        break
                elif other in inverse:
                    valid = False
                    break
                else:
                    mapping[target], inverse[other] = other, target
                    queue.append(target)
        if valid and len(mapping) == len(left.states):
            return True
    return False


def _block_tv(left: Any, right: Any, length: int, max_words: int) -> float:
    """Bound work over the union-support prefix tree, with no rare-word cutoff."""
    alphabet = sorted(left.matrices.keys() | right.matrices.keys(), key=repr)
    zeros = (np.zeros((len(left.states),) * 2), np.zeros((len(right.states),) * 2))
    matrices = [(left.matrices.get(x, zeros[0]), right.matrices.get(x, zeros[1])) for x in alphabet]
    stack = [(0, left.pi, right.pi)]
    visited, terms = 1, []
    while stack:
        depth, p, q = stack.pop()
        if depth == length:
            terms.append(abs(float(p.sum()) - float(q.sum())))
            continue
        for a, b in matrices:
            u, v = p @ a, q @ b
            if np.any(u) or np.any(v):
                visited += 1
                if visited > max_words:
                    raise ValueError("block comparison exceeds max_words prefix budget")
                stack.append((depth + 1, u, v))
    return min(1.0, math.fsum(terms) / 2)


def _inverse(denominator: float) -> float:
    return 1 / denominator if denominator > 0 else math.inf


def reconstruction_stability(
    left: Any,
    right: Any,
    *,
    mode: Literal["exact", "asymptotic", "known_graph"] = "exact",
    separation_horizon: int = 1,
    history_length: int | None = None,
    margins: RecoveryMargins | None = None,
    uncertainty_method: Literal["bound", "enumerate"] = "bound",
    block_tv_upper_bound: Callable[[int], float] | None = None,
    max_words: int = 1_000_000,
    max_subsets: int = 100_000,
) -> RecoveryReport:
    r"""Compare two known models using inverse stability :cite:`Wieczynski2026`.

    Inputs must be nonempty numeric irreducible unifilar Mealy HMMs. Periodic
    chains are allowed. All comparisons start in the stationary law, ignoring
    ``initial_distribution``. Predictive distinctness is checked at the given
    D; a zero margin produces an inconclusive report (try a longer horizon),
    except in known-graph mode, where Theorem 17 needs no predictive margin.

    ``exact`` uses Theorems 17--18 with N=2A+D+1 and edge horizon A+1.
    ``known_graph`` checks labeled graph isomorphism and predictive distinctness
    at successive horizons through ``max(1, n_states-1)`` for each model, stopping
    once distinctness is established. It then uses Theorem 17 without requiring
    a prescribed uniform separation margin.
    ``asymptotic`` requires ``history_length=L >= 1`` and uses Proposition 27
    for graph recovery and Theorem 28 for edge stability. State-error upper
    bounds come from Lemma 24 by default or finite-word enumeration; Monte
    Carlo estimates are deliberately not accepted as upper bounds.

    With ``margins=None``, common class margins are measured from the pair;
    these are descriptive, not data-driven guarantees for a source. Supplied
    margins prescribe a class and are checked against both models numerically;
    their D overrides ``separation_horizon``. Contradictory margins raise.

    By default block TV is enumerated, with ``max_words`` bounding visited
    prefixes per comparison. ``block_tv_upper_bound(n)`` can replace this;
    it must upper-bound *stationary* block TV for this pair. For example use
    ``lambda n: word_bound(stationary_left, stationary_right)(n) / 2`` (compute
    the WordBound object once, not on every call). Upper bounds above 1 are
    clipped to 1. Neither the callable nor stationary starts are certified by
    this routine. All results have ``rigorous=False``.
    """
    if mode not in ("exact", "asymptotic", "known_graph"):
        raise ValueError("unknown recovery mode")
    if uncertainty_method not in ("bound", "enumerate"):
        raise ValueError("uncertainty_method must be 'bound' or 'enumerate'")
    max_words = _integer(max_words, "max_words")
    max_subsets = _integer(max_subsets, "max_subsets")
    separation_horizon = _integer(separation_horizon, "separation_horizon")
    if history_length is not None:
        history_length = _integer(history_length, "history_length")
    if mode == "asymptotic" and history_length is None:
        raise ValueError("asymptotic mode requires history_length >= 1")
    if mode != "asymptotic" and history_length is not None:
        raise ValueError("history_length is only used in asymptotic mode")
    if margins is not None and not isinstance(margins, RecoveryMargins):
        raise TypeError("margins must be RecoveryMargins")
    if block_tv_upper_bound is not None and not callable(block_tv_upper_bound):
        raise TypeError("block_tv_upper_bound must be callable")
    p, q = _model(left), _model(right)
    k = max(len(p.states), len(q.states))
    d = margins.separation_horizon if margins is not None else separation_horizon
    xi = min(float(a[a > 0].min()) for m in (p, q) for a in m.matrices.values() if np.any(a > 0))
    pi_min = min(float(m.pi.min()) for m in (p, q))
    gamma = 0.0
    if mode != "known_graph" or (margins is not None and margins.min_separation > 0):
        gamma = min(predictive_separation(m, d, max_words=max_words).margin for m in (left, right))
    radius = None
    if mode != "asymptotic":
        a = max(target_synchronization_radius(m, max_subsets=max_subsets) for m in (left, right))
        if math.isfinite(a):
            radius = int(a)
    observed = RecoveryMargins(k, d, xi, pi_min, gamma, radius)
    if margins is None:
        margins = observed
    else:
        if margins.max_states < k or margins.min_emission > xi or margins.min_state_mass > pi_min:
            raise ValueError("supplied class bounds contradict measured state counts or probability floors")
        if margins.min_separation > gamma:
            raise ValueError("supplied predictive separation exceeds the measured margin")
        if mode != "asymptotic" and (margins.target_radius is None or radius is None or margins.target_radius < radius):
            raise ValueError("supplied target radius does not bound both machines")
    k, xi, pi_min, gamma = (margins.max_states, margins.min_emission, margins.min_state_mass, margins.min_separation)
    assumptions = (
        "Both inputs represent the irreducible unifilar models checked here, with the stated class margins.",
        "Stationary laws, probability floors, predictive separation and arithmetic are checked only in float64.",
        "The conclusions concern this pair of supplied models, not an unknown data-generating source.",
    )
    source = "enumeration" if block_tv_upper_bound is None else "supplied_upper_bound"
    if block_tv_upper_bound is not None:
        assumptions += ("The supplied callable upper-bounds stationary block TV for this pair at each queried length.",)

    def discrepancy(n: int) -> float:
        if block_tv_upper_bound is None:
            return _block_tv(p, q, n, max_words)
        raw = block_tv_upper_bound(n)
        if isinstance(raw, (bool, np.bool_, str, bytes)):
            raise ValueError("block TV upper bounds must be nonnegative numbers")
        value = float(raw)
        if math.isnan(value) or value < 0:
            raise ValueError("block TV upper bounds must be nonnegative numbers")
        return min(1.0, value)

    def unsupported(reason: str) -> RecoveryReport:
        return RecoveryReport(
            mode,
            margins,
            history_length,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            source,
            reason,
            assumptions,
        )

    if mode != "asymptotic" and radius is None:
        return unsupported("No finite target synchronization radius; use asymptotic mode.")
    if mode != "known_graph" and gamma <= 0:
        return unsupported("No positive predictive separation at the requested horizon; increase separation_horizon.")
    if mode == "known_graph":
        for machine, data in ((left, p), (right, q)):
            if not any(
                predictive_separation(machine, horizon, max_words=max_words).margin > 0
                for horizon in range(1, max(1, len(data.states) - 1) + 1)
            ):
                return unsupported(
                    "Could not establish predictive distinctness numerically; minimality is inconclusive."
                )
        if not _same_graph(p, q):
            return unsupported("The supplied models do not have isomorphic symbol-labeled positive-support graphs.")

    uncertainties = None
    if mode in ("exact", "known_graph"):
        assert margins.target_radius is not None
        a = margins.target_radius
        edge_horizon = a + 1
        graph_horizon = 2 * a + d + 1 if mode == "exact" else None
        threshold = pi_min * xi ** (2 * a + 1) * gamma / (1 + xi) if mode == "exact" else None
        numerical_threshold = threshold
        lipschitz = _inverse(2 * pi_min * xi ** (a + 1))
        epsilon = discrepancy(graph_horizon) if graph_horizon is not None else None
        edge_epsilon = discrepancy(edge_horizon)
        if epsilon is not None:
            edge_epsilon = min(edge_epsilon, epsilon)
        graph_ok = mode == "known_graph" or (epsilon is not None and threshold is not None and epsilon < threshold)
        numerical_ok = graph_ok
    else:
        assert history_length is not None
        length = history_length
        graph_horizon, edge_horizon = length + d + 1, length + 1
        if uncertainty_method == "bound":
            u = synchronization_error_bound(k, length, separation=gamma, horizon=d)
            uncertainties = (u, u)
        else:
            uncertainties = (
                synchronization_error(left, length, max_words=max_words).value,
                synchronization_error(right, length, max_words=max_words).value,
            )
        uncertainty = 2 * sum(uncertainties)
        theta_graph = gamma * xi / (1 + xi)
        theta_numerical = min(theta_graph, xi / (16 * (length + 2 * k - 1)))
        threshold = max(0.0, (pi_min * theta_graph - uncertainty) / 3)
        numerical_threshold = max(0.0, (pi_min * theta_numerical - uncertainty) / 3)
        epsilon = discrepancy(graph_horizon)
        edge_epsilon = min(discrepancy(edge_horizon), epsilon)
        graph_ok = epsilon < threshold
        numerical_ok = epsilon < numerical_threshold
        lipschitz = (1 + (k - 1) / (2 * xi)) * 8 / (3 * pi_min)
    edge_bound = (0.0 if edge_epsilon == 0 else min(1.0, lipschitz * edge_epsilon)) if numerical_ok else None
    reason = (
        "Graph and edge-error conclusions hold conditionally on the stated assumptions."
        if numerical_ok
        else "Graph recovery inequality holds, but the stronger edge-stability regime is inconclusive."
        if graph_ok
        else "The sufficient recovery inequality is not satisfied; this does not imply different graphs."
    )
    return RecoveryReport(
        mode,
        margins,
        history_length,
        graph_horizon,
        edge_horizon,
        epsilon,
        edge_epsilon,
        threshold,
        numerical_threshold,
        lipschitz,
        edge_bound,
        graph_ok,
        uncertainties,
        source,
        reason,
        assumptions,
    )
